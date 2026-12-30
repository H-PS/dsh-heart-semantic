"""Independent lower bounds for case 27, using all three candidate inputs."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_lanes.capability import local_catalog as c
from s90_lanes.capability.runtime import Principal


def rejected(action, *args, **kwargs):
    try:
        action(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("unexpected acceptance")


def audit():
    owner = Principal("reader", "workspace")
    text = "Ａe\u0301🙂"
    goals = ("normalized", "points", "units", "fits")
    expected_norm = {c.NFC: "Ａé🙂", c.NFC2: "Ａé🙂", c.NFKC: "Aé🙂"}
    expected_steps = {}
    for n in range(1, len(goals) + 1):
        for picked in combinations(goals, n):
            # Every result needs the normalizer. The two observers are independent.
            expected_steps[picked] = 1 + int("points" in picked) + int(bool(set(picked) & {"units", "fits"}))

    histogram = {n: 0 for n in range(1, 5)}
    for norm, normalized in expected_norm.items():
        with TemporaryDirectory() as directory:
            path = Path(directory) / "catalog.db"
            generation = c.provision(path, owner, (c.NFC, c.NFC2, c.NFKC, c.SIZER, c.COUNTER))
            cat = c.LocalCatalog(path, generation)
            for item in (norm, c.SIZER, c.COUNTER):
                cat.install(owner, item)
            normal = cat.resolve(owner, "normalize", provider=norm.provider)
            size = cat.resolve(owner, "measure", provider=c.SIZER.provider)
            count = cat.resolve(owner, "count", provider=c.COUNTER.provider)
            bound = {normal: {"text": text}, size: {"limit": 4}, count: {}}
            fields = {normal: {"text": text}, size: {"normalized": normalized, "limit": 4},
                      count: {"normalized": normalized}}
            outputs = dict(normalized=normalized, points=len(normalized), units=4, fits=True)
            for picked, baseline in expected_steps.items():
                plan = cat.preview(owner, picked, bound)
                with patch.object(c, "_call", wraps=c._call) as calls:
                    result = cat.execute(owner, plan)
                want_steps = baseline - int(norm is c.NFC2 and "points" in picked)
                if len(plan.steps) != want_steps or calls.call_count != want_steps:
                    raise AssertionError((norm.provider, norm.version, picked, len(plan.steps), calls.call_count))
                if any(fields[h] != args for h, args in (call.args for call in calls.call_args_list)):
                    raise AssertionError("unexpected provider arguments")
                if result != {k: outputs[k] for k in picked}:
                    raise AssertionError("incorrect output")
                if text in repr(plan) or text.encode() in path.read_bytes():
                    raise AssertionError("input retained in preview or directory")
                histogram[want_steps] += 1

            plan = cat.preview(owner, ("normalized",), bound)
            with patch.object(c, "_call", wraps=c._call) as calls:
                for actor in (Principal("other", "workspace"), Principal("reader", "elsewhere")):
                    rejected(cat.execute, actor, plan)
                cat.revoke(owner, norm)
                rejected(cat.execute, owner, plan)
                checkpoint = cat.checkpoint(owner)
                restored = c.LocalCatalog.restore(path, generation, owner, expected=checkpoint)
                if restored.discover(owner, provider=norm.provider):
                    raise AssertionError("revoked provider restored")
                rejected(restored.install, owner, norm)
                rejected(c.LocalCatalog.restore, path, generation, owner, expected="0" * 64)
                rogue = c.Manifest("other", 1, (c.Capability("normalize", "transform", (), ("normalized",)),))
                disguised = replace(c.NFC, capabilities=(replace(c.NFC.capabilities[0], inputs=("command",)),))
                for bad in (rogue, disguised, "normalize", {"kind": "command"}):
                    rejected(cat.install, owner, bad)
                calls.assert_not_called()
    if histogram != {1: 5, 2: 28, 3: 12, 4: 0}:
        raise AssertionError("unexpected step distribution")
    return histogram


if __name__ == "__main__":
    print("step_histogram", audit())
