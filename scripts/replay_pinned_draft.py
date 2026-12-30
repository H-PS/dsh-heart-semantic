"""Local synthetic draft rewinds, external state pins and real process cuts."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from multiprocessing import get_context
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from scripts import replay_tool20 as base
from scripts.replay_tool20 import OWNER, TARGET
from scripts.replay_tool20_process import ROOT, SEEDS, check_resources, git, require
from scripts.export_s90_matrix import publish_json
from s90_lanes.capability import pinned_draft as pinned
from s90_lanes.capability.quarantine import RecoveryError

OUTPUT = ROOT / "reports/s90-final/v3/TOOL20-r41.json"
SCOPE = dict(schema="s90.draft.watermark.v1", origin="local SQLite pairs", external_calls=0,
             generation_calls=0, host="NOT_RUN", plugins="NOT_RUN")
PHASES = ("cancel", "revoke", "expiry", "verified", "claimed", "written")
ARMS = ("plain", "version_only", "pinned")


def create(path, owner, target):
    return pinned.provision_pinned(path, path.with_suffix(".keeper"), owner, target)


def local(path, generation):
    return pinned.PinnedDraftRuntime(base.manager(), path, generation, path.with_suffix(".keeper"),
                                     clock=lambda: 10)


def rewind(root, phase, arm):
    path = root / f"{phase}-{arm}.db"
    provision, reopen = ((create, local) if arm == "pinned" else (base.draft.provision, base.local))
    generation = provision(path, OWNER, TARGET)
    tools = reopen(path, generation)
    approval = base.prepare(tools, base.authorize(tools))
    confirmed = path.read_bytes()
    peer = reopen(path, generation)
    if phase == "cancel":
        require(peer.cancel(OWNER, "first").status == "cancelled", "cancel missed")
    elif phase == "revoke":
        peer.revoke(OWNER)
    elif phase == "expiry":
        peer._clock = lambda: 20
        peer.inspect(OWNER, "first")
    elif phase == "verified":
        require(tools.execute(OWNER, approval).verified_version == 2, "bad initial effect")
    else:
        method = "_apply" if phase == "claimed" else "reconcile"
        with patch.object(tools, method, side_effect=KeyboardInterrupt):
            try:
                tools.execute(OWNER, approval)
            except KeyboardInterrupt:
                pass
            else:
                raise AssertionError("missed cut")
        require(peer.inspect(OWNER, "first").status == "unknown", "missing pending receipt")
    latest = base.snapshot(path)
    version = latest["version"]
    require(version == (2 if phase in ("verified", "written") else 1), "bad latest revision")
    path.write_bytes(confirmed)
    before = base.snapshot(path)
    require(before["version"] == 1 and before["statuses"] == {"first": "confirmed"}, "bad rewind")
    with patch.object(tools, "_apply", wraps=tools._apply) as effect:
        if arm != "version_only" or version == before["version"]:
            try:
                receipt = tools.execute(OWNER, approval)
            except RecoveryError as error:
                require(arm == "pinned" and "watermark" in str(error), "unexpected refusal")
            else:
                require(receipt.verified_version == 2, "unexpected reply")
        after = base.snapshot(path)
        require(after["version"] == 1 + effect.call_count, "effect count mismatch")
        if not effect.call_count:
            require(after == before and path.read_bytes() == confirmed, "refusal changed store")
        return effect.call_count, version


def panel(smoke=False):
    rows = []
    with TemporaryDirectory() as tmp:
        for phase in PHASES[:4] if smoke else PHASES:
            results = {arm: rewind(Path(tmp), phase, arm) for arm in ARMS}
            versions = {v for _, v in results.values()}
            require(len(versions) == 1, "different pre-rollback versions")
            scores = {arm: result[0] for arm, result in results.items()}
            require(list(scores.values()) == [1, int(phase not in ("verified", "written")), 0],
                    "unexpected approval replay")
            rows.append(dict(phase=phase, version=versions.pop(), **scores))
    return rows


def crash(path, generation, cut):
    with patch.object(base, "local", local):
        base.crash(path, generation, cut)


def cuts():
    rows = []
    with TemporaryDirectory() as tmp:
        for cut in base.CUTS:
            path = Path(tmp) / (cut+".db")
            generation = create(path, OWNER, TARGET)
            process = get_context("spawn").Process(target=crash, args=(path, generation, cut))
            process.start()
            try:
                process.join(20)
                require(process.exitcode == base.EXIT, "missed process cut")
            finally:
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
            reader = local(path, generation)
            initial = reader.inspect(OWNER, "first").status
            before = base.snapshot(path)
            with patch.object(reader, "_apply", side_effect=AssertionError):
                recovered = reader.reconcile(OWNER, "first")
                require(recovered == reader.reconcile(OWNER, "first"), "repeat reconciliation changed")
                terminal = reader.cancel(OWNER, "first").status
            written = cut == "written"
            require(initial == ("confirmed" if cut == "claim_uncommitted" else "unknown")
                    and terminal == ("verified_local" if written else "cancelled")
                    and before["operations"] == base.snapshot(path)["operations"] == (["first"] if written else []),
                    "paired commit drift")
            rows.append(dict(cut=cut, initial=initial, terminal=terminal, version=before["version"]))
    return rows


def inputs():
    names = ["scripts/replay_pinned_draft.py", "scripts/test_pinned_draft.py",
             "scripts/replay_tool20.py", "scripts/replay_tool20_process.py",
             "scripts/export_s90_matrix.py", "s90_lanes/affect/api.py"]
    names.extend(f"s90_lanes/capability/{n}.py" for n in
                 ("pinned_draft", "test_pinned_draft", "local_draft", "api", "runtime", "quarantine"))
    return {n: sha256((ROOT / n).read_bytes()).hexdigest() for n in names}


def worker():
    seed = int(os.environ["PYTHONHASHSEED"])
    evidence = dict(rows=panel(), cuts=cuts())
    times = {}
    for arm in (("plain", "pinned") if seed % 2 == 0 else ("pinned", "plain")):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            if arm == "pinned":
                with patch.object(base, "local", local), patch.object(base.draft, "provision", create):
                    metrics = base.benchmark(root, 100)
                keeper = (root / "bench.keeper").stat().st_size
            else:
                metrics = base.benchmark(root, 100)
                keeper = 0
            times[arm] = dict(metrics, seed=seed, keeper_bytes=keeper)
    return dict(evidence=evidence, times=times, seed=seed)


def measure():
    files, commit = inputs(), git("rev-parse", "HEAD")
    runs = []
    for seed in SEEDS:
        start = perf_counter_ns()
        raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_pinned_draft", "--worker"],
                                      cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=120)
        runs.append(dict(json.loads(raw), elapsed_ms=(perf_counter_ns()-start)/1e6))
    require(files == inputs() and commit == git("rev-parse", "HEAD"), "inputs changed")
    return dict(SCOPE, source_commit=commit, inputs=files, runs=runs)


def encoded(o):
    return (json.dumps(o, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def verify(doc, expected):
    require(all(encoded(doc[k]) == encoded(v) for k, v in SCOPE.items())
            and doc["inputs"] == inputs() and re.fullmatch("[0-9a-f]{40}", doc["source_commit"])
            and len(doc["runs"]) == len(SEEDS), "inputs or scope changed")
    for seed, run in zip(SEEDS, doc["runs"], strict=True):
        elapsed = run["elapsed_ms"]
        require(type(run["seed"]) is int and run["seed"] == seed
                and type(elapsed) in (float, int) and isfinite(elapsed) and elapsed > 0
                and encoded(run["evidence"]) == encoded(expected)
                and run["times"].keys() == {"plain", "pinned"}, "wrong replay")
        for arm, times in run["times"].items():
            check_resources(times, seed)
            size = times["keeper_bytes"]
            require(type(size) is int and (size > 0 if arm == "pinned" else size == 0)
                    and times["edit_wall_ms"][-1] <= elapsed, "invalid keeper size or time")


def main():
    if not __debug__:
        raise RuntimeError("requires checks enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("smoke", "worker", "write", "check"):
        modes.add_argument("--"+mode, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(), allow_nan=False))
        return
    if args.smoke:
        print(panel(True))
        return
    if args.write:
        require(not git("status", "--short", "--", *inputs()), "commit inputs first")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure()
    verify(doc, dict(rows=panel(), cuts=cuts()))
    if args.write:
        require(doc["source_commit"] == git("rev-parse", "HEAD") and doc["inputs"] == inputs(),
                "changed replay inputs")
        publish_json(OUTPUT, encoded(doc), create_only=True)
    print(encoded(doc["runs"][0]["evidence"]).decode(), end="")


if __name__ == "__main__":
    main()
