"""Reproduce missed version changes, actual local dispatches and crash recovery."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_lanes.capability import local_catalog as local, anchored_catalog as anchored
from s90_lanes.capability.anchored_catalog import AnchoredCatalog, provision_anchored
from s90_lanes.capability.local_catalog import LocalCatalog, NFC, NFC2, NFKC, COUNTER, SIZER
from scripts import replay_capability31 as parent
from scripts.paired_projection import REPORTS, ROOT, SEEDS, Timings, main, require
from scripts.test_catalog_recount import expected_panel

OWNER = parent.OWNER
MODULE = "scripts.replay_anchored_catalog"
OUTPUT = REPORTS / "v3/CATALOG-ANCHOR-r55.json"
META = dict(schema="s90.catalog.anchor.v1", parent="e6b1384", implementation="7468e39",
            primary="no stale dispatches in 32 paired scenarios without host anchor loss",
            external_calls=0, generation_calls=0, host="NOT_RUN",
            scope="local SQLite files, fixed text providers, synthetic principal")
ARMS = ("pair", "anchor")
MODES = ("split", "immediate")
CHANGES = ("none", "uninstall", "upgrade", "revoke")


def files():
    return [*parent.inputs(), "scripts/test_catalog_recount.py", "scripts/replay_anchored_catalog.py",
            "scripts/test_replay_anchored_catalog.py", "s90_lanes/capability/anchored_catalog.py",
            "s90_lanes/capability/test_anchored_catalog.py"]


@contextmanager
def directory(arm, normal=NFC):
    with TemporaryDirectory() as root:
        paths = [Path(root)/name for name in ("main", "mark", "anchor")]
        options = dict(watermark=paths[1])
        create, cls = local.provision, LocalCatalog
        if arm == "anchor":
            options.update(anchor=paths[2])
            create, cls = provision_anchored, AnchoredCatalog
        else:
            require(arm == "pair", "unknown catalog")
            paths.pop()
        generation = create(paths[0], OWNER, (NFC, NFC2, NFKC, SIZER, COUNTER), **options)
        writer = cls(paths[0], generation, **options)
        for manifest in (normal, SIZER, COUNTER):
            writer.install(OWNER, manifest)

        def restore(expected):
            return cls.restore(paths[0], generation, OWNER, expected=expected, **options)
        yield writer, paths, restore


def missed(arm, change, mask, immediate):
    with directory(arm) as (writer, paths, restore):
        initial = writer.checkpoint(OWNER)
        reader = restore(initial)
        bound = parent.bindings([h for h in reader.discover(OWNER)
                                 if h.provider != COUNTER.provider], parent.TEXT)
        plan = reader.preview(OWNER, ("units",), bound)
        grant = None if immediate else reader.approve(OWNER, plan, bound)
        originals = [p.read_bytes() for p in paths]
        if change == "revoke":
            writer.revoke(OWNER, NFC)
        elif change == "uninstall":
            writer.uninstall(OWNER, writer.resolve(OWNER, "normalize"))
        elif change == "upgrade":
            writer.install(OWNER, NFC2)
        else:
            require(change == "none", "unknown control")
        latest = writer.checkpoint(OWNER)
        require((initial == latest) == (change == "none"), "missing change")
        for index, path in enumerate(paths):
            if mask & (1 << index):
                path.write_bytes(originals[index])
        all_old = mask == (1 << len(paths))-1
        expected = change == "none" or all_old
        with patch.object(local, "_call", wraps=local._call) as calls:
            try:
                if immediate:
                    out = reader.approve_and_execute(OWNER, plan, bound)
                else:
                    out = reader.execute(OWNER, plan, approval=grant)
            except ValueError:
                out = None
            require(calls.call_count == 2*expected and out == ({"units": 4} if expected else None),
                    "dispatch mismatch")
        try:
            restored = restore(latest)
        except ValueError:
            restored = None
        require((restored is not None) == (change == "none" or mask == 0), "restore mismatch")
        return dict(change=change, mask=mask, immediate=immediate, steps=calls.call_count,
                    restored=restored is not None)


def lifecycle(arm, smoke, reverse):
    cases = ([("revoke", m, False) for m in (3, 1, 0)] + [("none", 0, False)] if smoke else
             list(product(CHANGES, range(4 if arm == "pair" else 8), (False, True))))
    if reverse:
        cases.reverse()
    result = [missed(arm, *case) for case in cases]
    return result[::-1] if reverse else result


def _terminate_writer():
    stage, root, generation = json.load(sys.stdin)
    root = Path(root)
    writer = AnchoredCatalog(root/"main", generation, watermark=root/"mark", anchor=root/"anchor")
    advance = anchored._advance

    def before_commit(db, previous):
        if stage == 0:
            os._exit(81)
        if stage == 1:
            def observe(sql):
                if sql.startswith("UPDATE keeper.position"):
                    os._exit(82)
            db.set_trace_callback(observe)
        advance(db, previous)
        if stage == 2:
            os._exit(83)
    with patch.object(anchored, "_advance", before_commit):
        writer.revoke(OWNER, NFC)
    if stage == 3:
        os._exit(84)
    raise AssertionError("exit point missed")


def interrupt(stage):
    with directory("anchor") as (writer, paths, restore):
        before = writer.checkpoint(OWNER)
        reader = restore(before)
        args = json.dumps([stage, str(paths[0].parent), writer._generation]).encode()
        child = subprocess.run([sys.executable, "-B", "-m", MODULE, "--terminate-writer"],
                               input=args, cwd=ROOT, timeout=30)
        require(child.returncode == 81+stage, "wrong interruption")
        latest = reader.checkpoint(OWNER)
        recovered = restore(latest)
        revoked = not recovered.discover(OWNER, provider=NFC.provider)
        require((latest != before) == revoked == (stage == 3), "partial lifecycle commit")
        require(recovered.revoke(OWNER, NFC) == (not revoked), "recovery retry drift")
        return dict(stage=stage, code=child.returncode, revoked=revoked)


def panels(reverse):
    @contextmanager
    def supply(normal, *, guarded):
        require(guarded, "unprotected arm")
        with directory("anchor", normal) as (live, paths, _):
            yield live, paths[0], live._generation

    results = {}
    with patch.object(parent, "directory", supply):
        for exact in (False, True):
            lengths, trace = expected_panel(exact)
            for mode in MODES:
                panel = parent.panel(reverse, guarded=True, vary_approval=exact, immediate=mode=="immediate")
                require(panel["trace_sha256"] == trace and panel["cases"] == 360
                        and [panel["denied"], *panel["steps"]] == [lengths[i] for i in range(4)]
                        and panel["dispatches"] == sum(k*v for k,v in lengths.items())
                        and panel.get("denied_dispatches", 0) == 0, "independent planner mismatch")
                results[("approval:" if exact else "preview:")+mode] = panel
    return results


def counts(smoke):
    return {arm+":"+mode: 4 if smoke else 150 for arm, mode in product(ARMS, MODES)}


def profile(seed, smoke, reverse):
    samples = counts(smoke)
    timings = Timings()
    storage, seen = {}, {}
    with ExitStack() as stack:
        clients = {}
        for arm in ARMS:
            live, paths, restore = stack.enter_context(directory(arm, NFC2))
            clients[arm] = restore(live.checkpoint(OWNER))
            storage[arm] = [p.stat().st_size for p in paths]
        calls = local._call

        def record(handle, fields):
            providers[handle.provider] += 1
            return calls(handle, fields)

        def request():
            handles = client.discover(OWNER)
            plan = client.preview(OWNER, parent.GOALS, parent.bindings(handles, parent.TEXT))
            exact = parent.bindings([h for h in handles if h.provider != COUNTER.provider], parent.TEXT)
            if mode == "immediate":
                return client.approve_and_execute(OWNER, plan, exact)
            grant = client.approve(OWNER, plan, exact)
            return client.execute(OWNER, plan, approval=grant)

        order = list(samples)
        with patch.object(local, "_call", record):
            for i in range(samples[order[0]]):
                shift = (i+SEEDS.index(seed)) % len(order)
                keys = order[shift:]+order[:shift]
                for key in keys[::-1] if reverse else keys:
                    arm, mode = key.split(":")
                    client = clients[arm]
                    providers = seen.setdefault(key, Counter())
                    out = timings.measure(key, request)
                    require(out == dict(normalized="Ａé🙂", units=4, points=3, fits=True), "output mismatch")
    for key, n in samples.items():
        require(seen[key] == {NFC2.provider:n, SIZER.provider:n}, "incorrect timed calls")
    return dict(storage=storage, providers=seen), timings.report()


def measure(seed, smoke, reverse):
    cases = {arm: lifecycle(arm, smoke, reverse) for arm in ARMS}
    stops = [interrupt(i) for i in range(4)]
    paired, costs = profile(seed, smoke, reverse)
    return dict(cases=cases, interruptions=stops, profile=paired,
                panels={} if smoke else panels(reverse)), costs


if __name__ == "__main__":
    if sys.argv[1:] == ["--terminate-writer"]:
        _terminate_writer()
    else:
        main(MODULE, META, OUTPUT, files, measure, counts)
