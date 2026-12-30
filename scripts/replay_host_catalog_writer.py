"""Simulated host publication, real process exits and dispatches on the R56 reader."""
from collections import Counter
from contextlib import ExitStack
from itertools import product
import json
import os
from pathlib import Path
from select import select
import subprocess
import sys
from unittest.mock import patch

from s90_lanes.capability import anchored_catalog as anchored, host_catalog_writer as host
from s90_lanes.capability.host_catalog_writer import HostCatalogWriter
from scripts import replay_host_pinned_reader as parent
from scripts.paired_projection import REPORTS, ROOT, SEEDS, Timings, main, require

MODULE = "scripts.replay_host_catalog_writer"
OUTPUT = REPORTS/"v3/CATALOG-ANCHOR-r57.json"
ARMS = ("late", "intent")
META = dict(schema="s90.catalog.host_writer.v1", parent="1391f58",
            primary="0 stale steps after interrupted host confirmation, all 32 unchanged steps retained",
            scope="offline Unicode providers and independent local file, no power loss simulation",
            host="NOT_RUN", external_calls=0, generation_calls=0)
OWNER = parent.OWNER
base = parent.base


def files():
    return [*parent.files(), "scripts/replay_host_catalog_writer.py",
            "scripts/test_replay_host_catalog_writer.py", "s90_lanes/capability/host_catalog_writer.py",
            "s90_lanes/capability/test_host_catalog_writer.py"]


def writer(paths, generation, before):
    return HostCatalogWriter(paths[0], generation, watermark=paths[1], anchor=paths[2],
                             checkpoint_path=paths[0].with_name("confirmed"), expected=before)


def invoke(control, kind, late=False):
    if kind == "revoke":
        return control.revoke(OWNER, base.NFC)
    elif kind == "uninstall":
        return control.uninstall(OWNER, control.resolve(OWNER, "normalize") if late else base.NFC)
    return control.install(OWNER, base.NFC2 if kind == "upgrade" else base.NFC)


def change(control, kind, late=False):
    expected = {"revoke": True, "uninstall": None, "install": True, "upgrade": True, "none": False}
    require(kind in expected and invoke(control, kind, late) is expected[kind], "lifecycle drift")


def child():
    arm, root, generation, before, kind, stage = json.loads(sys.stdin.readline())
    paths = [Path(root)/n for n in ("main", "mark", "anchor")]
    if arm == "late":
        require(stage == 2, "invalid parent interruption")
        control = anchored.AnchoredCatalog.restore(paths[0], generation, OWNER, expected=before,
                                                   watermark=paths[1], anchor=paths[2])
        change(control, kind, True)
        if kind != "none":
            os._exit(83)
        return
    require(arm == "intent", "unknown arm")
    advance = anchored._advance
    publish = host._publish
    finish = host._Transition.finish

    def emitting(*args):
        if stage == 0:
            os._exit(81)
        publish(*args)

    def advancing(*args):
        advance(*args)
        if stage == 1:
            os._exit(82)

    def interrupted(control, owner):
        if stage == "pause":
            print("committed", flush=True)
            require(sys.stdin.readline() == "resume\n", "missing resume")
            try:
                finish(control, owner)
            except ValueError:
                os._exit(85)
            raise ValueError("late confirmation accepted")
        os._exit(83)

    with ExitStack() as stack:
        stack.enter_context(patch.object(host, "_publish", emitting))
        stack.enter_context(patch.object(anchored, "_advance", advancing))
        if stage in (2, "pause"):
            stack.enter_context(patch.object(host._Transition, "finish", interrupted))
        change(writer(paths, generation, before), kind)
        if stage == 3:
            os._exit(84)
        require(kind == "none", "missed writer exit")


def stop(arm, raw, paths, before, kind, stage):
    args = [arm, str(paths[0].parent), raw._generation, before, kind, stage]
    result = subprocess.run([sys.executable, "-B", "-m", MODULE, "--interrupt"],
                            input=json.dumps(args).encode(), cwd=ROOT, timeout=20)
    require(result.returncode == (0 if kind == "none" else 81+stage), "wrong exit")
    return result.returncode


def verify(paths, generation, pin, current, kind):
    require(pin.read_bytes() == current.encode(), "confirmation mismatch")
    reader = parent.restore(paths, generation, pin, current)
    versions = [h.version for h in reader.discover(OWNER, provider=base.NFC.provider)]
    expected = {"upgrade": [2], "none": [1], "install": [1], "revoke": [], "uninstall": []}
    require(versions == expected[kind], "wrong active version")


def recover(paths, generation, pin, before, current, kind, mask):
    control = writer(paths, generation, before)
    intent = pin.read_bytes()
    if kind == "none":
        result = "unchanged"
    elif mask == 0:
        require(control.finish(OWNER) == current, "confirmation mismatch")
        result = "confirm"
    elif mask == 7:
        try:
            control.finish(OWNER)
        except ValueError:
            require(intent == pin.read_bytes(), "reverted pending authority")
        else:
            raise ValueError("confirmed old state")
        change(control, kind)
        result = "replay"
    else:
        snapshot = [path.read_bytes() for path in paths]
        for request in (lambda: control.finish(OWNER), lambda: invoke(control, kind)):
            try:
                request()
            except ValueError:
                require(intent == pin.read_bytes(), "overwrote pending transition")
                require(snapshot == [path.read_bytes() for path in paths], "modified mixed state")
            else:
                raise ValueError("mixed state accepted")
        return "blocked"
    verify(paths, generation, pin, current, kind)
    return result


def trial(arm, kind, mask, immediate):
    with parent.DIRECTORY("anchor") as (raw, paths, _):
        generation = raw._generation
        before = raw.checkpoint(OWNER)
        pin = paths[0].with_name("confirmed")
        saved = [p.read_bytes() for p in paths]
        actions = []
        for record in (pin, pin.with_name("lost")) if arm == "intent" else (pin,):
            parent.confirm(record, before)
            reader = parent.restore(paths, generation, record, before)
            actions.append(parent.request(reader, immediate))
        code = stop(arm, raw, paths, before, kind, 2)
        current = raw.checkpoint(OWNER)
        unchanged = kind == "none"
        require((current == before) == unchanged, "commit boundary drift")
        require((pin.read_bytes() == before.encode()) == (unchanged or arm == "late"),
                "wrong interruption record")
        for i, path in enumerate(paths):
            if mask & (1 << i):
                path.write_bytes(saved[i])
        steps = []
        for index, run in enumerate(actions):
            allowed = unchanged or (mask == 7 and (index == 1 or arm == "late"))
            steps.append(parent.count_dispatch(run, allowed))
            parent.count_dispatch(run, False)
        recovery = recover(paths, generation, pin, before, current, kind, mask) if arm == "intent" else None
        return code, steps, recovery


def scenario(kind, mask, immediate, reverse):
    pairs = {arm: trial(arm, kind, mask, immediate) for arm in (ARMS[::-1] if reverse else ARMS)}
    return dict(change=kind, mask=mask, immediate=immediate,
                steps=pairs["late"][1]+pairs["intent"][1], recovery=pairs["intent"][2],
                exit=[pairs[k][0] for k in ARMS])


def lifecycle(smoke, reverse):
    cases = ([("revoke", 7, False), ("uninstall", 3, True), ("upgrade", 0, False), ("none", 7, True)]
             if smoke else list(product(base.CHANGES, range(8), (False, True))))
    rows = [scenario(*args, reverse) for args in (cases[::-1] if reverse else cases)]
    return rows[::-1] if reverse else rows


def interrupt(stage):
    with parent.DIRECTORY("anchor") as (raw, paths, _):
        before = raw.checkpoint(OWNER)
        pin = paths[0].with_name("confirmed")
        parent.confirm(pin, before)
        action = parent.request(parent.restore(paths, raw._generation, pin, before), False)
        code = stop("intent", raw, paths, before, "revoke", stage)
        current = raw.checkpoint(OWNER)
        require((current != before) == (stage >= 2), "exit state drift")
        steps = parent.count_dispatch(action, stage == 0)
        if stage == 0:
            verify(paths, raw._generation, pin, before, "none")
            recovery = "initial"
        elif stage == 1:
            control = writer(paths, raw._generation, before)
            change(control, "revoke")
            verify(paths, raw._generation, pin, raw.checkpoint(OWNER), "revoke")
            recovery = "replay"
        elif stage == 2:
            recovery = recover(paths, raw._generation, pin, before, current, "revoke", 0)
        else:
            verify(paths, raw._generation, pin, current, "revoke")
            recovery = "current"
        return dict(code=code, steps=steps, recovery=recovery, changed=current != before)


def lock_scope():
    with parent.DIRECTORY("anchor") as (raw, paths, _):
        root = paths[0].parent
        before = raw.checkpoint(OWNER)
        parent.confirm(root/"confirmed", before)
        publish = host._publish
        locks = []

        def check(*args):
            publish(*args)
            locks.append(parent.query_peer("locks", root))

        with patch.object(host, "_publish", check):
            change(writer(paths, raw._generation, before), "revoke")
        locks.append(parent.query_peer("locks", root))
        require(locks == [[True]*3]*2 + [[False]*3], "host publication outside transaction")
        return locks


def counts(smoke):
    return {a+":"+k: 2 if smoke else 100 for a, k in product(ARMS, ("install", "uninstall"))}


def overlap():
    """Pause a writer after commit. A replacement resumes and advances the host."""
    with parent.DIRECTORY("anchor") as (raw, paths, _):
        root, gen = paths[0].parent, raw._generation
        pin = root/"confirmed"
        before = raw.checkpoint(OWNER)
        parent.confirm(pin, before)
        args = ["intent", str(root), gen, before, "revoke", "pause"]
        with subprocess.Popen([sys.executable, "-B", "-m", MODULE, "--interrupt"], cwd=ROOT,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                proc.stdin.write(json.dumps(args)+"\n")
                proc.stdin.flush()
                require(select([proc.stdout], [], [], 15)[0] and proc.stdout.readline() == "committed\n",
                        "writer failed to pause")
                current = raw.checkpoint(OWNER)
                require(current != before, "writer didn't commit")
                intent = pin.read_bytes()
                try:
                    writer(paths, gen, current).install(OWNER, base.NFC2)
                except ValueError:
                    require(pin.read_bytes() == intent and raw.checkpoint(OWNER) == current,
                            "pending predecessor modified")
                else:
                    raise ValueError("unconfirmed writer progressed")
                require(writer(paths, gen, before).finish(OWNER) == current, "resume failed")
                verify(paths, gen, pin, current, "revoke")
                change(writer(paths, gen, current), "upgrade")
                latest = raw.checkpoint(OWNER)
                verify(paths, gen, pin, latest, "upgrade")
                proc.communicate("resume\n", timeout=15)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
            require(proc.returncode == 85, "late writer outcome")
        verify(paths, gen, pin, latest, "upgrade")
        return dict(pending_blocked=True, completed=True, advanced=True, late_blocked=True)


def profile(seed, smoke, reverse):
    timers = Timings()
    totals = {key: Counter() for key in ARMS}
    with ExitStack() as stack:
        fixtures = {arm: stack.enter_context(parent.DIRECTORY("anchor")) for arm in ARMS}
        for raw, paths, _ in fixtures.values():
            parent.confirm(paths[0].with_name("confirmed"), raw.checkpoint(OWNER))
        for i in range(counts(smoke)["late:install"]):
            for kind in ("uninstall", "install"):
                for arm in (ARMS[::-1] if (i + SEEDS.index(seed) + reverse) % 2 else ARMS):
                    raw, paths, reopen = fixtures[arm]
                    pin = paths[0].with_name("confirmed")
                    before = pin.read_bytes().decode("ascii")

                    def update():
                        if arm == "late":
                            control = reopen(before)
                            change(control, kind, True)
                            parent.confirm(pin, control.checkpoint(OWNER))
                        else:
                            change(writer(paths, raw._generation, before), kind)

                    timers.measure(arm+":"+kind, update)
                    latest = raw.checkpoint(OWNER)
                    require(latest != before, "missing lifecycle change")
                    verify(paths, raw._generation, pin, latest, kind)
                    totals[arm][kind] += 1
    return totals, timers.report()


def measure(seed, smoke, reverse):
    cases = lifecycle(smoke, reverse)
    cuts = [interrupt(i) for i in range(4)]
    locks = lock_scope()
    changes, timings = profile(seed, smoke, reverse)
    return dict(cases=cases, exits=cuts, locks=locks, changes=changes, overlap=overlap()), timings


if __name__ == "__main__":
    if sys.argv[1:] == ["--interrupt"]:
        child()
    else:
        main(MODULE, META, OUTPUT, files, measure, counts)
