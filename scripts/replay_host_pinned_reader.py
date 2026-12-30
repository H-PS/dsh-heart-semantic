"""Check the restart checkpoint during live use and across process lock contention."""
from contextlib import closing, contextmanager
from itertools import product
import json
from pathlib import Path
from select import select
import sqlite3
import subprocess
import sys
from unittest.mock import patch

from s90_lanes.capability.host_pinned_reader import HostPinnedReader
from scripts import replay_anchored_catalog as base
from scripts.paired_projection import REPORTS, ROOT, main, require

MODULE = "scripts.replay_host_pinned_reader"
OUTPUT = REPORTS/"v3/CATALOG-ANCHOR-r56.json"
META = dict(schema="s90.catalog.host_reader.v1", parent="7468e39", candidate="984534a",
            primary="0 stale steps with latest external checkpoint and no lost current plans",
            scope="offline Unicode providers and simulated host-retained restart checkpoint",
            host="NOT_RUN", external_calls=0, generation_calls=0)
OWNER = base.OWNER
DIRECTORY = base.directory
ARMS = ("anchor", "reader")


def files():
    return [*base.files(), "scripts/replay_host_pinned_reader.py",
            "scripts/test_replay_host_pinned_reader.py", "s90_lanes/capability/host_pinned_reader.py",
            "s90_lanes/capability/test_host_pinned_reader.py"]


def confirm(path, value):
    pending = path.with_name("next")
    pending.write_bytes(value.encode("ascii"))
    require(pending.stat().st_size == 64 and pending.read_bytes() == value.encode("ascii"), "bad pin")
    pending.replace(path)


def restore(paths, generation, pin, expected):
    return HostPinnedReader.restore(paths[0], generation, OWNER, expected=expected,
                                    watermark=paths[1], anchor=paths[2], checkpoint_path=pin)


def request(reader, immediate):
    bound = base.parent.bindings([h for h in reader.discover(OWNER)
                                 if h.provider != base.COUNTER.provider], base.parent.TEXT)
    plan = reader.preview(OWNER, ("units",), bound)
    if immediate:
        return lambda: reader.approve_and_execute(OWNER, plan, bound)
    approval = reader.approve(OWNER, plan, bound)
    return lambda: reader.execute(OWNER, plan, approval=approval)


def count_dispatch(run, allowed):
    with patch.object(base.local, "_call", wraps=base.local._call) as calls:
        try:
            out = run()
        except ValueError:
            require(not allowed and calls.call_count == 0, "dispatch mismatch")
        else:
            require(allowed and calls.call_count == 2 and out == {"units": 4}, "dispatch mismatch")
        return calls.call_count


def scenario(change, mask, immediate, reverse):
    with DIRECTORY("anchor") as (writer, paths, reopen):
        before = writer.checkpoint(OWNER)
        pin = paths[0].with_name("confirmed")
        lost = paths[0].with_name("stale")
        for file in (pin, lost):
            confirm(file, before)
        # Each reader starts on the identical generation with its own preview.
        clients = [reopen(before), restore(paths, writer._generation, pin, before),
                   restore(paths, writer._generation, lost, before)]
        calls = [request(reader, immediate) for reader in clients]
        original = [p.read_bytes() for p in paths]
        if change == "uninstall":
            writer.uninstall(OWNER, writer.resolve(OWNER, "normalize"))
        elif change == "upgrade":
            writer.install(OWNER, base.NFC2)
        elif change == "revoke":
            writer.revoke(OWNER, base.NFC)
        else:
            require(change == "none", "unknown control")
        latest = writer.checkpoint(OWNER)
        unchanged = change == "none"
        require((before == latest) == unchanged, "lifecycle drift")
        confirm(pin, latest)
        for i, path in enumerate(paths):
            if mask & (1 << i):
                path.write_bytes(original[i])
        steps = [None]*3
        for i in ((2, 1, 0) if reverse else (0, 1, 2)):
            steps[i] = count_dispatch(calls[i], unchanged or (mask == 7 and i != 1))
            count_dispatch(calls[i], False)
        try:
            restore(paths, writer._generation, pin, latest)
            restart = True
        except ValueError:
            restart = False
        require(restart == (unchanged or mask == 0), "unexpected restart")
        return dict(change=change, mask=mask, immediate=immediate, steps=steps, restart=restart)


def lifecycle(smoke, reverse):
    cases = ([("revoke", mask, False) for mask in (7, 3, 0)] + [("none", 7, True)]
             if smoke else list(product(base.CHANGES, range(8), (False, True))))
    ordered = cases[::-1] if reverse else cases
    rows = [scenario(*case, reverse) for case in ordered]
    return rows[::-1] if reverse else rows


@contextmanager
def catalog(arm, normal=base.NFC):
    with DIRECTORY("anchor", normal) as (writer, paths, reopen):
        if arm == "anchor":
            yield writer, paths, reopen
            return
        require(arm == "reader", "unknown catalog")
        pin = paths[0].with_name("confirmed")
        current = writer.checkpoint(OWNER)
        confirm(pin, current)

        def reader(expected):
            return restore(paths, writer._generation, pin, expected)
        yield reader(current), [*paths, pin], reader


def counts(smoke):
    return {a+":"+m: 4 if smoke else 150 for a, m in product(ARMS, base.MODES)}


def profile(seed, smoke, reverse):
    with patch.object(base, "directory", catalog), patch.object(base, "ARMS", ARMS):
        return base.profile(seed, smoke, reverse)


def panels(reverse):
    def reader(arm, normal):
        require(arm == "anchor", "unexpected panel")
        return catalog("reader", normal)
    with patch.object(base, "directory", reader):
        return base.panels(reverse)


def peer():
    """A separate interpreter. Report only lock outcomes or the observed version."""
    task, root, *args = json.loads(sys.stdin.readline())
    paths = [Path(root)/name for name in ("main", "mark", "anchor")]
    if task == "hold":
        with closing(sqlite3.connect(paths[2], timeout=0)) as db:
            db.execute("BEGIN IMMEDIATE")
            print("locked", flush=True)
            require(sys.stdin.readline() == "release\n", "missing release")
            db.rollback()
        return
    if task == "locks":
        busy = []
        for path in paths:
            with closing(sqlite3.connect(path, timeout=0)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                    busy.append(False)
                except sqlite3.OperationalError as exc:
                    require(exc.sqlite_errorcode == sqlite3.SQLITE_BUSY, "unexpected probe error")
                    busy.append(True)
        print(json.dumps(busy))
        return
    require(task == "restart", "unknown peer")
    generation, expected = args
    try:
        reader = restore(paths, generation, Path(root)/"confirmed", expected)
        version = reader.resolve(OWNER, "normalize").version
    except ValueError:
        version = None
    print(json.dumps(version))


PEER = [sys.executable, "-B", "-m", MODULE, "--peer"]


def query_peer(task, root, *args):
    data = json.dumps([task, str(root), *args]).encode()
    return json.loads(subprocess.check_output(PEER, input=data, cwd=ROOT, timeout=15))


@contextmanager
def held_by_peer(root):
    with subprocess.Popen(PEER, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            proc.stdin.write(json.dumps(["hold", str(root)])+"\n")
            proc.stdin.flush()
            require(select([proc.stdout], [], [], 15)[0] and proc.stdout.readline() == "locked\n",
                    "peer failed to acquire lock")
            yield
        finally:
            try:
                proc.communicate("release\n", timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
        require(proc.returncode == 0, "holder failed")


def contention(immediate):
    with DIRECTORY("anchor") as (writer, paths, _):
        root = paths[0].parent
        pin = root/"confirmed"
        initial = writer.checkpoint(OWNER)
        confirm(pin, initial)
        reader = restore(paths, writer._generation, pin, initial)
        blocked = request(reader, immediate)
        with held_by_peer(root), patch.object(base.local, "_call", wraps=base.local._call) as calls:
            try:
                blocked()
            except ValueError as exc:
                require(isinstance(exc.__cause__, sqlite3.OperationalError)
                        and exc.__cause__.sqlite_errorcode == sqlite3.SQLITE_BUSY,
                        "wrong contention failure")
            else:
                raise ValueError("peer lock ignored")
            require(calls.call_count == 0, "partial dispatch under contention")
        count_dispatch(blocked, False)
        busy = []
        original = base.local._call

        def probe(handle, args):
            busy.append(query_peer("locks", root))
            return original(handle, args)

        fresh = request(reader, immediate)
        with patch.object(base.local, "_call", probe):
            require(fresh() == {"units": 4}, "post-lock dispatch failed")
        require(busy == [[True]*3]*2 and query_peer("locks", root) == [False]*3,
                "wrong transaction scope")
        count_dispatch(fresh, False)
        before = query_peer("restart", root, writer._generation, initial)
        writer.install(OWNER, base.NFC2)
        current = writer.checkpoint(OWNER)
        delayed = query_peer("restart", root, writer._generation, current)
        confirm(pin, current)
        after = query_peer("restart", root, writer._generation, current)
        require((before, delayed, after) == (1, None, 2), "restart drift")
        return dict(immediate=immediate, busy=busy, approval_cleared=True,
                    restart=[version is not None for version in (before, delayed, after)])


def measure(seed, smoke, reverse):
    cases = lifecycle(smoke, reverse)
    locks = [contention(immediate) for immediate in ((True,) if smoke else (False, True))]
    observed, costs = profile(seed, smoke, reverse)
    return dict(cases=cases, contention=locks, profile=observed,
                panels={} if smoke else panels(reverse)), costs


if __name__ == "__main__":
    if sys.argv[1:] == ["--peer"]:
        peer()
    else:
        main(MODULE, META, OUTPUT, files, measure, counts)
