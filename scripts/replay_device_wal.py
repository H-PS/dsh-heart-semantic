"""Isolated simulation: checkpoint a live WAL, lose the holder and replay receipts."""
import argparse
from contextlib import ExitStack, closing
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from scripts import replay_device_receipts as base
from scripts.replay_device_receipts import ReceiptJournal, encode, require


WAL = ("idle", "snapshot")
ARMS = ("parent", "delete", *WAL)
EXIT = 75
OUT = base.OUT.with_name("DEVICE-RECEIPT-r64.json")
SCOPE = dict(base.SCOPE, schema="s90.device.wal.v1", parent="d89c501", arms=list(ARMS),
             checkpoint="TRUNCATE timeout 0, outside step, last window left for recovery",
             rollback_scope="independent snapshots, empty backup permits a repeat")


def rollback(directory):
    """Compare three actual backups of one generation, not a new identity."""
    book = base.create(directory, "full")
    case = base.cases(True)[0]
    copies = {}

    def save(name):
        copy = replace(book, path=directory / f"{name}.db")
        with closing(sqlite3.connect(book.path)) as source, closing(sqlite3.connect(copy.path)) as dest:
            source.backup(dest)
        copies[name] = copy

    sim, lease, approval, original, desired = base.prepare("full", book, case, "first")
    save("empty")
    ticket = sim.simulate(lease, approval)
    save("reserved")
    after = sim.sample(lease, base.PANEL, base.ALL, dict(original, power=desired["power"]))
    require(sim.verify(lease, ticket, after).status == "complete", "rollback setup failed")
    save("current")
    return {name: base.trial("full", copy, case, "retry")[:-1] for name, copy in copies.items()}


def connect(stack, book):
    return stack.enter_context(closing(sqlite3.connect(book.path, timeout=0)))


def retain(stack, book, arm):
    reader = connect(stack, book)
    require(reader.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",), "no WAL")
    if arm == "snapshot":
        reader.execute("BEGIN")
    require(reader.execute("SELECT count(*) FROM attempts").fetchone() == (0,)
            and reader.in_transaction == (arm == "snapshot"), "unexpected reader state")
    return reader


def wal_bytes(book):
    return Path(str(book.path) + "-wal").stat().st_size


def layout():
    """Calibrate this small fixture without guessing the build's page size."""
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        book = base.create(Path(tmp), "full")
        retain(stack, book, "snapshot")
        checker = connect(stack, book)
        sizes = []
        for ordinal in (1, 2):
            book._reserve(17, ordinal)
            probe = checkpoint(checker, book)
            require(probe["result"] == [1, ordinal, 0], "unexpected calibration frame count")
            sizes.append(probe["before"])
        stride = sizes[1] - sizes[0]
        require(0 < stride < sizes[0], "unexpected frame size")
        return dict(header=sizes[0] - stride, stride=stride)


def cut(book, arm, point):
    with ExitStack() as stack:
        retain(stack, book, arm)
        base._cut(book, point)


def contenders(book):
    barrier = base.SPAWN.Barrier(2)
    children = []
    with ExitStack() as stack:
        for _ in range(2):
            reader, writer = base.SPAWN.Pipe(duplex=False)
            stack.enter_context(reader)
            with writer:
                child = base.SPAWN.Process(target=base._race, args=(book, barrier, writer))
                child.start()
                children.append((child, reader))
        for child, _ in children:
            base.join(child, 0)
        return [reader.recv() for _, reader in children]


def interruptions(directory):
    records = {arm: [] for arm in WAL}
    case = base.cases(True)[0]
    for arm in WAL:
        for code, point in enumerate(("reserved", "issued", "updating", "committed"), 71):
            book = ReceiptJournal.create(directory / f"{arm}-{point}.db", device=11)
            child = base.SPAWN.Process(target=cut, args=(book, arm, point))
            child.start()
            base.join(child, code)
            size = wal_bytes(book)
            attempts = contenders(book)
            retry = base.trial("full", book, case, "retry")[:-1]
            expected = base.expected(case, "full" if point == "committed" else "reserve", "retry")
            require(size > 0 and attempts == [0, 0] and encode(retry) == encode(expected),
                    "incorrect concurrent recovery")
            records[arm].append(dict(point=point, exitcode=code, wal_bytes=size,
                                     contenders=attempts, retry=retry))
    return records


def checkpoint(db, book):
    before = wal_bytes(book)
    start = perf_counter_ns()
    result = list(db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())
    elapsed = perf_counter_ns() - start
    return dict(before=before, result=result, after=wal_bytes(book), elapsed_ns=elapsed)


def batches(seed, smoke):
    items = base.ordered(base.cases(smoke), seed)
    width = 2 if smoke else 12
    return [items[start:start + width] for start in range(0, len(items), width)]


def first(stack, books, seed, smoke):
    readers = {arm: retain(stack, books[arm], arm) for arm in WAL}
    checkers = {arm: connect(stack, books[arm]) for arm in WAL}
    windows = []
    groups = batches(seed, smoke)
    for index, group in enumerate(groups):
        arms = base.measure("first", seed, books, group)
        probes = {}
        for arm in WAL:
            visible, = readers[arm].execute("SELECT count(*) FROM attempts").fetchone()
            if index == len(groups) - 1:
                probe = dict(before=wal_bytes(books[arm]))
            else:
                probe = checkpoint(checkers[arm], books[arm])
            probes[arm] = dict(probe, visible=visible)
        windows.append(dict(arms=arms, checkpoints=probes))
    return dict(windows=windows)


def worker(pipe, phase, books, seed, smoke):
    require(base.mp.parent_process() is not None, "child process required")
    with ExitStack() as stack:
        if phase == "first":
            data = first(stack, books, seed, smoke)
        else:
            data = {}
            if phase == "retry":
                data["recovered"] = {arm: checkpoint(connect(stack, books[arm]), books[arm])
                                     for arm in WAL}
            data["arms"] = base.measure(phase, seed, books, base.cases(smoke))
        data["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        pipe.send_bytes(encode(data))
        if phase == "first":
            os._exit(EXIT)


def run(seed, smoke):
    phases = {}
    with TemporaryDirectory() as tmp:
        books = {arm: None if arm == "parent" else ReceiptJournal.create(
            Path(tmp) / f"{arm}.db", device=11) for arm in ARMS}
        for phase in base.PHASES:
            reader, writer = base.SPAWN.Pipe(duplex=False)
            child = base.SPAWN.Process(target=worker, args=(writer, phase, books, seed, smoke))
            start = perf_counter_ns()
            child.start()
            writer.close()
            code = EXIT if phase == "first" else 0
            try:
                require(reader.poll(120), "WAL worker timeout")
                data = json.loads(reader.recv_bytes())
            finally:
                reader.close()
                base.join(child, code)
            elapsed = perf_counter_ns() - start
            phases[phase] = dict(data, elapsed_ns=elapsed, exitcode=code,
                                 steps_per_s=round(len(base.cases(smoke)) * len(ARMS) * 1e9 / elapsed, 4))
        for arm in ARMS[1:]:
            with books[arm]._connection() as db:
                require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "broken journal")
                rows = db.execute("SELECT operation, owner, status, proven FROM attempts ORDER BY operation")
                expected = []
                for ordinal, spec in base.cases(smoke):
                    outcome = base.expected((ordinal, spec), arm, "first")
                    expected.append((ordinal, 17, outcome[1], outcome[-1]))
                expected.extend((ordinal + 1000, 17, "complete", 1) for ordinal, _ in base.cases(smoke))
                require(rows.fetchall() == expected, "final journal drift")
    return dict(seed=seed, phases=phases)


def positive(value):
    return type(value) is int and value > 0


def validate_checkpoint(probe, before, blocked=False, visible=None):
    elapsed = probe["elapsed_ns"]
    require(positive(before) and positive(elapsed), "invalid checkpoint measurement")
    frames = probe["result"][1]
    if blocked:
        require(positive(frames), "no outstanding frames")
    expected = dict(before=before, after=before if blocked else 0, elapsed_ns=elapsed,
                    result=[1, frames, 0] if blocked else [0, 0, 0])
    if visible is not None:
        expected["visible"] = visible
    require(encode(probe) == encode(expected), "checkpoint drift")


def validate_first(windows, recovered, seed, smoke):
    groups = batches(seed, smoke)
    require(type(windows) is list and len(windows) == len(groups) and set(recovered) == set(WAL),
            "missing checkpoint")
    geometry = layout()
    frames = visible = 0
    for index, (window, group) in enumerate(zip(windows, groups, strict=True)):
        visible += len(group)
        delta = sum(1 + int(base.expected(case, "full", "first")[1] is not None) for case in group)
        frames += delta
        probes = window["checkpoints"]
        require(set(window) == {"arms", "checkpoints"} and set(probes) == set(WAL), "missing reader")
        base.validate(window["arms"], "first", seed, ARMS, group)
        for arm in WAL:
            probe = probes[arm]
            seen = visible if arm == "idle" else 0
            size = geometry["header"] + geometry["stride"] * (delta if arm == "idle" else frames)
            require(positive(probe["before"]) and probe["before"] == size, "WAL length drift")
            if index == len(groups) - 1:
                require(encode(probe) == encode(dict(before=probe["before"], visible=seen)),
                        "unexpected final checkpoint")
                validate_checkpoint(recovered[arm], probe["before"])
            else:
                validate_checkpoint(probe, probe["before"], arm == "snapshot", seen)
                if arm == "snapshot":
                    require(probe["result"][1] == frames, "frame count drift")


def validate_run(record, seed, smoke):
    phases = record["phases"]
    require(set(record) == {"phases", "seed"} and type(record["seed"]) is int and record["seed"] == seed
            and set(phases) == set(base.PHASES), "wrong phases or seed")
    panel = base.cases(smoke)
    for phase, data in phases.items():
        elapsed = data["elapsed_ns"]
        common = {"elapsed_ns", "rss_kib", "steps_per_s", "exitcode"}
        code = EXIT if phase == "first" else 0
        require(positive(elapsed) and positive(data["rss_kib"]) and type(data["exitcode"]) is int
                and data["exitcode"] == code and type(data["steps_per_s"]) is float
                and data["steps_per_s"] == round(len(panel) * len(ARMS) * 1e9 / elapsed, 4),
                "invalid worker measurements")
        if phase == "first":
            require(set(data) == common | {"windows"}, "wrong first fields")
            validate_first(data["windows"], phases["retry"]["recovered"], seed, smoke)
            groups = [window["arms"] for window in data["windows"]]
            probes = [probe for window in data["windows"][:-1] for probe in window["checkpoints"].values()]
        else:
            require(set(data) == common | ({"arms", "recovered"} if phase == "retry" else {"arms"}),
                    "wrong phase fields")
            base.validate(data["arms"], phase, seed, ARMS, panel)
            groups = [data["arms"]]
            probes = list(data.get("recovered", {}).values())
        for group in groups:
            require(len({encode(group[arm]["samples"]) for arm in ARMS}) == len(ARMS),
                    "repeated arm measurements")
        points = [point for group in groups for arm in ARMS for point in group[arm]["samples"]]
        require(sum(point[1] for point in points) + sum(probe["elapsed_ns"] for probe in probes) <= elapsed
                and sum(point[2] for point in points) <= elapsed, "samples exceed phase time")


def sources():
    files = base.sources()
    for path in (Path(__file__), Path(__file__).with_name("test_device_wal.py"), base.OUT):
        files[str(path.relative_to(base.ROOT))] = sha256(path.read_bytes()).hexdigest()
    return files


def controls():
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        snapshots = rollback(directory)
        case = base.cases(True)[0]
        expected = {name: base.expected(case, arm, "retry")
                    for name, arm in (("empty", "parent"), ("reserved", "reserve"), ("current", "full"))}
        require(encode(snapshots) == encode(expected), "rollback control drift")
        return dict(rollback=snapshots, interruptions=interruptions(directory), layout=layout())


def verify(doc, files, context, smoke):
    seeds = base.SEEDS[:1] if smoke else base.SEEDS
    runs, revision = doc["runs"], doc["source_commit"]
    require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision)
            and type(runs) is list and len(runs) == len(seeds)
            and encode(doc) == encode(dict(SCOPE, source_commit=revision, sources=files,
                                           controls=context, runs=runs)), "scope or inputs changed")
    for record, seed in zip(runs, seeds, strict=True):
        validate_run(record, seed, smoke)
    require(len({phase["elapsed_ns"] for record in runs for phase in record["phases"].values()})
            == len(runs) * len(base.PHASES), "recycled phase timing")


def summarize(record):
    phases = record["phases"]
    windows = phases["first"]["windows"]
    costs = {arm: base.costs([point for window in windows for point in window["arms"][arm]["samples"]])
             for arm in ARMS}
    for arm, stats in costs.items():
        retry = phases["retry"]["arms"][arm]["counts"]
        print(record["seed"], arm, "retry/settled/unresolved/fresh", retry["attempts"], retry["settled"],
              retry["unresolved"], phases["fresh"]["arms"][arm]["counts"]["attempts"],
              "wall p95 ms", round(stats["wall_p95_ns"] / 1e6, 4), "CPU p95/p99 vs memory",
              *[round(stats[key] / costs["parent"][key], 4) for key in ("cpu_p95_ns", "cpu_p99_ns")])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("smoke", "write", "check"):
        mode.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    head, files = base.git("rev-parse", "HEAD"), sources()
    if args.write:
        require(not OUT.exists() and not base.git("status", "--short", "--", *files),
                "commit inputs first and preserve existing evidence")
    context = controls()
    if args.check:
        raw = OUT.read_bytes()
        doc = json.loads(raw)
        require(encode(doc) == raw, "noncanonical recording")
    else:
        runs = [run(seed, args.smoke) for seed in (base.SEEDS[:1] if args.smoke else base.SEEDS)]
        doc = dict(SCOPE, source_commit=head, sources=files, controls=context, runs=runs)
    verify(doc, files, context, args.smoke)
    if args.check:
        require(not base.git("diff", "--name-only", doc["source_commit"], "--", *files), "input drift")
        validate_run(run(23, False), 23, False)
    require(files == sources() and head == base.git("rev-parse", "HEAD"), "late input change")
    if args.write:
        base.publish_json(OUT, encode(doc), create_only=True)
    for record in doc["runs"]:
        summarize(record)


if __name__ == "__main__":
    main()
