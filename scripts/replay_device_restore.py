"""Measure same-generation rollback with and without independent simulated custody."""
import argparse
from contextlib import closing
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

from s90_lanes.device.reserved import HostReservedJournal
from scripts import replay_device_receipts as base
from scripts import replay_device_wal as wal
from scripts.replay_device_receipts import ReceiptJournal, encode, require


ARMS = ("parent", "single", "held")
OUT = base.OUT.with_name("DEVICE-RECEIPT-restore-r64.json")
SCOPE = dict(base.SCOPE, schema="s90.device.restore.v1", parent="d89c501", candidate="c30d3b4",
             arms=list(ARMS), columns_restore=["case", "attempts", "result", "settled", "history",
                                               "history_steps", "result_steps"],
             boundary="both_lost restores both files; no real independent custody")


def backup(path, name):
    copy = path.with_name(name)
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(copy)) as dest:
        source.backup(dest)
    return copy


def create(directory, name):
    return HostReservedJournal.create(directory / (name + ".db"), device=11,
                                      host_path=directory / (name + "-host.db"))


def cut(book):
    require(base.mp.parent_process() is not None, "child required")

    class ExitAfterReserve(ReceiptJournal):
        def _reserve(self, owner, operation):
            super()._reserve(owner, operation)
            os._exit(76)

    class Interrupted(HostReservedJournal):
        @property
        def _host(self):
            host = super()._host
            return ExitAfterReserve(host.path, host.device, host.generation)

    interrupted = Interrupted(book.path, book.device, book.generation, book.host_path)
    base.trial("held", interrupted, base.cases(True)[0], "first")


def interruptions(directory):
    race = create(directory, "race")
    empty = backup(race.path, "empty")
    new = sorted(wal.contenders(race))
    empty.replace(race.path)
    restored = wal.contenders(race)
    book = create(directory, "cut")
    child = base.SPAWN.Process(target=cut, args=(book,))
    child.start()
    base.join(child, 76)
    local = ReceiptJournal.read(book, 17, 1)
    denied = wal.contenders(book)
    case = base.cases(True)[0]
    retry = base.trial("held", book, case, "retry")[:-1]
    require(new == [0, 1] and restored == denied == [0, 0] and local is None
            and encode(retry) == encode(base.expected(case, "reserve", "retry")), "cut or race drift")
    return dict(new=new, after_restore=restored, after_cut=denied, local_after_cut=local,
                retry_after_cut=retry, exitcode=76)


def worker(pipe, directory, seed, smoke):
    panel = base.cases(smoke)
    single = ReceiptJournal.create(directory / "single.db", device=11)
    held = create(directory, "held")
    books = dict(parent=None, single=single, held=held)
    empty = [backup(book.path, name) for book, name in ((single, "old-single"), (held, "old-held"))]
    both = replace(held, path=backup(held.path, "old-both"), host_path=backup(held.host_path, "old-host"))
    record = dict(seed=seed)
    for phase in ("first", "retry"):
        record[phase] = base.measure(phase, seed, books, panel)
    empty[0].replace(single.path)
    empty[1].replace(held.path)
    rows = {}
    for arm, book in (("single", single), ("held", held), ("both_lost", both)):
        rows[arm] = []
        for case in base.ordered(panel, seed):
            require(book.read(71, case[0]) is None, "wrong owner can see history")
            rows[arm].append([case[0], *base.trial(arm, book, case, "retry")[:-1]])
    record["restore"] = rows
    record["fresh"] = base.measure("fresh", seed, books, panel)
    record["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    pipe.send_bytes(encode(record))


def run(seed, smoke):
    with TemporaryDirectory() as tmp:
        reader, writer = base.SPAWN.Pipe(duplex=False)
        child = base.SPAWN.Process(target=worker, args=(writer, Path(tmp), seed, smoke))
        start = perf_counter_ns()
        child.start()
        writer.close()
        try:
            require(reader.poll(120), "restore worker timeout")
            record = json.loads(reader.recv_bytes())
        finally:
            reader.close()
            base.join(child, 0)
        elapsed = perf_counter_ns() - start
    return dict(record, elapsed_ns=elapsed, steps_per_s=round(12 * len(base.cases(smoke)) * 1e9 / elapsed, 4))


def validate(record, seed, smoke):
    panel = base.cases(smoke)
    require(set(record) == {"seed", "first", "retry", "fresh", "restore", "rss_kib", "elapsed_ns", "steps_per_s"}
            and type(record["seed"]) is int and record["seed"] == seed, "missing restore phase")
    elapsed = record["elapsed_ns"]
    require(wal.positive(elapsed) and wal.positive(record["rss_kib"]) and type(record["steps_per_s"]) is float
            and record["steps_per_s"] == round(12 * len(panel) * 1e9 / elapsed, 4), "bad resource record")
    measurements = []
    for phase in base.PHASES:
        base.validate(record[phase], phase, seed, ARMS, panel)
        measurements.extend(record[phase][arm]["samples"] for arm in ARMS)
    require(len(set(map(encode, measurements))) == len(measurements)
            and all(sum(point[index] for group in measurements for point in group) <= elapsed
                    for index in (1, 2)), "invalid timings")
    expected = {}
    for arm in ("single", "held", "both_lost"):
        policy = "reserve" if arm == "held" else "parent"
        expected[arm] = [[case[0], *base.expected(case, policy, "retry")]
                         for case in base.ordered(panel, seed)]
    require(encode(record["restore"]) == encode(expected), "incorrect restore behavior")


def sources():
    files = wal.sources()
    for path in (wal.OUT, Path(__file__), Path(__file__).with_name("test_device_restore.py"),
                 base.ROOT / "s90_lanes/device/reserved.py", base.ROOT / "s90_lanes/device/test_reserved.py"):
        files[str(path.relative_to(base.ROOT))] = sha256(path.read_bytes()).hexdigest()
    return files


def verify(doc, files, context, smoke):
    seeds = base.SEEDS[:1] if smoke else base.SEEDS
    revision, records = doc["source_commit"], doc["runs"]
    require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision)
            and type(records) is list and len(records) == len(seeds)
            and encode(doc) == encode(dict(SCOPE, source_commit=revision, sources=files,
                                           controls=context, runs=records)), "source or scope drift")
    for record, seed in zip(records, seeds, strict=True):
        validate(record, seed, smoke)
    require(len({record["elapsed_ns"] for record in records}) == len(records), "reused timings")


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
    with TemporaryDirectory() as tmp:
        context = interruptions(Path(tmp))
    if args.check:
        raw = OUT.read_bytes()
        doc = json.loads(raw)
        require(encode(doc) == raw, "noncanonical recording")
    else:
        seeds = base.SEEDS[:1] if args.smoke else base.SEEDS
        doc = dict(SCOPE, source_commit=head, sources=files, controls=context,
                   runs=[run(seed, args.smoke) for seed in seeds])
    verify(doc, files, context, args.smoke)
    if args.check:
        require(not base.git("diff", "--name-only", doc["source_commit"], "--", *files), "input drift")
        validate(run(23, False), 23, False)
    require(files == sources() and head == base.git("rev-parse", "HEAD"), "late input change")
    if args.write:
        base.publish_json(OUT, encode(doc), create_only=True)
    for record in doc["runs"]:
        first = record["first"]
        print(record["seed"], "restore attempts", {arm: sum(row[1] for row in rows)
                                                 for arm, rows in record["restore"].items()},
              "held CPU p95/p99 vs single and vs memory",
              *[round(first["held"]["costs"][key] / first[arm]["costs"][key], 4)
                for arm in ("single", "parent") for key in ("cpu_p95_ns", "cpu_p99_ns")])


if __name__ == "__main__":
    main()
