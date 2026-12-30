"""Four-arm simulation of a step across fresh interpreters. No device I/O."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import permutations, product
import json
from math import ceil
import multiprocessing as mp
import os
import platform
from pathlib import Path
import random
import re
import resource
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from s90_lanes.device.api import Attempt, Simulator
from s90_lanes.device.recorded import ReceiptJournal, RecordedSimulator
from s90_lanes.device.test_invariants import ALL, PANEL
from scripts.export_s90_matrix import ROOT as REPORTS, publish_json


ROOT = REPORTS.parents[1]
OUT = REPORTS / "v3/DEVICE-RECEIPT-r63.json"
ARMS = ("parent", "finish", "reserve", "full")
MODES = ("complete", "partial", "unknown", "cut", "progress", "failed", "drift", "gap")
PHASES = ("first", "retry", "fresh")
SEEDS = (11, 23, 47)
SCOPE = dict(schema="s90.device.receipts.v1", parent="28346ba", simulation_only=True,
             real_device="NOT_RUN", host="trusted fixture and stable per-step number",
             generation_calls=0, python=platform.python_version(), sqlite=sqlite3.sqlite_version,
             timing="grant through first verdict or rejection, without history query",
             columns=["case", "wall_ns", "cpu_ns"])


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


class FinishOnly(ReceiptJournal):
    def _reserve(self, owner, operation):
        with self._connection() as db:
            require(self._row(db, owner, operation) is None, "operation already reserved")

    def _finish(self, owner, operation, verdict):
        with self._connection(write=True) as db:
            db.execute("INSERT INTO attempts VALUES (?, ?, ?, ?)",
                       (operation, owner, verdict.status, verdict.proven_steps))


class ReserveOnly(ReceiptJournal):
    def _finish(self, owner, operation, verdict):
        pass


BOOKS = {"finish": FinishOnly, "reserve": ReserveOnly, "full": ReceiptJournal}


def create(directory, arm):
    if arm != "parent":
        return BOOKS[arm].create(directory / (arm + ".db"), device=11)


def cases(smoke=False):
    roles = list(permutations(("power", "level", "mute"), 2))
    return list(enumerate(product(roles[:1] if smoke else roles, range(1 if smoke else 3),
                                  MODES[:4] if smoke else MODES), 1))


def prepare(arm, book, case, phase):
    ordinal, ((key, guard), variant, mode) = case
    original = dict(power=variant == 1, level=3 + variant, mute=variant == 2)
    desired = dict(power=not original["power"], level=19 + variant, mute=not original["mute"])
    goal = {key: desired[key]}
    if mode == "progress" and phase != "fresh":
        goal[guard] = desired[guard]
    operation = ordinal + (1000 if phase == "fresh" else 0)
    sim = Simulator(11) if arm == "parent" else RecordedSimulator(book)
    sim.connect(PANEL)
    lease = sim.grant(17, ALL, ttl=20, simulate=True)
    plan = sim.preview(lease, goal)
    before = sim.sample(lease, PANEL, ALL, original)
    opts = {} if arm == "parent" else {"operation": operation}
    approval = sim.confirm(lease, plan, before, **opts)
    return sim, lease, approval, original, desired


def trial(arm, book, case, phase):
    ordinal, ((key, guard), _, mode) = case
    history = book.read(17, ordinal) if book and phase == "retry" else None
    wall, cpu = perf_counter_ns(), process_time_ns()
    sim, lease, approval, original, desired = prepare(arm, book, case, phase)
    result = None
    try:
        ticket = sim.simulate(lease, approval)
    except ValueError as exc:
        if phase != "retry" or str(exc) != "operation already reserved":
            raise
        require(sim.status["simulated_attempts"] == 0, "attempt before rejection")
    else:
        require(type(ticket) is Attempt and sim.status["simulated_attempts"] == 1, "missing attempt")
        mode = mode if phase == "first" else "complete"
        if mode != "cut":
            values = original.copy()
            if mode != "failed":
                values[key] = desired[key]
            if mode in ("partial", "drift", "gap"):
                values[guard] = None if mode == "gap" else desired[guard]
                if mode != "partial":
                    sim.sample(lease, PANEL, ALL, values)
                    values[guard] = original[guard]
            after = None if mode == "unknown" else sim.sample(lease, PANEL, ALL, values)
            result = sim.verify(lease, ticket, after)
            require(sim.verify(lease, ticket, None) is result, "non-idempotent verification")
    elapsed = [ordinal, perf_counter_ns() - wall, process_time_ns() - cpu]
    return [sim.status["simulated_attempts"], result and result.status,
            history and history.settled, history and history.status, history and history.proven_steps,
            result and result.proven_steps, elapsed]


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def expected(case, arm, phase):
    mode = case[1][2]
    first = {"cut": None, "drift": "partial", "gap": "unknown"}.get(mode, mode)
    proven = None if first is None else int(first in ("progress", "complete"))
    if phase == "first":
        return [1, first, None, None, None, proven]
    if phase == "fresh":
        return [1, "complete", None, None, None, 1]
    retry = arm == "parent" or (arm == "finish" and mode == "cut")
    outcome = ("progress" if first == "progress" else "complete") if retry else None
    if retry:
        return [1, outcome, None, None, None, 1]
    if arm == "reserve" or mode == "cut":
        return [0, None, False, "unknown", None, None]
    return [0, None, True, first, proven, None]


def counts(rows, phase):
    attempts = sum(r[0] for r in rows)
    return dict(attempts=attempts, duplicate_attempts=attempts if phase == "retry" else 0,
                settled=sum(r[2] is True for r in rows), unresolved=sum(r[2] is False for r in rows),
                missing=sum(r[2] is None for r in rows) if phase == "retry" else 0)


def costs(samples):
    return {f"{name}_p{p}_ns": sorted(r[i] for r in samples)[ceil(len(samples)*p/100)-1]
            for i, name in ((1, "wall"), (2, "cpu")) for p in (50, 95, 99)}


def ordered(panel, seed):
    items = list(panel)
    random.Random(seed).shuffle(items)
    return items


def measure(phase, seed, books, panel):
    actual = {arm: [] for arm in books}
    for index, case in enumerate(ordered(panel, seed)):
        arms = list(books)
        pivot = (index + seed) % len(arms)
        for arm in arms[pivot:] + arms[:pivot]:
            row = trial(arm, books[arm], case, phase)
            require(encode(row[:-1]) == encode(expected(case, arm, phase)),
                    f"incorrect {arm} {phase} case {case[0]} {row[:-1]}")
            actual[arm].append(row)
    records = {}
    for arm, rows in actual.items():
        samples = [row[-1] for row in rows]
        evidence = [row[:-1] for row in rows]
        records[arm] = dict(samples=samples, costs=costs(samples), counts=counts(evidence, phase),
                            outcomes_sha256=sha256(encode(evidence)).hexdigest())
    return records


def validate(record, phase, seed, arms, panel):
    require(set(record) == set(arms), "missing arm")
    items = ordered(panel, seed)
    for arm, data in record.items():
        samples = data["samples"]
        require(type(samples) is list and len(samples) == len(items), "missing sample")
        for case, point in zip(items, samples, strict=True):
            require(type(point) is list and len(point) == 3 and all(type(t) is int for t in point)
                    and point[0] == case[0] and min(point[1:]) > 0, "invalid sample")
        rows = [expected(case, arm, phase) for case in items]
        correct = dict(samples=samples, costs=costs(samples), counts=counts(rows, phase),
                       outcomes_sha256=sha256(encode(rows)).hexdigest())
        require(encode(correct) == encode(data), "inconsistent evidence")


SPAWN = mp.get_context("spawn")


def _race(book, barrier, pipe):
    sim, lease, approval, _, _ = prepare("full", book, cases(True)[0], "first")
    barrier.wait(timeout=30)
    try:
        sim.simulate(lease, approval)
    except ValueError as exc:
        require(str(exc) == "operation already reserved", "wrong race failure")
    pipe.send(sim.status["simulated_attempts"])


def _cut(book, point):
    """Exit only in the throwaway interpreter, never in a caller."""
    require(mp.parent_process() is not None, "child process required")

    class Interrupted(ReceiptJournal):
        def _reserve(self, owner, operation):
            super()._reserve(owner, operation)
            if point == "reserved":
                os._exit(71)

        @staticmethod
        def _row(db, owner, operation):
            row = ReceiptJournal._row(db, owner, operation)
            if point == "updating" and row == ("complete", 1):
                os._exit(73)
            return row

    sim, lease, approval, _, desired = prepare("full", Interrupted(**asdict(book)), cases(True)[0], "first")
    ticket = sim.simulate(lease, approval)
    if point == "issued":
        os._exit(72)
    after = sim.sample(lease, PANEL, ALL, dict(power=desired["power"], level=3, mute=False))
    require(sim.verify(lease, ticket, after).status == "complete", "missing verdict")
    if point == "committed":
        os._exit(74)


def join(child, code):
    child.join(60)
    if child.is_alive():
        child.terminate()
        child.join()
        raise TimeoutError("simulation worker")
    require(child.exitcode == code, f"expected {code}, received {child.exitcode}")
    child.close()


def interruptions(directory):
    book = ReceiptJournal.create(directory / "race.db", device=11)
    barrier = SPAWN.Barrier(2)
    pipes = [SPAWN.Pipe(duplex=False) for _ in range(2)]
    children = [SPAWN.Process(target=_race, args=(book, barrier, send)) for _, send in pipes]
    for child, (_, send) in zip(children, pipes, strict=True):
        child.start()
        send.close()
    for child in children:
        join(child, 0)
    winners = sorted(receive.recv() for receive, _ in pipes)
    for receive, _ in pipes:
        receive.close()
    require(winners == [0, 1] and not book.read(17, 1).settled, "writer collision")
    result = dict(contenders=winners, retry_attempts=[], settled=[], status=[])
    for code, point in enumerate(("reserved", "issued", "updating", "committed"), 71):
        book = ReceiptJournal.create(directory / (point + ".db"), device=11)
        child = SPAWN.Process(target=_cut, args=(book, point))
        child.start()
        join(child, code)
        row = trial("full", book, cases(True)[0], "retry")
        result["retry_attempts"].append(row[0])
        result["settled"].append(row[2])
        result["status"].append(row[3])
    require(result["retry_attempts"] == [0] * 4 and result["settled"] == [False] * 3 + [True]
            and result["status"] == ["unknown"] * 3 + ["complete"], "incorrect recovery")
    return result


def _phase(pipe, phase, seed, books, smoke):
    arms = measure(phase, seed, books, cases(smoke))
    pipe.send_bytes(encode(dict(arms=arms, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


def processes(directory, seed, smoke):
    books = {arm: create(directory, arm) for arm in ARMS}
    phases = {}
    for phase in PHASES:
        reader, writer = SPAWN.Pipe(duplex=False)
        child = SPAWN.Process(target=_phase, args=(writer, phase, seed, books, smoke))
        start = perf_counter_ns()
        child.start()
        writer.close()
        try:
            require(reader.poll(120), "replay worker timeout")
            data = json.loads(reader.recv_bytes())
        finally:
            reader.close()
            join(child, 0)
        elapsed = perf_counter_ns() - start
        phases[phase] = dict(data, elapsed_ns=elapsed,
                             steps_per_s=round(len(cases(smoke)) * len(ARMS) * 1e9 / elapsed, 4))
    return dict(seed=seed, phases=phases)


def check_run(run, seed, smoke):
    require(set(run) == {"seed", "phases"} and type(run["seed"]) is int and run["seed"] == seed
            and set(run["phases"]) == set(PHASES), "wrong phase or seed")
    panel = cases(smoke)
    for phase, data in run["phases"].items():
        elapsed = data["elapsed_ns"]
        require(set(data) == {"elapsed_ns", "rss_kib", "steps_per_s", "arms"}
                and type(data["rss_kib"]) is int and data["rss_kib"] > 0
                and type(elapsed) is int and elapsed > 0 and type(data["steps_per_s"]) is float
                and data["steps_per_s"] == round(len(panel) * len(ARMS) * 1e9 / elapsed, 4),
                "invalid process measurements")
        validate(data["arms"], phase, seed, ARMS, panel)
        require(all(sum(p[i] for arm in ARMS for p in data["arms"][arm]["samples"]) <= elapsed
                    for i in (1, 2)), "samples exceed phase time")


def git(*args):
    return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()


def sources():
    paths = ["s90_lanes/device/" + name + ".py" for name in (
        "__init__", "api", "recorded", "test_recorded", "test_invariants", "test_device")]
    paths += ["scripts/" + name + ".py" for name in (
        "replay_device_receipts", "test_device_receipts", "export_s90_matrix")]
    return {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def verify(doc, files, faults, smoke):
    revision, runs = doc["source_commit"], doc["runs"]
    seeds = SEEDS[:1] if smoke else SEEDS
    require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision)
            and type(runs) is list and len(runs) == len(seeds)
            and encode(doc) == encode(dict(SCOPE, source_commit=revision, sources=files,
                                           interruptions=faults, runs=runs)), "scope or pin drift")
    for run, seed in zip(runs, seeds, strict=True):
        check_run(run, seed, smoke)
    require(len({v["elapsed_ns"] for r in runs for v in r["phases"].values()})
            == len(PHASES) * len(seeds), "repeated measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("smoke", "write", "check"):
        mode.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    head, files = git("rev-parse", "HEAD"), sources()
    if args.write:
        require(not OUT.exists() and not git("status", "--short", "--", *files),
                "commit inputs first and preserve existing evidence")
    with TemporaryDirectory() as tmp:
        faults = interruptions(Path(tmp))
    if args.check:
        raw = OUT.read_bytes()
        doc = json.loads(raw)
        require(encode(doc) == raw, "recording changed")
    else:
        runs = []
        for seed in SEEDS[:1] if args.smoke else SEEDS:
            with TemporaryDirectory() as tmp:
                runs.append(processes(Path(tmp), seed, args.smoke))
        doc = dict(SCOPE, source_commit=head, sources=files, interruptions=faults, runs=runs)
    verify(doc, files, faults, args.smoke)
    if args.check:
        require(not git("diff", "--name-only", doc["source_commit"], "--", *files),
                "changed source inputs")
        with TemporaryDirectory() as tmp:
            check_run(processes(Path(tmp), 23, False), 23, False)
    require(files == sources() and head == git("rev-parse", "HEAD"), "late input drift")
    if args.write:
        publish_json(OUT, encode(doc), create_only=True)
    for run in doc["runs"]:
        retry = run["phases"]["retry"]["arms"]
        first = run["phases"]["first"]["arms"]
        print(run["seed"], "retries", [retry[a]["counts"]["duplicate_attempts"] for a in ARMS],
              "settled", [retry[a]["counts"]["settled"] for a in ARMS],
              "first CPU p95/p99 ratios", *[round(first["full"]["costs"][k] / first["parent"]["costs"][k], 3)
                                           for k in ("cpu_p95_ns", "cpu_p99_ns")])


if __name__ == "__main__":
    main()
