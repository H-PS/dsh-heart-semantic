"""Compare immediate condition names with delayed per-task results in a private inbox."""
import argparse
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns, process_time_ns, time

from scripts.export_s90_matrix import publish_json
from s90_lanes.proactive import LocalAgenda, Principal, provision


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/PROACTIVE21-r34.json"
OWNER = Principal("fixture", "private")
ARMS = ("names", "batch", "bounded")
SEEDS = (11, 23, 47)
SMOKE = (("steady", 10, True), ("add", 11, True), ("add", 12, True), ("completed", 13, True))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def observe(path, arm, event, returned, positive):
    now = 10
    generation = provision(path, OWNER)
    agenda = LocalAgenda(path, generation, clock=lambda: now)
    other = LocalAgenda(path, generation, clock=lambda: now)

    def add(task):
        other.approve(OWNER, task, body=task, triggers=(10, 11, 11, 13),
                      expires_utc=15 if task == "plain" else 14, condition_id=None if task == "plain" else "free")

    add("first")
    add("plain")

    def change():
        nonlocal now
        if event == "add":
            add("later")
        elif event in ("completed", "revoked"):
            other.stop(OWNER, "first", reason=event)
        now = returned

    def sample(batch):
        require(batch.tasks == (("first", "free"),) and batch.observed_utc == 10, "wrong request")
        change()
        return batch.result(("first",) if positive else (), expires_utc=14 if arm == "batch" else 12)

    stop = Event()
    # End after the first admission window even with pending work.
    stop.wait = lambda timeout: True
    start, cpu = perf_counter_ns(), process_time_ns()
    if arm == "names":
        names = ("free",) if positive else ()
        change()
        count = len(agenda.tick(OWNER, satisfied=names))
    else:
        count = agenda.run_pending(OWNER, stop=stop, sample=sample)
    cost = ((perf_counter_ns() - start) / 1e6, (process_time_ns() - cpu) / 1e6)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        inbox = db.execute("SELECT task,body,delivered,coalesced FROM inbox ORDER BY task").fetchall()
        states = dict(db.execute("SELECT task,state FROM jobs"))
    received = [row[0] for row in inbox]
    expected_count = 1 + int(returned >= 11) + int(returned >= 13)
    require(len(received) == count and all(row == (row[0], row[0], returned, expected_count) for row in inbox),
            "receipt count, body, delivery time or coalescing drift")
    require(agenda.pending(OWNER) == tuple(sorted(k for k, v in states.items() if v == "pending")),
            "pending queue disagrees with SQL")
    return dict(received=received, states=states), cost


def expected(arm, event, returned, positive):
    states = {"plain": "delivered_local"}
    for task in (("first", "later") if event == "add" else ("first",)):
        if event in ("revoked", "completed"):
            state = event
        elif returned >= 14:
            state = "expired"
        elif positive and (arm == "names" or task == "first" and (arm == "batch" or returned < 12)):
            state = "delivered_local"
        else:
            state = "pending"
        states[task] = state
    return dict(received=sorted(k for k, v in states.items() if v == "delivered_local"), states=states)


def quantiles(values):
    ordered = sorted(values)
    return [ordered[ceil(len(ordered) * q / 100)-1] for q in (50, 95, 99)]


def compare(smoke=False, reverse=False):
    cases = SMOKE if smoke else tuple(product(("steady", "add", "completed", "revoked"),
                                             range(10, 15), (True, False)))
    costs = {arm: [] for arm in ARMS}
    counts = {arm: dict(plain=0, required=0, extra=0, late=0, unsampled=0) for arm in ARMS}
    rows = []
    start = perf_counter_ns()
    with TemporaryDirectory() as tmp:
        for index, case in enumerate(cases):
            trace = dict(case=case)
            required = set(expected("bounded", *case)["received"])
            for arm in (reversed(ARMS) if reverse != bool(index % 2) else ARMS):
                result, cost = observe(Path(tmp) / f"{index}-{arm}", arm, *case)
                require(result == expected(arm, *case), f"unexpected outcome {arm} {case}")
                costs[arm].append(cost)
                received = set(result["received"])
                require(required <= received, "lost timely delivery")
                extra = received - required
                totals = counts[arm]
                totals["plain"] += int("plain" in received)
                totals["required"] += int("first" in required)
                totals["extra"] += len(extra)
                totals["late"] += int("first" in extra)
                totals["unsampled"] += int("later" in extra)
                trace[arm] = result
            rows.append(trace)
    elapsed = (perf_counter_ns() - start) / 1e9
    return dict(evidence=dict(cases=len(cases), arms=counts, trace_sha256=sha256(encode(rows)).hexdigest()),
                triples_per_second=len(cases)/elapsed, costs_ms={
                    arm: dict(zip(("wall", "cpu"), map(quantiles, zip(*samples)))) for arm, samples in costs.items()})


def realtime():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "live.db"
        generation = provision(path, OWNER)
        agenda = LocalAgenda(path, generation)
        observer = LocalAgenda(path, generation)
        due = int(time()) + 2
        for task in ("first", "plain", "withdraw"):
            agenda.approve(OWNER, task, body=task, triggers=(due, due), expires_utc=due + 6,
                           condition_id=None if task == "plain" else "free")

        def sample(batch):
            require(batch.tasks == (("first", "free"), ("withdraw", "free")), "unexpected live request")
            observer.stop(OWNER, "withdraw", reason="revoked")
            return batch.result(("first", "withdraw"), expires_utc=due + 6)

        start = perf_counter_ns()
        delivered = agenda.run_pending(OWNER, sample=sample, stop=Event(), poll_seconds=0.1)
        elapsed = (perf_counter_ns() - start) / 1e6
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT task,body,delivered,coalesced FROM inbox ORDER BY task").fetchall()
            cancelled, = db.execute("SELECT count(*) FROM jobs WHERE task='withdraw' AND state='revoked'").fetchone()
        require(delivered == len(rows) == 2 and cancelled == 1 and observer.pending(OWNER) == (),
                "live delivery count or queue drift")
        require([r[0] for r in rows] == ["first", "plain"] and all(
            task == body == observer.read(OWNER, task).body and merged == 1 and due <= stamp < due+6
            for task, body, stamp, merged in rows), "unexpected live inbox")
        return dict(delivered=delivered, cancelled=cancelled, lag_s=[r[2]-due for r in rows], elapsed_ms=elapsed)


def sources():
    names = ("s90_lanes/proactive.py", "s90_lanes/test_proactive.py", "s90_lanes/test_agenda_runner.py",
             "s90_lanes/affect/api.py", "s90_lanes/capability/api.py", "s90_lanes/capability/runtime.py",
             "scripts/replay_agenda_runner.py", "scripts/test_replay_agenda_runner.py", "scripts/export_s90_matrix.py")
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def measure(smoke=False):
    head, inputs = git("rev-parse", "HEAD"), sources()
    runs = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        cmd = [sys.executable, "-B", "-m", "scripts.replay_agenda_runner", "--worker"]
        start = perf_counter_ns()
        raw = subprocess.check_output(cmd + (["--smoke"] if smoke else []), cwd=ROOT, timeout=90,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        runs.append(dict(json.loads(raw), cold_total_ms=(perf_counter_ns() - start) / 1e6))
    return dict(schema="s90.proactive21.runner.v1", source_sha256=inputs, source_commit=head, host="NOT_RUN",
                scope="private SQLite, synthetic condition evidence, no sender", runs=runs)


def verify(doc, smoke=False):
    require(doc["schema"] == "s90.proactive21.runner.v1" and doc["source_sha256"] == sources()
            and re.fullmatch("[a-f0-9]{40}", doc["source_commit"]) and doc["host"] == "NOT_RUN"
            and doc["scope"] == "private SQLite, synthetic condition evidence, no sender", "scope or inputs")
    seeds = SEEDS[:1] if smoke else SEEDS
    require(len(doc["runs"]) == len(seeds), "missing process")
    for run, seed in zip(doc["runs"], seeds, strict=True):
        require(type(run["seed"]) is int and run["seed"] == seed and type(run["rss_kib"]) is int
                and run["rss_kib"] > 0 and run["costs_ms"].keys() == set(ARMS), "wrong process")
        live = run["live"]
        require(type(live["delivered"]) is type(live["cancelled"]) is int and live["delivered"] == 2
                and live["cancelled"] == 1 and len(live["lag_s"]) == 2 and all(
                    type(t) is int and 0 <= t < 6 for t in live["lag_s"]), "invalid live window")
        for costs in run["costs_ms"].values():
            require(costs.keys() == {"wall", "cpu"}, "missing cost")
            for seq in costs.values():
                values = (*seq, run["cold_total_ms"], run["triples_per_second"], live["elapsed_ms"])
                require(len(seq) == 3 and all(type(x) in (float, int) and isfinite(x) and x > 0 for x in values)
                        and seq == sorted(seq) and max(seq[-1], live["elapsed_ms"]) < run["cold_total_ms"],
                        "invalid resource measurement")
    reference = compare(smoke, reverse=True)["evidence"]
    require(all(encode(run["evidence"]) == encode(reference) for run in doc["runs"]), "comparison drift")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    modes = cli.add_mutually_exclusive_group()
    for name in ("smoke", "write", "check"):
        modes.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.worker:
        result = compare(args.smoke)
        result.update(live=realtime(), seed=int(os.environ["PYTHONHASHSEED"]),
                      rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(json.dumps(result, allow_nan=False))
        return
    if args.write:
        require(not git("status", "--short", "--", *sources()), "commit measurement inputs first")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    verify(doc, args.smoke)
    if args.write:
        require(doc["source_sha256"] == sources() and doc["source_commit"] == git("rev-parse", "HEAD"),
                "inputs changed during measurement")
        publish_json(OUTPUT, encode(doc), create_only=True)
    print(doc["runs"][0]["evidence"])
    print([run["live"] for run in doc["runs"]])


if __name__ == "__main__":
    main()
