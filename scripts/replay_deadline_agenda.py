"""Compare bounded inbox schedules with an exhaustive, offline slot assignment."""
import argparse
from contextlib import closing
from hashlib import sha256
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import re
import resource
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns, process_time_ns
from typing import NamedTuple

from scripts.export_s90_matrix import publish_json
from scripts.replay_agenda_runner import OWNER, ROOT, SEEDS, encode, git, quantiles, require
from s90_lanes.deadline_agenda import DeadlineAgenda
from s90_lanes.proactive import LocalAgenda, provision

OUTPUT = ROOT / "reports/s90-final/v3/PROACTIVE21-r42.json"
SCOPE = dict(schema="s90.agenda.deadlines.v1", start_utc=10, generation_calls=0,
             external_calls=0, host="NOT_RUN", scope="synthetic local SQLite inbox")


class Case(NamedTuple):
    windows: tuple
    limit: int
    gate: str = ""
    mask: int = 0


class TieBreak(DeadlineAgenda):
    @staticmethod
    def _select(ready, now, limit, eligible):
        jobs = (r for r in ready if r["condition_id"] is None or eligible(r["task"], r["condition_id"]))
        return sorted(jobs, key=lambda r: (r["due"], r["expires"]))[:limit]


class Expiry(DeadlineAgenda):
    @staticmethod
    def _select(ready, now, limit, eligible):
        jobs = (r for r in ready if r["condition_id"] is None or eligible(r["task"], r["condition_id"]))
        return sorted(jobs, key=lambda r: r["expires"])[:limit]


ARMS = {"parent": LocalAgenda, "tie": TieBreak, "expiry": Expiry, "guarded": DeadlineAgenda}
A = ((9, 12), (9, 13), (10, 13), (11, 12))
BC = ((10, 11), (10, 12), (10, 13), (11, 12))
FIRST = Case(((9, 13), (10, 12), (11, 13)), 1, "a", 1)
LATER = Case(((9, 14), (10, 15), (10, 13)), 1, "b", 2)
SMOKE = (Case((A[1], BC[0], BC[3]), 1), Case((A[2], BC[0], BC[0]), 2), FIRST, LATER)


def maximum(case):
    """Try every task-to-second assignment, including a missing assignment."""
    options = []
    for task, (start, end) in zip("abc", case.windows, strict=True):
        slots = [t for t in range(max(start, 10), end)
                 if task != case.gate or (case.mask >> (t - 10)) & 1]
        options.append([None, *slots])
    return max(sum(t is not None for t in assignment) for assignment in product(*options)
               if all(t is None or assignment.count(t) <= case.limit for t in assignment))


def predict(case, arm, *, select=False):
    pending = dict(zip("abc", case.windows, strict=True))
    result = []
    for now in range(10, max(end for _, end in case.windows)):
        due = sorted((start, k, end) for k, (start, end) in pending.items() if start <= now < end)
        positive = bool(case.mask & (1 << (now - 10)))
        if select:
            rows = [dict(task=k, due=s, expires=e, condition_id="gate" if k == case.gate else None)
                    for s, k, e in due]
            admitted = DeadlineAgenda._select(rows, now, case.limit, lambda *_: positive)
            chosen = [row["task"] for row in admitted]
        else:
            eligible = [(s, k, e) for s, k, e in due if k != case.gate or positive]
            if arm == "tie":
                eligible.sort(key=lambda r: (r[0], r[2], r[1]))
            elif arm == "expiry" or (arm == "guarded" and all(k != case.gate for _, k, _ in due)):
                eligible.sort(key=lambda r: (r[2], r[0], r[1]))
            elif arm == "guarded":
                eligible = [x for x in eligible if x[2] == now+1] + [x for x in eligible if x[2] > now+1]
            chosen = [k for _, k, _ in eligible[:case.limit]]
        for task in chosen:
            start, _ = pending.pop(task)
            result.append((task, task, now, 1 + int(now > start)))
    return result


def check_inbox(case, arm, rows, states, count):
    expected = predict(case, arm)
    tasks = {row[0] for row in expected}
    require(rows == expected and len(tasks) == count == len(rows), "wrong receipt or batch")
    require(states == {k: "delivered_local" if k in tasks else "expired" for k in "abc"}, "wrong state")
    return tasks


def provision_case(path, case):
    generation = provision(path, OWNER)
    writer = LocalAgenda(path, generation, clock=lambda: 9)
    for k, (start, end) in zip("abc", case.windows, strict=True):
        triggers = (start, start) + ((start+1,) if start+1 < end else ())
        writer.approve(OWNER, k, body=k, triggers=triggers, expires_utc=end,
                       condition_id="gate" if k == case.gate else None)
    return generation


def observe(path, generation, case, arm):
    now, stop = 10, Event()
    queue = ARMS[arm](path, generation, clock=lambda: now)

    def advance(seconds):
        nonlocal now
        require(seconds == 1 and now < 15, "unexpected idle loop")
        now += 1
        return False

    def sample(batch):
        require(batch.tasks == ((case.gate, "gate"),) and batch.observed_utc == now, "wrong observation")
        positive = (case.mask >> (now - 10)) & 1
        return batch.result((case.gate,) if positive else (), expires_utc=now+1)

    stop.wait = advance
    start, cpu = perf_counter_ns(), process_time_ns()
    count = queue.run_pending(OWNER, stop=stop, limit=case.limit, sample=sample)
    cost = ((perf_counter_ns() - start)/1e6, (process_time_ns() - cpu)/1e6)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT task,body,delivered,coalesced FROM inbox ORDER BY rowid").fetchall()
        states = dict(db.execute("SELECT task,state FROM jobs"))
    check_inbox(case, arm, rows, states, count)
    require(queue.pending(OWNER) == () and queue.tick(OWNER, satisfied=("gate",)) == (), "queue reopened")
    return rows, cost


def tally(records):
    arms = {key: dict(delivered=0, gap=0, added=0, displaced=0, improved=0, regressed=0)
            for key in ARMS}
    total = 0
    for case, traces in records:
        ceiling = maximum(case)
        total += ceiling
        before = {x[0] for x in traces["parent"]}
        for key, rows in traces.items():
            current = {x[0] for x in rows}
            require(len(current) <= ceiling, "exceeded attainable deliveries")
            stats = arms[key]
            stats["delivered"] += len(current)
            stats["gap"] += ceiling - len(current)
            stats["added"] += len(current - before)
            stats["displaced"] += len(before - current)
            stats["improved"] += int(len(current) > len(before))
            stats["regressed"] += int(len(current) < len(before))
    return dict(cases=len(records), maximum=total, arms=arms, trace_sha256=sha256(encode(records)).hexdigest())


def compare(smoke=False, reverse=False):
    cases = list(SMOKE) if smoke else (
        [Case(w, n) for w, n in product(product(A, BC, BC), (1, 2))]
        + [c._replace(mask=m) for c, m in product((FIRST, LATER), range(8))])
    costs = {arm: [] for arm in ARMS}
    records = []
    start = perf_counter_ns()
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for i, case in enumerate(cases):
            source = root / f"initial-{i}"
            generation = provision_case(source, case)
            traces = {}
            for arm in (reversed(ARMS) if reverse != bool(i % 2) else ARMS):
                path = root / f"{arm}-{i}"
                path.write_bytes(source.read_bytes())
                traces[arm], cost = observe(path, generation, case, arm)
                costs[arm].append(cost)
            records.append((case, traces))
    elapsed = (perf_counter_ns() - start) / 1e9
    fixed = tally([row for row in records if not row[0].gate])
    varying = tally([row for row in records if row[0].gate])
    return dict(evidence=dict(fixed=fixed, varying=varying), cases_per_second=len(records)/elapsed,
                costs_ms={k: dict(zip(("wall", "cpu"), map(quantiles, zip(*v)))) for k, v in costs.items()})


def mixed_selection():
    """Only the in-memory ordering function, not additional SQL observations."""
    windows = [(d, e) for d in (9, 10, 11) for e in range(max(11, d+1), 14)]
    stats = dict(cases=0, improved=0, regressed=0, added=0, displaced=0)
    for values, k, m, n in product(product(windows, repeat=3), "abc", range(8), (1, 2)):
        case = Case(values, n, k, m)
        selected = predict(case, "guarded", select=True)
        require(selected == predict(case, "guarded"), "unexpected selection")
        before = {x[0] for x in predict(case, "parent")}
        after = {x[0] for x in selected}
        stats["cases"] += 1
        stats["improved"] += int(len(after) > len(before))
        stats["regressed"] += int(len(after) < len(before))
        stats["added"] += len(after-before)
        stats["displaced"] += len(before-after)
    return stats


def sources():
    names = ("s90_lanes/proactive.py", "s90_lanes/deadline_agenda.py", "s90_lanes/test_deadline_agenda.py",
             "s90_lanes/affect/api.py", "s90_lanes/capability/api.py", "s90_lanes/capability/runtime.py",
             "scripts/replay_agenda_runner.py", "scripts/export_s90_matrix.py",
             "scripts/replay_deadline_agenda.py", "scripts/test_replay_deadline_agenda.py")
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def measure():
    files, commit = sources(), git("rev-parse", "HEAD")
    require(not git("status", "--short", "--", *files), "commit inputs first")
    runs = []
    for seed in SEEDS:
        start = perf_counter_ns()
        raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_deadline_agenda", "--worker"],
                                      cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=150)
        runs.append(dict(json.loads(raw), cold_ms=(perf_counter_ns()-start)/1e6))
    return dict(SCOPE, source_commit=commit, inputs=files, runs=runs)


def verify(doc, expected):
    require(set(doc) == set(SCOPE) | {"inputs", "source_commit", "runs"}
            and all(encode(doc[k]) == encode(v) for k, v in SCOPE.items())
            and doc["inputs"] == sources() and re.fullmatch("[0-9a-f]{40}", doc["source_commit"])
            and len(doc["runs"]) == len(SEEDS), "invalid scope or inputs")
    for run, seed in zip(doc["runs"], SEEDS, strict=True):
        require(type(run["seed"]) is int and run["seed"] == seed
                and type(run["rss_kib"]) is int and run["rss_kib"] > 0
                and encode(run["evidence"]) == encode(expected)
                and run["costs_ms"].keys() == ARMS.keys(), "wrong process or replay")
        for costs in run["costs_ms"].values():
            require(costs.keys() == {"wall", "cpu"}, "missing timing")
            for series in costs.values():
                values = (*series, run["cases_per_second"], run["cold_ms"])
                require(all(type(t) in (int, float) and isfinite(t) and t > 0 for t in values)
                        and len(series) == 3 and series == sorted(series)
                        and series[-1] < run["cold_ms"], "invalid costs")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("smoke", "worker", "write", "check"):
        modes.add_argument("--" + mode, action="store_true")
    args = cli.parse_args()
    if args.smoke:
        print(encode(compare(smoke=True)["evidence"]).decode(), end="")
        return
    if args.worker:
        data = compare()
        data["evidence"]["selection"] = mixed_selection()
        data.update(seed=int(os.environ["PYTHONHASHSEED"]), rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(encode(data).decode(), end="")
        return
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure()
    expected = compare(reverse=True)["evidence"]
    expected["selection"] = mixed_selection()
    verify(doc, expected)
    if args.write:
        require(doc["source_commit"] == git("rev-parse", "HEAD") and doc["inputs"] == sources(),
                "measurement inputs changed")
        publish_json(OUTPUT, encode(doc), create_only=True)
    print(encode(expected).decode(), end="")


if __name__ == "__main__":
    main()
