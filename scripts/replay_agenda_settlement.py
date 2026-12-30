"""Compare a restorable whole agenda with a separately retained private inbox."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes import settled_agenda as split
from s90_lanes.deadline_agenda import DeadlineAgenda
from s90_lanes.proactive import LocalAgenda, provision
from scripts.calibrate_agenda_settlement import EVENTS, approve, observed
from scripts.export_s90_matrix import publish_json
from scripts.replay_agenda_runner import OWNER, ROOT, SEEDS, encode, git, quantiles, require
from scripts.replay_deadline_agenda import sources as prior_sources

OUTPUT = ROOT / "reports/s90-final/v3/AGENDA-SETTLEMENT-r53.json"
ARMS = ("single", "sealed", "volatile", "settled")
TASKS = ("first", "plain")
SCOPE = dict(schema="s90.agenda.settlement.v1", parent="2cb99dc", implementation="1643f1c",
             arms=list(ARMS), host="NOT_RUN", generation_calls=0, external_calls=0,
             scope="closed local files, two R34 approvals, synthetic time and conditions")


def panel(smoke):
    if smoke:
        return [("sample", "steady", False, 10, 14), ("sample", "delivered_local", True, 12, 11),
                ("stop", "completed", "plain", False), ("clock", "first", True)]
    return [*product(("sample",), EVENTS, (False, True), range(10, 14), (11, 14)),
            *product(("stop",), ("completed", "revoked"), TASKS, (False, True)),
            *product(("clock",), TASKS, (False, True))]


def ablate(arm):
    if arm == "volatile":
        return patch.object(split.SettledAgenda, "stop", LocalAgenda.stop)
    if arm == "sealed":
        def exact(db, digest):
            require(split._pending_digest(db) == digest, "pending mismatch")
        return patch.object(split, "_recover", exact)
    return nullcontext()


def rosters(root, arm):
    data, host = root/"data", root/"host"
    data.mkdir()
    host.mkdir()
    if arm == "single":
        path = data/"agenda.db"
        generation = provision(path, OWNER)
        return path, path, lambda t: DeadlineAgenda(path, generation, clock=lambda: t)
    generation = split.provision_settled(data, host, OWNER)
    return data/"pending.db", host/"settled.db", lambda t: split.SettledAgenda(
        data, host, generation, clock=lambda: t)


def sample_case(arm, path, book, at, event, reset, t, deadline):
    initial = path.read_bytes()
    backups, original = [], []
    def sample(batch):
        require(batch.tasks == (("first", "free"),) and batch.observed_utc == 10, "unexpected observation")
        if event == "delivered_local":
            receipt, = at(10).tick(OWNER, satisfied=("free",), limit=1)
            require(receipt.task == "first", "wrong effect")
        elif event != "steady":
            require(at(10).stop(OWNER, "first", reason=event).state == event, "wrong stop")
        original.extend(observed(book))
        backups.append(path.read_bytes())
        if reset:
            path.write_bytes(initial)
        return batch.result(("first",), expires_utc=deadline)

    clock = iter((10, t))
    agenda = at(10)
    agenda._clock = lambda: next(clock)
    stop = Event()
    stop.wait = lambda _: True  # observe a single admission, then renew evidence explicitly
    blocked = False
    try:
        first_pass = agenda.run_pending(OWNER, stop=stop, sample=sample)
    except ValueError as exc:
        require(str(exc) == "pending mismatch", "unexpected gate")
        blocked, first_pass = True, 0
    late = event != "steady" and reset and arm == "single"
    require(len(backups) == 1 and blocked == (arm == "sealed" and reset and event != "steady"),
            "unexpected intervention")
    require(original == ([["first", 10, 1]] if event == "delivered_local" else []), "wrong original receipt")
    if blocked:
        require(observed(book) == original, "partial blocked effect")
        path.write_bytes(backups[0])
    eligible = event == "steady" or late
    admitted = eligible and t < deadline
    require(first_pass == (0 if blocked else 1 + int(admitted)), "invalid first admission")
    more = [r.task for r in at(t).tick(OWNER, satisfied=("free",))]
    require(more == (["plain"] if blocked else ["first"] if eligible and not admitted else []),
            "wrong continuation")
    names = (["first", "plain"] if admitted else ["plain", "first"] if eligible else ["plain"])
    expected = ([] if late else original) + [[name, t, 1 + int(t >= 11) + int(t >= 13)] for name in names]
    state = "delivered_local" if eligible else event
    require(at(t).inspect(OWNER, "first").state == state, "wrong terminal status")
    require(observed(book) == expected, "wrong time, identity or merge")
    return t, dict(late=first_pass + len(more) - 1 - int(event == "steady"), blocked=int(blocked),
                   preserved=1 + int(event == "steady"), first_pass=first_pass, retry=more, before=original)


def gap_case(arm, path, at, partial, reason, victim, retry):
    complete = path.read_bytes()
    path.write_bytes(partial)
    try:
        at(11).stop(OWNER, victim, reason=reason)
        require(arm == "single", "partial queue gave a receipt")
    except ValueError as exc:
        require(arm != "single" and str(exc) == "pending mismatch", "unexpected stop rejection")
    path.write_bytes(complete)
    if retry:
        at(12).stop(OWNER, victim, reason=reason)
    sent = [r.task for r in at(12).tick(OWNER, satisfied=("free",))]
    late = not retry and arm in ("single", "volatile")
    require(sent == [k for k in TASKS if k != victim or late], "wrong catch-up effects")
    require(at(12).inspect(OWNER, victim).state == ("delivered_local" if late else reason), "lost stop")
    return 12, dict(late=int(victim in sent), blocked=0, preserved=len(sent)-int(victim in sent))


def clock_case(arm, path, at, partial, victim, gap):
    complete = path.read_bytes()
    if gap:
        path.write_bytes(partial)
    try:
        at(15).read(OWNER, victim)
    except ValueError as exc:
        refusal = str(exc)
        expected = "unknown task" if gap and victim == "plain" else "not in local inbox"
        require(refusal == ("pending mismatch" if gap and arm != "single" else expected), "wrong refusal")
    else:
        raise ValueError("unearned local receipt")
    if gap:
        path.write_bytes(complete)
    try:
        sent = [r.task for r in at(13).tick(OWNER, satisfied=("free",))]
        require(gap and arm == "single" and sent == list(TASKS), "clock rollback admitted")
    except ValueError as exc:
        require(str(exc) == "reminder clock regression" and not (gap and arm == "single"), "wrong clock")
        sent = []
    return 15, dict(late=len(sent), blocked=0, preserved=0, refusal=refusal)


def attempt(root, arm, case):
    path, book, at = rosters(root, arm)
    approve(at(10), "first")
    partial = path.read_bytes()
    approve(at(10), "plain")
    start, cpu = perf_counter_ns(), process_time_ns()
    if case[0] == "sample":
        t, record = sample_case(arm, path, book, at, *case[1:])
    elif case[0] == "stop":
        t, record = gap_case(arm, path, at, partial, *case[1:])
    else:
        t, record = clock_case(arm, path, at, partial, *case[1:])
    rows = observed(book)
    require(not at(t).pending(OWNER) and not at(t).tick(OWNER, satisfied=("free",)), "queue reopened")
    for task, when, merged in rows:
        item = at(t).read(OWNER, task)
        require(item.body == task and item.receipt.settled_utc == when and item.receipt.coalesced == merged,
                "mismatched inbox")
    if case[0] != "sample":
        require(len(rows) == record["late"] + record["preserved"]
                and all(row[1:] == ([12, 2] if case[0] == "stop" else [13, 3]) for row in rows),
                "bad receipt total or merge")
    costs = (perf_counter_ns()-start)/1e6, (process_time_ns()-cpu)/1e6
    return dict(record, inbox=rows), costs, sum(p.stat().st_size for p in {path, book})


def totals(rows, key):
    return {a: sum(r["arms"][a][key] for r in rows) for a in ARMS}


def worker(seed, smoke=False, reverse=False):
    rows = []
    costs = {arm: [] for arm in ARMS}
    sizes = dict.fromkeys(ARMS, 0)
    for i, case in enumerate(panel(smoke)):
        offset = (i + SEEDS.index(seed)) % len(ARMS)
        order = ARMS[offset:] + ARMS[:offset]
        arms = {}
        for arm in reversed(order) if reverse else order:
            with TemporaryDirectory() as temp, ablate(arm):
                arms[arm], cost, size = attempt(Path(temp), arm, case)
                costs[arm].append(cost)
                sizes[arm] = max(sizes[arm], size)
        rows.append(dict(case=list(case), arms=arms))
    proof = dict(rows=rows, trace_sha256=sha256(encode(rows)).hexdigest(),
                 **{key: totals(rows, key) for key in ("late", "blocked", "preserved")})
    metrics = {}
    for arm, values in costs.items():
        wall, cpu = zip(*values)
        metrics[arm] = dict(samples=len(values), store_bytes=sizes[arm], per_second=1000*len(values)/sum(wall),
                            wall=quantiles(wall), cpu=quantiles(cpu))
    return dict(seed=seed, evidence=proof, metrics=metrics, rss_kib=resource.getrusage(0).ru_maxrss)


def verify(run, seed, reference, smoke):
    cases = panel(smoke)
    n = len(cases)
    require(type(run["seed"]) is int and run["seed"] == seed
            and encode(run["evidence"]) == encode(reference)
            and [tuple(r["case"]) for r in reference["rows"]] == cases
            and reference["trace_sha256"] == sha256(encode(reference["rows"])).hexdigest()
            and len(set(cases)) == (4 if smoke else 76), "evidence drift")
    for key, expected in (("late", [4, 0, 1, 0] if smoke else [32, 0, 4, 0]),
                          ("blocked", [0, 1 if smoke else 24, 0, 0]),
                          ("preserved", [4 if smoke else 88]*4)):
        require(totals(reference["rows"], key) == reference[key]
                and encode(reference[key]) == encode(dict(zip(ARMS, expected))), "unexpected totals")

    def positive(x):
        return type(x) in (int, float) and isfinite(x) and x > 0

    require(type(run["rss_kib"]) is int and run["rss_kib"] > 0
            and positive(run["cold_ms"]) and positive(run["elapsed_ms"])
            and run["cold_ms"] < run["elapsed_ms"] and set(run["metrics"]) == set(ARMS), "bad process")
    for m in run["metrics"].values():
        require(type(m["samples"]) is int and m["samples"] == n
                and type(m["store_bytes"]) is int and m["store_bytes"] > 0
                and positive(m["per_second"]) and 1000*n/m["per_second"] < run["elapsed_ms"]
                and all(len(seq) == 3 and all(positive(v) for v in seq)
                        and seq == sorted(seq) and seq[-1] < run["elapsed_ms"]
                        for seq in (m["wall"], m["cpu"])), "bad measurement")


def inputs():
    names = ("scripts/calibrate_agenda_settlement.py", "s90_lanes/settled_agenda.py",
             "s90_lanes/test_settled_agenda.py", "scripts/replay_agenda_settlement.py",
             "scripts/test_agenda_settlement.py")
    return {**prior_sources(), **{name: sha256((ROOT/name).read_bytes()).hexdigest() for name in names}}


def spawn(seed, smoke=False):
    args = [sys.executable, "-B", "-m", "scripts.replay_agenda_settlement", "--worker"]
    if smoke:
        args.append("--smoke")
    start = perf_counter_ns()
    raw = subprocess.check_output(args, cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=240)
    elapsed = (perf_counter_ns()-start)/1e6
    run = json.loads(raw)
    cold = (run.pop("ready")-start)/1e6
    return dict(run, cold_ms=cold, elapsed_ms=elapsed)


def measure():
    files, head = inputs(), git("rev-parse", "HEAD")
    require(not git("status", "--short", "--", *files), "commit inputs first")
    runs = [spawn(seed) for seed in SEEDS]
    return dict(SCOPE, inputs=files, source_commit=head, runs=runs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for name in ("write", "smoke", "check"):
        mode.add_argument("--"+name, action="store_true")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        if args.write or args.check:
            cli.error("workers cannot publish or verify")
        start = perf_counter_ns()
        run = worker(int(os.environ["PYTHONHASHSEED"]), args.smoke)
        print(json.dumps(dict(run, ready=start), allow_nan=False))
        return
    if not (args.write or args.check or args.smoke):
        cli.error("choose --write, --check or --smoke")
    if args.smoke:
        data = spawn(11, True)
        reference = worker(11, True, reverse=True)["evidence"]
        verify(data, 11, reference, True)
    else:
        doc = measure() if args.write else json.loads(OUTPUT.read_bytes())
        require(set(doc) == set(SCOPE) | {"source_commit", "inputs", "runs"}
                and all(encode(doc[k]) == encode(v) for k, v in SCOPE.items()) and inputs() == doc["inputs"]
                and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]), "scope drift")
        reference = worker(11, reverse=True)["evidence"]
        for run, seed in zip(doc["runs"], SEEDS, strict=True):
            verify(run, seed, reference, False)
        if args.write:
            require(git("rev-parse", "HEAD") == doc["source_commit"] and inputs() == doc["inputs"], "late drift")
            publish_json(OUTPUT, encode(doc), create_only=True)
        require(OUTPUT.read_bytes() == encode(doc), "noncanonical report")
    print(len(reference["rows"]), reference["late"], reference["blocked"],
          reference["preserved"], reference["trace_sha256"][:12])


if __name__ == "__main__":
    main()
