"""Measure opt-in hypothetical branch coverage and in-flight invalidation."""
import argparse
from contextlib import closing
from hashlib import sha256
from itertools import combinations, product
import json
from math import ceil, isfinite
import os
import re
import resource
import subprocess
import sys
from threading import Event
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.dream_worker import DreamWorker, propose
from s90_lanes.dreaming import DreamSession
from scripts.export_s90_matrix import publish_json
from scripts.replay_dream_lineage import ROOT, SEEDS, digest, encode, git, require, sources
from scripts.replay_dreaming26 import EVENTS, REQUESTS

OUTPUT = ROOT / "reports/s90-final/v3/DREAM-BACKGROUND-r54.json"
BINDING = dict(scope="private", actor="owner")
ARMS = ("empty", "pair", "planned", "background")
GATES = ("blind", "time", "revision", "background")
ACTIONS = ("same", "withdraw", "announce", "replace")
KINDS = ("reflection", "counterfactual", "association", "recombination",
         "alternate_subject", "alternate_time")
SCOPE = dict(schema="s90.dream.background.v1", parent="de5caac", implementation="4148e72",
             arms=list(ARMS), gates=list(GATES), host="NOT_RUN", generation_calls=0,
             scope="local synthetic R26 events, one trusted private actor, no persistent actions")


def calibration():
    return [EVENTS, EVENTS[:2] + [dict(EVENTS[2], polarity="negated")],
            [dict(EVENTS[0], polarity="negated")], [dict(e, state="withdrawn") for e in EVENTS]]


def panel():
    for statuses in product(("positive", "negated", "withdrawn"), repeat=3):
        for same_subject, same_time in product((True, False), repeat=2):
            rows = []
            for original, status in zip(EVENTS, statuses, strict=True):
                event = dict(original)
                if same_subject:
                    event["subject"] = EVENTS[0]["subject"]
                if same_time:
                    event["at_utc"] = EVENTS[0]["at_utc"]
                event["state" if status == "withdrawn" else "polarity"] = status
                rows.append(event)
            yield rows


def feasible(events):
    """Exhaust every active pair, independent of the planner's pivot and grouping."""
    live = [e for e in events if e["state"] == "active"]
    kinds = set(KINDS[:2]) if live else set()
    for a, b in combinations(live, 2):
        if a["polarity"] == b["polarity"]:
            kinds.update(KINDS[2:4])
        if a["subject"] != b["subject"]:
            kinds.add("alternate_subject")
        if a["at_utc"] != b["at_utc"]:
            kinds.add("alternate_time")
    return [k for k in KINDS if k in kinds]


def sync(session, events, arm="planned"):
    requests = [] if arm == "empty" else propose(events, actor="owner", now_utc=400)
    if arm == "pair":
        # Limit only two-source branches. All active supports remain available.
        latest = sorted((e for e in events if e["state"] == "active"),
                        key=lambda e: (-e["at_utc"], e["id"]))[:2]
        ids = [e["id"] for e in latest]
        requests = [r for r in requests if len(r["sources"]) == 1 or r["sources"] == ids]
    return session.project(events, requests, now_utc=400)


def inspect_packet(events, packet):
    require(packet["binding"] == BINDING and packet["memory_eligible"] is False
            and packet["persistent"] is False and packet["reality"]["write_count"] == 0
            and packet["reality"]["source_count"] == len(events), "reality separation")
    live = {e["id"]: e for e in events if e["state"] == "active"}
    kinds = []
    for item in packet["candidates"]:
        kind = item["kind"]
        kinds.append(kind)
        require(item["origin"] == "dreaming.candidate" and item["factuality"] == "hypothetical"
                and item["memory_eligible"] is False and item["reality_write"] is False, "unsafe candidate")
        roots = [live[key] for key, _ in item["sources"]]
        require(item["sources"] == [[e["id"], e["version"]] for e in roots]
                and item["predicate"] == [e["predicate"] for e in roots]
                and all((item["polarity"] != e["polarity"]) == (kind == "counterfactual")
                        for e in roots), "wrong provenance")
        field = {"alternate_subject": "subject", "alternate_time": "at_utc"}.get(kind)
        expected = sorted([e["id"], e["version"]] for e in live.values()
                          if field and e[field] == item[field])
        require(item["supports"] == expected, "wrong support")
        payload = {k: item[k] for k in ("kind", "sources", "supports", "actor", "subject",
                                       "predicate", "at_utc", "polarity")}
        identity = sha256(encode([BINDING["scope"], payload]).rstrip()).hexdigest()[:32]
        require(item["id"] == "dream:" + identity and item["actor"] == BINDING["actor"],
                "candidate identity drift")
    return kinds


def coverage_case(session, worker, revision, events, order, samples):
    before = digest(events)
    packets = {}
    for arm in order:
        start, cpu = perf_counter_ns(), process_time_ns()
        if arm == "background":
            worker.submit(events, revision=revision, expires_utc=410)
            require(worker.wait(5), "planner timeout")
            packet = worker.take(revision=revision)
        else:
            packet = sync(session, events, arm)
        samples[arm].append([(perf_counter_ns()-start)/1e6, (process_time_ns()-cpu)/1e6])
        packets[arm] = packet
    kinds = {a: inspect_packet(events, p) for a, p in packets.items()}
    wanted = feasible(events)
    require(digest(events) == before and not kinds["empty"] and kinds["planned"] == wanted
            and encode(packets["background"]) == encode(packets["planned"])
            and all(c in packets["planned"]["candidates"] for c in packets["pair"]["candidates"])
            and all(p["reality"] == packets["empty"]["reality"] for p in packets.values()),
            "incomplete or inconsistent branches")
    return dict(input_sha256=before, kinds=kinds,
                packets={a: digest(p) for a, p in packets.items()})


def denied(worker, revision, reason="dream unavailable"):
    try:
        worker.take(revision=revision)
    except ContractError as exc:
        require(str(exc) == reason, "unexpected rejection")
        return
    raise ValueError("old or duplicate packet escaped")


def delivery_case(index, action, stamp):
    events = calibration()[index]
    replacement = [dict(EVENTS[0], version=2, polarity="negated")]
    now, captured = 400, []
    ready, resume = Event(), Event()
    with closing(DreamWorker(**BINDING, clock=lambda: now)) as bg:
        project = bg._session.project

        def hold(*args, **kwargs):
            packet = project(*args, **kwargs)
            captured.append(packet)
            ready.set()
            require(resume.wait(5), "delivery barrier timeout")
            return packet

        with patch.object(bg._session, "project", hold):
            try:
                bg.submit(events, revision=1, expires_utc=410)
                require(ready.wait(5), "no first packet")
                if action == "withdraw":
                    bg.withdraw(revision=2)
                elif action == "announce":
                    denied(bg, 2)
                elif action == "replace":
                    bg.submit(replacement, revision=2, expires_utc=420)
                now = stamp
            finally:
                resume.set()
            require(bg.wait(5), "worker did not drain")

        expected = sync(DreamSession(**BINDING), events)
        require(len(captured) == 1 + (action == "replace")
                and encode(captured[0]) == encode(expected), "unmatched captured packet")
        current = action == "same"
        valid = current and stamp < 410
        if valid:
            packet = bg.take(revision=1)
            require(encode(packet) == encode(expected), "changed valid result")
        else:
            denied(bg, 1, "dream permission expired" if current else "dream unavailable")
            packet = None
        denied(bg, 1)
        new_result = None
        if action == "replace":
            new_result = bg.take(revision=2)
            require(encode(new_result) == encode(sync(DreamSession(**BINDING), replacement))
                    == encode(captured[1]), "lost replacement")
            denied(bg, 2)
        passes = dict(blind=captured[0] is not None, time=stamp < 410, revision=current,
                      background=packet is not None)
        return dict(index=index, action=action, stamp=stamp, expected=valid, passes=passes,
                    old_sha256=digest(expected), new_sha256=digest(new_result) if new_result else None)


def totals(rows, deliveries):
    counts = {a: sum(len(row["kinds"][a]) for row in rows) for a in ARMS}

    def released(valid):
        return {g: sum(row["passes"][g] for row in deliveries if row["expected"] is valid) for g in GATES}

    return dict(coverage=counts, stale=released(False), valid=released(True))


def quantiles(values):
    return [sorted(values)[ceil(len(values)*q)-1] for q in (.50, .95, .99)]


def worker(smoke=False, seed=11, reverse=False):
    events = calibration() if smoke else list(panel())
    rows, costs = [], {}
    samples = {a: [] for a in ARMS}
    session = DreamSession(**BINDING)
    control = session.project(EVENTS, REQUESTS, now_utc=400)
    require(sorted(inspect_packet(EVENTS, control)) == sorted(KINDS), "explicit control")
    with closing(DreamWorker(**BINDING, clock=lambda: 400)) as bg:
        for i, batch in enumerate(events):
            offset = (i + SEEDS.index(seed)) % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            rows.append(coverage_case(session, bg, i+1, batch, order[::-1] if reverse else order, samples))
    deliveries = [delivery_case(*args) for args in product(range(4), ACTIONS, (409, 410))]
    proof = dict(rows=rows, deliveries=deliveries, control_sha256=digest(control),
                 trace_sha256=digest([rows, deliveries]), **totals(rows, deliveries))
    for arm, values in samples.items():
        wall, cpu = zip(*values)
        costs[arm] = dict(samples=len(values), per_second=1000*len(values)/sum(wall),
                          cpu=quantiles(cpu), wall=quantiles(wall))
    return dict(evidence=proof, costs=costs, seed=seed, rss_kib=resource.getrusage(0).ru_maxrss)


def positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def verify(run, proof, n):
    rows, deliveries = proof["rows"], proof["deliveries"]
    batches = calibration() if n == 4 else list(panel())
    expected = [0, 12, 14, 14] if n == 4 else [0, 368, 400, 400]
    require(encode(run["evidence"]) == encode(proof) and len(rows) == len(batches) == n
            and [r["input_sha256"] for r in rows] == [digest(b) for b in batches]
            and len({r["input_sha256"] for r in rows}) == n
            and proof["trace_sha256"] == digest([rows, deliveries]), "trace drift")
    require([(r["index"], r["action"], r["stamp"]) for r in deliveries]
            == list(product(range(4), ACTIONS, (409, 410)))
            and all((r["new_sha256"] is not None) == (r["action"] == "replace") for r in deliveries),
            "delivery panel drift")
    counts = totals(rows, deliveries)
    for k, wanted in (("coverage", dict(zip(ARMS, expected))), ("valid", dict.fromkeys(GATES, 4)),
                      ("stale", dict(zip(GATES, (28, 12, 4, 0))))):
        require(encode(counts[k]) == encode(proof[k]) == encode(wanted), "wrong "+k)
    require(type(run["rss_kib"]) is int and run["rss_kib"] > 0 and set(run["costs"]) == set(ARMS),
            "incomplete timings")
    for measurement in run["costs"].values():
        require(type(measurement["samples"]) is int and measurement["samples"] == n
                and positive(measurement["per_second"])
                and all(len(seq) == 3 and all(positive(x) for x in seq) and seq == sorted(seq)
                        for seq in (measurement["cpu"], measurement["wall"])), "invalid cost")


def inputs():
    names = ("s90_lanes/dream_worker.py", "s90_lanes/test_dream_worker.py", "s90_lanes/test_dreaming.py",
             "scripts/replay_dream_worker.py", "scripts/test_replay_dream_worker.py", "scripts/export_s90_matrix.py")
    return {**sources(), **{name: sha256((ROOT/name).read_bytes()).hexdigest() for name in names}}


def spawn(seed, smoke):
    cmd = [sys.executable, "-B", "-m", "scripts.replay_dream_worker", "--worker"]
    if smoke:
        cmd.append("--smoke")
    start = perf_counter_ns()
    raw = subprocess.check_output(cmd, cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=90)
    elapsed = (perf_counter_ns()-start)/1e6
    run = json.loads(raw)
    return dict(run, cold_ms=(run.pop("ready")-start)/1e6, elapsed_ms=elapsed)


def verify_process(run, seed, reference, n):
    verify(run, reference, n)
    require(type(run["seed"]) is int and seed == run["seed"]
            and positive(run["cold_ms"]) and positive(run["elapsed_ms"])
            and run["cold_ms"] < run["elapsed_ms"]
            and all(v["wall"][-1] <= 1000*n/v["per_second"] and v["cpu"][-1] < run["elapsed_ms"]
                    for v in run["costs"].values())
            and sum(1000*n/v["per_second"] for v in run["costs"].values())
            <= run["elapsed_ms"] - run["cold_ms"], "process drift")


def measure():
    files, head = inputs(), git("rev-parse", "HEAD")
    require(not git("status", "--short", "--", *files), "commit measurement inputs first")
    runs = [spawn(seed, False) for seed in SEEDS]
    return dict(SCOPE, source_commit=head, inputs=files, runs=runs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for name in ("write", "check", "smoke"):
        mode.add_argument("--"+name, action="store_true")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        if args.check or args.write:
            cli.error("workers cannot publish")
        ready = perf_counter_ns()
        data = worker(smoke=args.smoke, seed=int(os.environ["PYTHONHASHSEED"]))
        print(json.dumps(dict(data, ready=ready), allow_nan=False))
        return
    if args.smoke:
        reference = worker(smoke=True, reverse=True)["evidence"]
        verify_process(spawn(11, True), 11, reference, 4)
    elif args.write or args.check:
        doc = measure() if args.write else json.loads(OUTPUT.read_bytes())
        require(set(doc) == set(SCOPE) | {"source_commit", "inputs", "runs"}
                and all(encode(doc[k]) == encode(v) for k, v in SCOPE.items())
                and re.fullmatch("[a-f0-9]{40}", doc["source_commit"])
                and doc["inputs"] == inputs(), "report scope or input drift")
        reference = worker(reverse=True)["evidence"]
        for seed, run in zip(SEEDS, doc["runs"], strict=True):
            verify_process(run, seed, reference, 108)
        if args.write:
            require(inputs() == doc["inputs"] and git("rev-parse", "HEAD") == doc["source_commit"], "late drift")
            publish_json(OUTPUT, encode(doc), create_only=True)
        require(OUTPUT.read_bytes() == encode(doc), "noncanonical report")
    else:
        cli.error("choose --smoke, --check or --write")
    print(len(reference["rows"]), reference["coverage"], reference["stale"], reference["valid"],
          reference["trace_sha256"][:12])


if __name__ == "__main__":
    main()
