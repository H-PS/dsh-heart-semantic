"""Ordered error-type pairs under four source relationships. No host or model calls."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter_ns, process_time_ns

from scripts.replay_reflection104 import BINDING, evidence, candidate, record
from s90_lanes.reflection import ReflectionSession

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/REFLECTION104-r32.json"
SEEDS = (11, 23, 47)
TYPES = ("listening", "memory", "understanding", "expression", "timing", "execution")
RELATIONS = ("alias", "derived", "independent", "different_subject")


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def pairs(smoke):
    return [TYPES[:2]] if smoke else permutations(TYPES, 2)


def scenario(left, right, relation):
    subject = "another" if relation == "different_subject" else "observed"
    return [
        evidence(1, "receipt", "confirmed", "receipt"),
        evidence(2, "display", "confirmed", "left", parent=1),
        evidence(3, "feedback", "confirmed", "first", parent=2),
        candidate(4, "a", left, "observed", 3),
        {"alias": evidence(5, "feedback", "confirmed", "first", parent=2),
         "derived": evidence(5, "effect", "confirmed", "other-leaf", parent=1),
         "independent": evidence(5, "receipt", "confirmed", "other-root"),
         "different_subject": evidence(5, "feedback", "confirmed", "first", parent=2)}[relation],
        candidate(6, "b", right, subject, 5),
        evidence(7, "message", "unknown", "uncertain"),
        candidate(8, "a", left, "observed", 7),
        evidence(9, "message", "missing", "absent"),
        candidate(10, "b", right, subject, 9),
        evidence(11, "message", "confirmed", "extra", expires_utc=13),
        candidate(12, "a", left, "observed", 11),
        record(13, "withdraw", source=1),
    ]


def compare(smoke=False):
    counts = {k: Counter(supported=0, ambiguous=0, overclaim=0, overblock=0)
              for k in ("separate", "leaf", "global_root", "current")}
    inputs, outputs, costs = [], [], []
    totals = Counter()
    start = perf_counter_ns()
    for left, right in pairs(smoke):
        for relation in RELATIONS:
            rows = scenario(left, right, relation)
            inputs.append(rows)
            live = ReflectionSession(**BINDING)
            expected = "ambiguous" if relation in ("alias", "derived") else "supported"
            # The extra read at through=12 isolates expiry from the subsequent withdrawal.
            for n, now in [(i, i) for i in range(13)] + [(12, 13), (13, 13)]:
                tick = process_time_ns()
                packet = live.project(rows[:n], through=n, now_utc=now)
                costs.append(process_time_ns()-tick)
                require(packet == ReflectionSession(**BINDING).project(rows[:n], through=n, now_utc=now),
                        "fresh and continuous projections differ")
                outputs.append(packet)
                status = {c["candidate"]: c["status"] for c in packet["candidates"]}
                if n < 6:
                    target = {} if n < 4 else {"a": "supported"}
                elif n == 13:
                    target = {"a": "unknown", "b": "supported" if relation == "independent" else "missing"}
                    totals["root_withdrawals"] += 1
                else:
                    target = {"a": "supported" if now == 12 else expected, "b": expected}
                    if n == 12 and now == 13 and expected == "ambiguous":
                        totals["restored_ambiguity"] += 1
                require(status == target, (left, right, relation, n, now, status, target))
                require("experiences" not in packet and "personality" not in packet, "unexpected output")
                if n != 6:
                    continue
                a, b = packet["candidates"]
                leaf = a["evidence"] == b["evidence"] and a["subject"] == b["subject"]
                shared = a["roots"] == b["roots"]
                for actual in status.values():
                    predictions = dict(separate="supported", current=actual,
                                       leaf="ambiguous" if leaf else "supported",
                                       global_root="ambiguous" if shared else "supported")
                    for arm, observed in predictions.items():
                        counts[arm][observed] += 1
                        if observed != expected:
                            counts[arm]["overclaim" if observed == "supported" else "overblock"] += 1
    elapsed = perf_counter_ns()-start
    costs.sort()
    return dict(evidence=dict(totals, cases=len(inputs), prefix_checks=len(outputs), counts=counts,
                              input_sha256=digest(inputs), trace_sha256=digest(outputs)),
                cpu_ms=[costs[ceil(q*len(costs))-1]/1e6 for q in (.5, .95, .99)],
                checks_per_s=len(costs)*1e9/elapsed, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def sources():
    files = ("scripts/replay_reflection104.py", "scripts/replay_reflection_sources.py",
             "scripts/test_reflection_sources.py", "s90_lanes/reflection.py",
             "s90_lanes/test_reflection.py", "s90_lanes/test_reflection_sources.py",
             "s90_lanes/attested_prefix.py", "s90_lanes/integration/views.py", "s90_lanes/affect/api.py")
    return {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in files}


def measure(smoke=False):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inputs = sources()
    runs = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        cmd = [sys.executable, "-B", "-m", "scripts.replay_reflection_sources", "--worker"]
        start = perf_counter_ns()
        raw = subprocess.check_output(cmd+(["--smoke"] if smoke else []), cwd=ROOT,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=60)
        runs.append(dict(json.loads(raw), seed=seed, cold_total_ms=(perf_counter_ns()-start)/1e6))
    require(inputs == sources(), "changed inputs")
    return dict(schema="s90.reflection.sources.v1", origin="synthetic evidence graphs", host="NOT_RUN",
                blind="NOT_RUN", external_calls=0, runs=runs, source_commit=head, source_sha256=inputs)


def verify(doc, smoke=False):
    require(doc["schema"] == "s90.reflection.sources.v1" and doc["origin"] == "synthetic evidence graphs"
            and doc["host"] == doc["blind"] == "NOT_RUN" and type(doc["external_calls"]) is int
            and doc["external_calls"] == 0 and doc["source_sha256"] == sources()
            and re.fullmatch("[a-f0-9]{40}", doc["source_commit"]), "wrong scope or inputs")
    require(tuple(run["seed"] for run in doc["runs"]) == (SEEDS[:1] if smoke else SEEDS),
            "wrong runs")
    expected = compare(smoke)["evidence"]
    for run in doc["runs"]:
        require(digest(run["evidence"]) == digest(expected), "changed comparison")
        cpu = run["cpu_ms"]
        require(len(cpu) == 3 and all(type(v) in (int, float) and isfinite(v) and v > 0
                for v in (*cpu, run["cold_total_ms"], run["checks_per_s"], run["rss_kib"]))
                and cpu[0] <= cpu[1] <= cpu[2] <= run["cold_total_ms"], "invalid measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    for name in ("smoke", "check", "write"):
        mode.add_argument("--"+name, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(compare(args.smoke)))
        return
    if args.write:
        require(not subprocess.check_output(["git", "status", "--short", "--", *sources()], cwd=ROOT),
                "commit comparison inputs first")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    verify(doc, args.smoke)
    if args.write:
        with NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write((json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
        try:
            require(json.loads(temp.read_bytes()) == doc, "incomplete write")
            temp.chmod(0o644)
            temp.replace(OUTPUT)
        finally:
            temp.unlink(missing_ok=True)
    print(doc["runs"][0]["evidence"])


if __name__ == "__main__":
    main()
