"""Compare same-length rewrites against fresh, watermark-only and pinned reflections."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
import os
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from scripts import replay_reflection_sources as study
from scripts.export_s90_matrix import publish_json
from scripts.replay_feedback_recovery import denied, distribution
from scripts.replay_reflection_sources import BINDING, ROOT, SEEDS, digest, require
from s90_lanes.reflection import ReflectionSession
from s90_lanes.reflection_recovery import advance, initial

OUTPUT = ROOT / "reports/s90-final/v3/REFLECTION104-r40.json"
SCOPE = dict(schema="s90.reflection.restart.v1", host="NOT_RUN", blind="NOT_RUN",
             origin="synthetic single-writer evidence graphs", external_calls=0)


def fresh(rows, now):
    return ReflectionSession(**BINDING).project(rows, through=len(rows), now_utc=now)


def pinned(raw, rows, now, latest=None):
    pin = sha256(raw if latest is None else latest).hexdigest()
    return advance(raw, rows, expected_sha256=pin, through=len(rows), now_utc=now, **BINDING)


def sample(smoke):
    traces, histories = [], []
    unsafe = Counter(fresh=0, length_clock=0, pinned=0)
    refused = Counter()
    times = {"fresh": [], "pinned": []}
    changed = revivals = 0
    for left, right in study.pairs(smoke):
        for relation in study.RELATIONS:
            rows = study.scenario(left, right, relation)
            histories.append(rows)
            live = ReflectionSession(**BINDING)
            stamp = initial(**BINDING, now_utc=0)
            for n, now in [(i, i) for i in range(13)] + [(12, 13), (13, 13)]:
                prefix = rows[:n]
                expected = live.project(prefix, through=n, now_utc=now)
                for arm in (("fresh", "pinned") if len(traces)%2 else ("pinned", "fresh")):
                    start, cpu = perf_counter_ns(), process_time_ns()
                    if arm == "fresh":
                        actual = fresh(prefix, now)
                    else:
                        stamp, actual = pinned(stamp, prefix, now)
                    times[arm].append((perf_counter_ns()-start, process_time_ns()-cpu))
                    require(actual == expected, "valid recovery changed")
                traces.append(expected)
                if (n, now) == (12, 13):
                    expired = stamp
            altered = rows[:-1] + [study.evidence(13, "schedule", "unknown", "unrelated")]
            # First three are independent attacks on the saved log or clock.
            # The final control replaces the saved checkpoint itself.
            cases = (("same_length", stamp, altered, 13), ("short", stamp, rows[:-1], 13),
                     ("expiry", expired, rows[:-1], 12))
            for name, saved, replacement, now in cases:
                view = fresh(replacement, now)
                require(view != traces[-1 if saved == stamp else -2], "ineffective control")
                unsafe["fresh"] += 1
                bound = json.loads(saved)
                if len(replacement) >= bound["through"] and now >= bound["as_of_utc"]:
                    unsafe["length_clock"] += 1
                if name == "same_length":
                    changed += 1
                    previous = {c["candidate"]: c["status"] for c in traces[-1]["candidates"]}
                    revivals += sum(c["status"] == "supported" and previous[c["candidate"]] != "supported"
                                    for c in view["candidates"])
                denied(lambda: pinned(saved, replacement, now))
                refused[name] += 1
            denied(lambda: pinned(expired, rows[:-1], 13, latest=stamp))
            refused["stale"] += 1
    evidence = dict(cases=len(histories), valid_reads=len(traces), unsafe=unsafe, refused=refused,
                    changed_views=changed, support_revivals=revivals,
                    input_sha256=digest(histories), trace_sha256=digest(traces))
    return dict(evidence=evidence, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                **{arm: distribution(values) for arm, values in times.items()})


def check_runs(runs, expected, count):
    require(len(runs) == count, "wrong run count")
    for run in runs:
        require(digest(run["evidence"]) == digest(expected), "wrong evidence")
        for arm in ("fresh", "pinned"):
            metrics = run[arm]
            require(all(type(v) in (int, float) and isfinite(v) and v > 0
                        for v in (*metrics.values(), run["rss_kib"]))
                    and type(metrics["samples"]) is int and metrics["samples"] == expected["valid_reads"]
                    and all(metrics[k+"_p50_ms"] <= metrics[k+"_p95_ms"] <= metrics[k+"_p99_ms"]
                            for k in ("cpu", "wall")), "invalid measurements")


def sources():
    names = ("s90_lanes/reflection_recovery.py", "s90_lanes/test_reflection_recovery.py",
             "scripts/replay_reflection_recovery.py", "scripts/test_reflection_recovery_replay.py",
             "scripts/replay_feedback_recovery.py", "scripts/export_s90_matrix.py")
    return {**study.sources(), **{k: sha256((ROOT/k).read_bytes()).hexdigest() for k in names}}


def measure():
    inputs = sources()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    runs = []
    for seed in SEEDS:
        cmd = [sys.executable, "-B", "-m", "scripts.replay_reflection_recovery", "--worker"]
        start = perf_counter_ns()
        raw = subprocess.check_output(cmd, cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=60)
        runs.append(dict(json.loads(raw), seed=seed, cold_total_ms=(perf_counter_ns()-start)/1e6))
    require(inputs == sources() and head == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "changed inputs")
    return dict(SCOPE, source_sha256=inputs, source_commit=head, runs=runs)


def verify(doc):
    require(all(digest(doc[k]) == digest(v) for k,v in SCOPE.items())
            and re.fullmatch("[a-f0-9]{40}", doc["source_commit"]) and doc["source_sha256"] == sources(),
            "wrong scope or changed input")
    expected = sample(False)["evidence"]
    reference = study.compare()["evidence"]
    require(all(expected[k] == reference[k] for k in ("input_sha256", "trace_sha256"))
            and expected["valid_reads"] == reference["prefix_checks"], "uninterrupted trace changed")
    check_runs(doc["runs"], expected, len(SEEDS))
    for run, seed in zip(doc["runs"], SEEDS, strict=True):
        require(type(run["seed"]) is int and run["seed"] == seed
                and type(run["cold_total_ms"]) in (int, float) and isfinite(run["cold_total_ms"])
                and max(run[k]["wall_p99_ms"] for k in ("fresh", "pinned")) < run["cold_total_ms"],
                "invalid worker record")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    for name in ("smoke", "worker", "check", "write"):
        modes.add_argument("--"+name, action="store_true")
    args = cli.parse_args()
    if args.worker or args.smoke:
        print(json.dumps(sample(args.smoke)))
        return
    if args.write:
        require(not subprocess.check_output(["git", "status", "--short", "--", *sources()], cwd=ROOT),
                "commit study inputs first")
    doc = measure() if args.write else json.loads(OUTPUT.read_bytes())
    verify(doc)
    if args.write:
        publish_json(OUTPUT, (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)+"\n").encode(),
                     create_only=True)
    print(doc["runs"][0]["evidence"])


if __name__ == "__main__":
    main()
