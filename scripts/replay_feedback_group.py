"""Paired synthetic requests with and without group-wide ownership checks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter_ns, process_time_ns

from scripts.feedback_group_cases import counts, localize, member
from scripts.replay_feedback102 import message
from scripts import replay_feedback_recovery as single
from scripts.replay_feedback_recovery import denied, digest, distribution, require
from s90_integrated.schema import ContractError
from s90_lanes.feedback import FeedbackSession
from s90_lanes.feedback_group import FeedbackGroup

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/FEEDBACK-GROUP-r40.json"
ARMS = ("independent", "visible", "group")
NAMES = ("left", "right")
SCOPE = dict(schema="s90.feedback.group.replay.v1", host="NOT_RUN", external_calls=0,
             scope="synthetic exclusive evidence, two audiences, same message positions")


def binding():
    return dict(group="room", members=[member(n) for n in NAMES])


def options(records, now, audience="right"):
    return dict(records=records, through=counts(records), now_utc=now, audience=audience)


def restart(raw, records, now, who):
    return FeedbackGroup.restore_and_project(raw, expected_sha256=sha256(raw).hexdigest(),
                                             **binding(), **options(records, now, who))


def independent(records, now):
    return {name: FeedbackSession(**member(name)).project(rows, through=len(rows), now_utc=now)
            for name, rows in records.items()}


def visible_ids(packet, rows):
    keys = set()
    for claim in packet["feedback"]:
        keys.add(("display", rows[claim["display"]-1]["evidence"]))
        if "effect" in claim:
            keys.add(("operation", claim["effect"]["operation"]))
    return keys


def request(arm, records, now):
    if arm == "group":
        return FeedbackGroup(**binding()).project(**options(records, now))
    packets = independent(records, now)
    if arm == "visible":
        left, right = (visible_ids(packets[n], records[n]) for n in NAMES)
        if not left.isdisjoint(right):
            return None
    return packets["right"]


def collisions(records, base):
    """Keep the right-hand log valid in isolation. Change one identity at a time."""
    left, right = records["left"], records["right"]
    index = base[-1]["display"]-1
    display = list(right)
    display[index] = dict(right[index], evidence=left[index]["evidence"])
    yield "display", dict(left=left, right=display)
    if base[-1]["about"] == "effect":
        operation = next(r["operation"] for r in left if r.get("kind") == "attempt")
        changed = [dict(r, operation=operation) if "operation" in r else r for r in right]
        yield "operation", dict(left=left, right=changed)


def compare_conflict(records, now):
    outcome = {}
    for arm in ARMS:
        try:
            view = request(arm, records, now)
        except ContractError:
            if arm != "group":
                raise
            view = None
        outcome[arm] = int(view is not None and bool(view["feedback"]))
    require(outcome["independent"] == 1 and outcome["group"] == 0, "ownership counterexample")
    return outcome


def recovery(base, original, records, now, expected):
    before = FeedbackGroup(**binding())
    before.project(**options(original, 30))
    first = before.checkpoint()
    for who in NAMES:
        live, view = restart(first, records, now, who)
        require(view == expected[who], "new tail ignored or wrong audience on restart")
    final = live.checkpoint()
    denied(lambda: FeedbackGroup.restore_and_project(
        first, expected_sha256=sha256(final).hexdigest(), **binding(), **options(records, now)))
    # Replace every extra row with an unrelated same-length suffix, or rewind
    # expiry by one second. Request the unchanged peer after the rewrite.
    suffix = [message(i, f"other-{i}") for i in range(len(base)+1, len(records["left"])+1)]
    changed = dict(records, left=localize("left", base + suffix))
    when = 449 if now == 450 else now
    require(len(independent(changed, when)["left"]["feedback"]) == 1, "weak rewrite control")
    denied(lambda: restart(final, changed, when, "right"))


def worker(smoke):
    scenarios = list(single.cases(smoke))
    times = {arm: [] for arm in ARMS}
    wrong = {arm: 0 for arm in ARMS}
    conflicts, retired = Counter(), Counter()
    traces, panel = [], []
    for base in scenarios:
        original = {n: localize(n, base) for n in NAMES}
        # Keep the requested peer independently alive when the other claim expires.
        original["right"][-1]["expires_utc"] = 475
        for reason, tail, now in [("live", [], 30), *single.controls(base)]:
            records = dict(original, left=localize("left", base + tail))
            turn = len(traces) % len(ARMS)
            packets = {}
            for arm in ARMS[turn:] + ARMS[:turn]:
                start, cpu = perf_counter_ns(), process_time_ns()
                packets[arm] = request(arm, records, now)
                times[arm].append((perf_counter_ns()-start, process_time_ns()-cpu))
            reference = independent(records, now)
            require(len(reference["right"]["feedback"]) == 1
                    and bool(reference["left"]["feedback"]) == (reason == "live")
                    and all(v == reference["right"] for v in packets.values()), "legal read changed")
            if reason != "live":
                recovery(base, original, records, now, reference)
                retired[reason] += 1
            row = {}
            for kind, altered in collisions(records, base):
                row[kind] = compare_conflict(altered, now)
                conflicts[kind] += 1
                for arm in ARMS:
                    wrong[arm] += row[kind][arm]
                panel.append((reason, now, kind, digest(altered)))
            traces.append((reason, reference, row))
    evidence = dict(cases=len(scenarios), clean=len(traces), clean_equal=len(traces),
                    restart_controls=sum(retired.values()), rejected_rewrites=sum(retired.values()),
                    controls=retired, conflicts=conflicts, wrong=wrong,
                    panel_sha256=digest(panel), trace_sha256=digest(traces))
    return dict(evidence=evidence, resources={k: distribution(v) for k, v in times.items()},
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs():
    names = ("scripts/replay_feedback_group.py", "scripts/test_replay_feedback_group.py",
             "scripts/feedback_group_cases.py", "s90_lanes/feedback_group.py",
             "s90_lanes/test_feedback_group.py", "s90_lanes/test_feedback_group_restore.py")
    return {**single.inputs(), **{n: sha256((ROOT / n).read_bytes()).hexdigest() for n in names}}


def head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def measure(smoke):
    files, revision = inputs(), head()
    runs = []
    for seed in single.SEEDS[:1] if smoke else single.SEEDS:
        args = [sys.executable, "-B", "-m", "scripts.replay_feedback_group", "--worker"]
        start = perf_counter_ns()
        data = subprocess.check_output(args, cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)),
                                       input=json.dumps(smoke).encode(), timeout=90)
        runs.append(dict(json.loads(data), seed=seed, cold_total_ms=(perf_counter_ns()-start)/1e6))
    require(files == inputs() and head() == revision, "changed inputs")
    return dict(SCOPE, source_commit=revision, inputs=files, runs=runs)


def verify(doc, smoke):
    require(all(digest(doc[k]) == digest(v) for k, v in SCOPE.items())
            and doc["inputs"] == inputs() and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]),
            "scope or inputs changed")
    require(tuple(r["seed"] for r in doc["runs"]) == (single.SEEDS[:1] if smoke else single.SEEDS),
            "missing or repeated process")
    expected = worker(smoke)["evidence"]
    fields = {"samples", *(f"{clock}_p{p}_ms" for clock in ("wall", "cpu") for p in (50, 95, 99))}
    for run in doc["runs"]:
        require(digest(run["evidence"]) == digest(expected), "changed evidence")
        require(set(run["resources"]) == set(ARMS), "missing comparison")
        for result in run["resources"].values():
            require(set(result) == fields and type(result["samples"]) is int
                    and result["samples"] == expected["clean"]
                    and all(type(n) in (int, float) and isfinite(n) and n > 0
                            for n in (*result.values(), run["cold_total_ms"], run["rss_kib"]))
                    and all(result[f"{k}_p50_ms"] <= result[f"{k}_p95_ms"] <= result[f"{k}_p99_ms"]
                            <= run["cold_total_ms"] for k in ("wall", "cpu")), "invalid measurements")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    for mode in ("smoke", "write", "check", "worker"):
        modes.add_argument("--"+mode, action="store_true")
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin))))
        return
    if args.write:
        require(not subprocess.check_output(["git", "status", "--short", "--", *inputs()], cwd=ROOT),
                "commit study inputs before writing")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    verify(doc, args.smoke)
    if args.write:
        with NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write((json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)+"\n").encode())
        try:
            require(json.loads(temp.read_bytes()) == doc and head() == doc["source_commit"]
                    and inputs() == doc["inputs"], "incomplete or stale result")
            temp.chmod(0o644)
            temp.replace(OUTPUT)
        finally:
            temp.unlink(missing_ok=True)
    print(doc["runs"][0]["evidence"])


if __name__ == "__main__":
    main()
