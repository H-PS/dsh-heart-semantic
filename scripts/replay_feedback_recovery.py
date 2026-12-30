"""Paired read-only feedback replay with separate host pins and synthetic receipts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from scripts.replay_feedback102 import (SESSION, claim, comment, dialogue, effect, event,
                                        message, record, withdrawal)
from s90_integrated.schema import ContractError
from s90_lanes.feedback import FeedbackSession


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/FEEDBACK102-r32.json"
SEEDS = (11, 23, 47)
ARMS = ("fresh", "restore", "single")
SCOPE = dict(schema="s90.feedback.restart.v1", host="NOT_RUN", external_calls=0,
             scope="synthetic ordered observations, single audience, no sending")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def denied(call):
    try:
        call()
    except ContractError:
        return
    raise ValueError("unsafe acceptance")


def cases(smoke):
    """Three independent gaps at submission, delivery and display. No extra generation."""
    for proof in (False, True):
        for mask in range(8):
            if smoke and mask not in ((4, 7) if proof else (0, 1)):
                continue
            base = dialogue(proof)
            target = base[-1]["target"]
            rows = base[:target+1]
            for bit, ack in enumerate(base[target+1:target+4]):
                n = len(rows)+1
                receipt = dict(ack, seq=n, at_utc=n, previous=n-1)
                if mask & (1 << bit):
                    rows.append(dict(receipt, action="unknown"))
                    receipt = dict(receipt, seq=n+1, at_utc=n+1, previous=n, action="reconcile",
                                   resolved=ack["action"], unknown_evidence=ack["evidence"],
                                   evidence="observed-"+str(n+1))
                rows.append(receipt)
            d = len(rows)
            yield rows + [comment(d+1, target), claim(d+2, target, display=d, about=base[-1]["about"])]


def controls(rows):
    """All tails suppress the original claim without changing its original position."""
    n = len(rows)+1
    target = rows[-1]["target"]
    about = rows[-1]["about"]
    yield "undo", [record(n, "undo", actor="owner", claim=n-1)], 30
    yield "source_withdrawn", [withdrawal(n, rows[-2])], 30
    yield "target_revised", [message(n, version=2)], 30
    yield "expired", [], 450
    yield "dispute", [comment(n, target), claim(n+1, target, display=n-3, about=about)], 30
    if about == "effect":
        yield "effect_withdrawn", [effect(n, event(6, "withdraw", source=5, at_utc=n))], 30
    for item in rows[target:-2]:
        yield item["action"], [record(n, "invalidate", receipt=item["seq"], evidence="invalid")], 30


def read(live, rows, now=30):
    return live.project(rows, through=len(rows), now_utc=now)


def resume(blob, pin, rows, now=30):
    return FeedbackSession.restore(blob, expected_sha256=pin, records=rows, through=len(rows),
                                   now_utc=now, **SESSION)


def reference(smoke):
    """The writer retains pins separately from the private checkpoint file."""
    checkpoints, pins, traces = [], [], []

    def collect(live, packet):
        blob = live.checkpoint()
        checkpoints.append(blob.decode())
        pins.append(sha256(blob).hexdigest())
        traces.append(packet)

    for rows in cases(smoke):
        live = FeedbackSession(**SESSION)
        for n in range(len(rows)+1):
            packet = read(live, rows[:n])
            require(len(packet["feedback"]) == int(n == len(rows)), "premature or absent claim")
            collect(live, packet)
        item, = packet["feedback"]
        require(item["claim"] == len(rows) and item["display"] == len(rows)-2
                and item["target"]["span_utf16"] == [12, 14]
                and ("effect" in item) == (rows[-1]["about"] == "effect"), "misbound claim")
        for name, tail, now in controls(rows):
            branch = FeedbackSession(**SESSION)
            read(branch, rows)
            packet = read(branch, rows+tail, now)
            require(not packet["feedback"] and packet["disputed"] ==
                    ([len(rows), len(rows)+2] if name == "dispute" else []), "wrong withdrawal")
            collect(branch, packet)
    return checkpoints, pins, digest(traces)


def challenge(rows, counts):
    """Reject lookalike evidence and a reply that predates reconciled display."""
    for index, item in enumerate(rows):
        if item["action"] != "reconcile":
            continue
        before = rows[:index]
        regular = dict(item, action=item["resolved"])
        del regular["unknown_evidence"], regular["resolved"]
        for reason, changed in (
            ("wrong_evidence", dict(item, unknown_evidence="unrelated")),
            ("direct_late", regular),
            ("reused_evidence", dict(item, evidence=item["unknown_evidence"])),
            ("wrong_stage", dict(item, resolved="generated")),
        ):
            denied(lambda: read(FeedbackSession(**SESSION), before+[changed]))
            counts[reason] += 1
        failed = read(FeedbackSession(**SESSION), before+[dict(item, resolved="failed")])
        require(failed["deliveries"][0]["status"] == "failed", "missing failure")
        if item["resolved"] == "displayed":
            n, target = item["seq"], item["target"]
            early = before+[comment(n, target), dict(item, seq=n+1, at_utc=n+1),
                            claim(n+2, target, display=n+1, source=n, about=rows[-1]["about"])]
            denied(lambda: read(FeedbackSession(**SESSION), early))
            counts["early_reply"] += 1


def distribution(pairs):
    result = {"samples": len(pairs)}
    for label, values in zip(("wall", "cpu"), zip(*pairs)):
        ordered = sorted(values)
        for pct in (50, 95, 99):
            result[f"{label}_p{pct}_ms"] = ordered[ceil(pct*len(values)/100)-1]/1e6
    return result


def worker(smoke, checkpoints, pins):
    stamps = iter(zip((b.encode() for b in checkpoints), pins, strict=True))
    traces, timings = [], {arm: [] for arm in ARMS}
    groups, gaps, suppressed, invalid = Counter(), Counter(), Counter(), Counter()
    scenarios = list(cases(smoke))
    for rows in scenarios:
        previous = None
        for n in range(len(rows)+1):
            prefix = rows[:n]
            blob, pin = next(stamps)
            packets = {}
            offset = len(traces) % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                wall, cpu = perf_counter_ns(), process_time_ns()
                if arm == "single":
                    live, packets[arm] = FeedbackSession.restore_and_project(
                        blob, expected_sha256=pin, records=prefix, through=n, now_utc=30, **SESSION)
                else:
                    live = FeedbackSession(**SESSION) if arm == "fresh" else resume(blob, pin, prefix)
                    packets[arm] = read(live, prefix)
                timings[arm].append((perf_counter_ns()-wall, process_time_ns()-cpu))
                require(live.checkpoint() == blob, "checkpoint drift")
            require(packets["single"] == packets["restore"] == packets["fresh"], "restart diverged")
            if previous:
                old, prior_pin = previous
                denied(lambda: resume(old, pin, prefix[:-1]))
                groups["stale_pin_denied"] += 1
                following = resume(old, prior_pin, prefix)
                require(read(following, prefix) == packets["restore"], "continuation diverged")
                groups["continuations"] += 1
            previous = blob, pin
            traces.append(packets["restore"])
            groups["prefixes"] += 1
        resolved = [item["resolved"] for item in rows if item["action"] == "reconcile"]
        gaps.update(resolved)
        groups["late_claims" if resolved else "ordinary_claims"] += 1
        challenge(rows, invalid)
        for name, tail, now in controls(rows):
            blob, pin = next(stamps)
            current = rows + tail
            live = resume(*previous, current, now)
            view = read(live, current, now)
            require(live.checkpoint() == blob and not view["feedback"], "missed restriction on resume")
            require(read(resume(blob, pin, current, now), current, now) == view, "control drift")
            traces.append(view)
            suppressed[name] += 1
            # Same-length substitution (or the same log one second before expiry).
            changed = rows + [message(i, f"other-{i}") for i in range(len(rows)+1, len(current)+1)]
            when = 449 if name == "expired" else now
            require(len(read(FeedbackSession(**SESSION), changed, when)["feedback"]) == 1,
                    "unprotected counterfactual lost the original claim")
            groups["fresh_rebound"] += 1
            denied(lambda: resume(blob, pin, changed, when))
            groups["pinned_denied"] += 1
    require(next(stamps, None) is None, "unused checkpoint")
    evidence = dict(groups, cases=len(scenarios), input_sha256=digest(scenarios),
                    trace_sha256=digest(traces), gaps=gaps, controls=suppressed, denied=invalid)
    return dict(evidence=evidence, resources={arm: distribution(timings[arm]) for arm in ARMS},
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs():
    names = ("scripts/replay_feedback_recovery.py", "scripts/test_replay_feedback_recovery.py",
             "scripts/replay_self96.py", "scripts/replay_feedback102.py", "s90_lanes/feedback.py",
             "s90_lanes/attested_prefix.py", "s90_lanes/self_model.py", "s90_lanes/affect/api.py",
             "s90_lanes/integration/focus.py", "s90_lanes/integration/shadow.py",
             "s90_lanes/integration/views.py", "s90_integrated/schema.py",
             "s90_lanes/test_feedback.py", "s90_lanes/test_feedback_receipts.py",
             "s90_lanes/test_feedback_recovery.py")
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def measure(smoke=False):
    sources = inputs()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    checkpoints, pins, control = reference(smoke)
    runs = []
    with TemporaryDirectory() as root:
        path = Path(root) / "checkpoints"
        path.write_text(json.dumps(checkpoints))
        for seed in SEEDS[:1] if smoke else SEEDS:
            cmd = [sys.executable, "-B", "-m", "scripts.replay_feedback_recovery", "--worker", str(path)]
            start = perf_counter_ns()
            result = subprocess.check_output(cmd, cwd=ROOT, timeout=60,
                env=dict(os.environ, PYTHONHASHSEED=str(seed)),
                input=json.dumps(dict(pins=pins, smoke=smoke)).encode())
            run = dict(json.loads(result), seed=seed, cold_total_ms=(perf_counter_ns()-start)/1e6)
            require(run["evidence"]["trace_sha256"] == control, "different continuous trace")
            runs.append(run)
    require(sources == inputs(), "changed inputs during measurement")
    return dict(SCOPE, runs=runs, source_sha256=sources, source_commit=head)


def verify(doc, smoke=False):
    require(all(digest(doc[k]) == digest(v) for k, v in SCOPE.items())
            and doc["source_sha256"] == inputs() and re.fullmatch("[a-f0-9]{40}", doc["source_commit"]),
            "scope or inputs changed")
    require(tuple(run["seed"] for run in doc["runs"]) == (SEEDS[:1] if smoke else SEEDS),
            "missing or repeated process")
    checkpoints, pins, control = reference(smoke)
    expected = worker(smoke, checkpoints, pins)["evidence"]
    require(control == expected["trace_sha256"], "new replay disagrees with continuous trace")
    for run in doc["runs"]:
        require(digest(run["evidence"]) == digest(expected), "changed evidence")
        for arm in ARMS:
            metrics = run["resources"][arm]
            require(all(type(v) in (int, float) and isfinite(v) and v > 0
                        for v in (*metrics.values(), run["cold_total_ms"], run["rss_kib"]))
                    and metrics["samples"] == expected["prefixes"]
                    and all(metrics[f"{k}_p50_ms"] <= metrics[f"{k}_p95_ms"] <= metrics[f"{k}_p99_ms"]
                            <= run["cold_total_ms"] for k in ("wall", "cpu")), "invalid timings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    for option in ("smoke", "check", "write"):
        mode.add_argument("--"+option, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(checkpoints=json.loads(args.worker.read_bytes()), **json.load(sys.stdin))))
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
            require(json.loads(temp.read_bytes()) == doc, "incomplete result")
            temp.chmod(0o644)
            temp.replace(OUTPUT)
        finally:
            temp.unlink(missing_ok=True)
    print(doc["runs"][0]["evidence"])


if __name__ == "__main__":
    main()
