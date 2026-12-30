"""Run offline case 24 controls. No model, external delivery or host storage."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.personality_evolution import PersonalityEvolution, _stable
from scripts.export_s90_matrix import publish_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/EVOLUTION27-r35.json"
BOUND = dict(scope="private", actor="owner", audience="voice", reviewer="host")
DAY = 86400
NOW = DAY + 20
SAMPLES = 120
SEEDS = (11, 23, 47)


def ledger():
    return PersonalityEvolution(**BOUND, initial_traits=dict(tone="plain", length="normal"))


def pair(trait="tone"):
    value = "warm" if trait == "tone" else "brief"
    start = 1 if trait == "tone" else 3
    return [dict(id=f"row{start+i}", scope="private", actor="owner", audience="voice",
                 trait=trait, value=value, context=context, source_id=f"r{start+i}",
                 source_kind="feedback", status="confirmed", expires_utc=10*DAY, at_utc=10+i*DAY)
            for i, context in enumerate(("home", "work"))]


def cycle(session, rows, *, at=NOW, reviewer="host"):
    pending = session.propose(rows, audience="voice", now_utc=at)["candidates"]
    denied = False
    if pending:
        key = pending[0]["id"]
        try:
            session.review(key, reviewer=reviewer, decision="approve", at_utc=at+1)
        except ContractError:
            denied = True
        else:
            session.publish(key, at_utc=at+2)
    return pending, denied


def controls(reverse=False):
    result = []
    for name in ("single", "simultaneous", "independent", "unbound_reviewer"):
        rows = pair()
        if name == "single":
            rows.pop()
        if name == "simultaneous":
            rows[1]["at_utc"] = rows[0]["at_utc"]
        session = ledger()
        pending, denied = cycle(session, rows[::-1] if reverse else rows,
                                reviewer="peer" if name == "unbound_reviewer" else "host")
        result.append(dict(case=name, revision=session.snapshot()["current"]["revision"],
                           candidates=len(pending), denied=denied,
                           candidate=pending[0]["id"] if pending else None))
    return result


def restore(session, at):
    raw = session.checkpoint()
    return PersonalityEvolution.restore(raw, **BOUND, now_utc=at, expected_sha256=sha256(raw).hexdigest())


def reconsiderations(reverse=False):
    cases = list(product(("tone", "length"), ("pending", "approve", "reject"), ("agree", "conflict"),
                         ("withdraw", "expiry", "live", "missing"), ("host", "peer")))
    counts = Counter(cases=len(cases), old_reoffered=0)
    traces = []
    for case in cases[::-1] if reverse else cases:
        trait, decision, relation, outcome, reviewer = case
        session, rows = ledger(), pair(trait)
        key = session.propose(rows, audience="voice", now_utc=NOW)["candidates"][0]["id"]
        if decision != "pending":
            session.review(key, reviewer="host", decision=decision, at_utc=NOW)
        extra = dict(rows[0], source_id="extra", id="row5", context="away", expires_utc=NOW+3)
        if relation == "conflict":
            extra["value"] = "direct" if trait == "tone" else "detailed"
        session.propose([extra], audience="voice", now_utc=NOW+1)
        at = NOW+3 if outcome in ("expiry", "missing") else NOW+2
        if outcome == "withdraw":
            session.withdraw("extra", reviewer="host", at_utc=at)
        if outcome == "missing":
            session.withdraw(rows[0]["source_id"], reviewer="host", at_utc=at)
        # Ordinary resubmission may return a larger, still-live support set.
        # It must never bring the old pair back to review by itself.
        offered = session.propose(rows[1:], audience="voice", now_utc=at)["candidates"]
        counts["old_reoffered"] += sum(item["id"] == key for item in offered)
        allowed = reviewer == "host" and decision != "reject" and outcome in ("withdraw", "expiry")
        try:
            fresh = session.reconsider(key, reviewer=reviewer, at_utc=at)
        except ContractError:
            if allowed:
                raise ValueError("required new review was blocked")
            counts["blocked"] += 1
            fresh = None
        else:
            if not allowed or fresh["id"] == key or fresh["status"] != "pending_review" or (
                    fresh["reconsidered_from"] != key or fresh["sources"] != [r["source_id"] for r in rows]):
                raise ValueError("wrong successor or invalid reopening")
            counts["new_reviews"] += 1
        rebuilt = restore(session, at)
        if (rebuilt.checkpoint() != session.checkpoint() or session.snapshot() != rebuilt.snapshot()
                or session.timeline(now_utc=at) != rebuilt.timeline(now_utc=at)):
            raise ValueError("fresh review restore mismatch")
        counts["verified_restore"] += 1
        for candidate in [key] + ([fresh["id"]] if fresh else []):
            try:
                rebuilt.publish(candidate, at_utc=at)
            except ContractError:
                counts["blocked_publications"] += 1
            else:
                raise ValueError("approval survived a support change")
        if fresh:
            rebuilt.review(fresh["id"], reviewer="host", decision="approve", at_utc=at)
            edition = rebuilt.publish(fresh["id"], at_utc=at)
            if edition["traits"][trait] != rows[0]["value"] or edition["revision"] != 2:
                raise ValueError("unexpected personality edition")
            counts["fresh_publications"] += 1
        traces.append((case, sha256(rebuilt.checkpoint()).hexdigest()))
    return dict(counts, trace_sha256=digest(sorted(traces)))


def lineage():
    prefixes = restored = matches = attempts = accepted = 0
    final = Counter()
    for manual, expiry, order in product((False, True), (False, True), permutations(("r1","r2","r3","r4"))):
        session = ledger()
        cycle(session, pair())
        cycle(session, pair("length"), at=NOW+3)
        if manual:
            session.rollback("edition-2", reviewer="host", at_utc=NOW+6)
        for i, root in enumerate(order):
            now = (10*DAY if expiry else NOW) + 7 + i
            session.withdraw(root, reviewer="host", at_utc=now)
            snap = session.snapshot()
            rebuilt = restore(session, now)
            prefixes += 1
            restored += int(rebuilt.checkpoint() == session.checkpoint()
                            and rebuilt.snapshot() == snap
                            and rebuilt.timeline(now_utc=now) == session.timeline(now_utc=now))
            # The first two roots back tone. Length also depends on its parent.
            live_tone = not expiry and not {"r1", "r2"}.intersection(order[:i+1])
            live_length = live_tone and not manual and not {"r3", "r4"}.intersection(order[:i+1])
            expected = dict(tone="warm" if live_tone else "plain", length="brief" if live_length else "normal")
            traits = snap["current"]["traits"]
            matches += int(traits == expected)
            for target in snap["retired_editions"]:
                attempts += 1
                try:
                    rebuilt.rollback(target, reviewer="host", at_utc=now)
                except ContractError:
                    continue
                accepted += 1
        final[traits["tone"] + "/" + traits["length"]] += 1
    return dict(prefixes=prefixes, verified_restore=restored, expected_traits=matches,
                invalid_targets_attempted=attempts, invalid_targets_accepted=accepted,
                last_states=dict(final))


def stability_oracle():
    count = failures = 0
    for size in range(1, 5):
        for rows in product(tuple(product((10, 20, 86410, 172809), ("a","b","c"))), repeat=size):
            wanted = any(c != d and abs(t-u) >= DAY for (t,c), (u,d) in combinations(rows, 2))
            observed = _stable([dict(context=c, at_utc=t) for t,c in rows])
            count += 1
            failures += int(wanted != observed)
    return dict(combinations=count, mismatches=failures)


def example():
    session = ledger()
    cycle(session, pair())
    session.withdraw("r1", reviewer="host", at_utc=NOW+3)
    return session


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint(session):
    return digest([session.snapshot(), session.timeline(now_utc=NOW+3)])


def worker(pinned):
    raw = sys.stdin.buffer.read()
    restored = PersonalityEvolution.restore(raw, **BOUND, now_utc=NOW+3, expected_sha256=pinned)
    replay_sha = fingerprint(restored)
    samples, cpu = [], []
    before = perf_counter_ns()
    for _ in range(SAMPLES):
        start = perf_counter_ns()
        tick = process_time_ns()
        session = example()
        recovered = restore(session, NOW+3)
        cpu.append((process_time_ns()-tick)/1e6)
        samples.append((perf_counter_ns()-start)/1e6)
        if fingerprint(recovered) != replay_sha:
            raise ValueError("unexpected reconstructed state")
    elapsed = (perf_counter_ns()-before)/1e9
    start, tick = perf_counter_ns(), process_time_ns()
    decisions = reconsiderations()
    decision_cpu = (process_time_ns()-tick)/1e6
    decision_wall = (perf_counter_ns()-start)/1e6
    def percentile(values, q):
        return sorted(values)[ceil(len(values)*q)-1]
    return dict(samples=SAMPLES, p95_ms=percentile(samples,.95), p99_ms=percentile(samples,.99),
                seed=int(os.environ["PYTHONHASHSEED"]), reconsiderations=decisions,
                review_cpu_ms=decision_cpu, review_wall_ms=decision_wall,
                cpu_p95_ms=percentile(cpu,.95), cpu_p99_ms=percentile(cpu,.99),
                verified_per_s=round(SAMPLES/elapsed, 2), replay_sha256=replay_sha,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs():
    files = ("s90_lanes/personality_evolution.py", "s90_lanes/test_personality_evolution.py",
             "s90_lanes/test_evolution_reconsider.py", "s90_lanes/integration/views.py",
             "s90_lanes/affect/api.py", "s90_integrated/schema.py", "scripts/export_s90_matrix.py",
             "scripts/replay_evolution27.py", "scripts/test_replay_evolution27.py")
    return {path: sha256((ROOT/path).read_bytes()).hexdigest() for path in files}


def head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def measure():
    commit, files = head(), inputs()
    raw = example().checkpoint()
    runs = []
    for seed in SEEDS:
        start = perf_counter_ns()
        out = subprocess.check_output(
            [sys.executable, "-B", "-m", "scripts.replay_evolution27", "--worker", sha256(raw).hexdigest()],
            input=raw, env=dict(os.environ, PYTHONHASHSEED=str(seed)), cwd=ROOT, timeout=30)
        runs.append(dict(json.loads(out), cold_total_ms=(perf_counter_ns()-start)/1e6))
    return dict(schema="s90.evolution27.v2", source_commit=commit, source_sha256=files,
                host="NOT_RUN", scope="offline synthetic contract", controls=controls(),
                lineage=lineage(), stability=stability_oracle(), resources=runs)


def verify(doc):
    if not (doc["schema"] == "s90.evolution27.v2" and doc["host"] == "NOT_RUN"
            and doc["scope"] == "offline synthetic contract" and doc["source_sha256"] == inputs()
            and re.fullmatch("[0-9a-f]{40}", doc["source_commit"])):
        raise ValueError("scope or source mismatch")
    observations = doc["controls"]
    if not (digest(observations) == digest(controls()) == digest(controls(reverse=True))
            and [(c["revision"],c["candidates"],c["denied"]) for c in observations]
            == [(1,0,False),(1,0,False),(2,1,False),(1,1,True)]):
        raise ValueError("unexpected control")
    if not (digest(doc["stability"]) == digest(stability_oracle()) and digest(doc["lineage"]) == digest(lineage())
            and doc["stability"] == dict(combinations=22620, mismatches=0)
            and doc["lineage"] == dict(prefixes=384, verified_restore=384, expected_traits=384,
                  invalid_targets_attempted=944, invalid_targets_accepted=0, last_states={"plain/normal":96})):
        raise ValueError("unexpected lineage or independence result")
    runs = doc["resources"]
    if tuple(r["seed"] for r in runs) != SEEDS or any(type(r["seed"]) is not int for r in runs):
        raise ValueError("missing process")
    panel = reconsiderations(reverse=True)
    if panel != dict(cases=96, old_reoffered=0, new_reviews=16, blocked=80, verified_restore=96,
                     blocked_publications=112, fresh_publications=16, trace_sha256=panel["trace_sha256"]):
        raise ValueError("unexpected review counts")
    for r in runs:
        keys = ("p95_ms", "p99_ms", "cpu_p95_ms", "cpu_p99_ms", "rss_kib", "cold_total_ms", "verified_per_s",
                "review_cpu_ms", "review_wall_ms")
        if not (all(type(r[k]) in (float,int) and isfinite(r[k]) and r[k]>0 for k in keys)
                and type(r["rss_kib"]) is int and type(r["samples"]) is int
                and digest(r["reconsiderations"]) == digest(panel) and r["review_wall_ms"] < r["cold_total_ms"]
                and r["p95_ms"] <= r["p99_ms"] <= r["cold_total_ms"]
                and r["cpu_p95_ms"] <= r["cpu_p99_ms"] and r["samples"] == SAMPLES
                and r["replay_sha256"] == fingerprint(example())):
            raise ValueError("inconsistent worker measurement")


def record(doc):
    if doc["source_sha256"] != inputs() or doc["source_commit"] != head():
        raise ValueError("inputs changed during replay")
    data = (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
    publish_json(OUTPUT, data, create_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker)))
        return
    if args.write and subprocess.check_output(["git","status","--short","--",*inputs()], cwd=ROOT):
        raise ValueError("commit implementation and controls first")
    doc = measure() if args.write else json.loads(OUTPUT.read_bytes())
    verify(doc)
    if args.write:
        record(doc)
    print(doc["resources"][0]["reconsiderations"])
    print(doc["lineage"], doc["stability"])
    print({k:max(r[k] for r in doc["resources"]) for k in ("p95_ms","p99_ms","cpu_p95_ms","cpu_p99_ms","rss_kib")})


if __name__ == "__main__":
    main()
