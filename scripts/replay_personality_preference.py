"""Paired synthetic measurements of preference evidence at the actual PAS boundary."""
import argparse
from collections import Counter
from hashlib import sha256
from math import isfinite
import json
import os
import random
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.personality_preference import PreferenceSession
from s90_lanes.test_personality_preference import approved, guarded, message, prime, project
from scripts import replay_personality_delivery as delivery
from scripts.export_s90_matrix import publish_json
from scripts.replay_personality98 import decision, session
from scripts.replay_personality_epoch import SEEDS, distribution, encoded, git
from scripts.replay_personality_recovery import ROOT, digest, require

OUT = delivery.OUT.with_name("PERSON-PREFERENCE-r67.json")
ARMS = ("parent", "entry", "full")
VALID = ("valid", "override", "expired", "revoked", "other", "replace")
AXES = (("daily", "length"), ("daily", "tone"), ("work", "length"))
SOURCE = "expected current explicit long-term preference"
MISSING = "missing or invalid preference approval"
NEGATIVE = dict(temporary=SOURCE, withdrawal=SOURCE, revision=SOURCE,
                changed_source="wrong preference binding", changed_review="wrong preference binding",
                missing=MISSING, late_denial=MISSING, late_change="preference approval changed",
                rollback="stale preference approval", elapsed="expired preference source")


def trial(arm, case, occasion, axis):
    style = {axis: "plain" if axis == "tone" else "brief"}
    other = "daily" if occasion == "work" else "work"
    source = message(1, text="以后按这个方式说。", long_term_intent=case != "temporary")
    if case == "elapsed":
        source["expires_at"] = 0
    review = decision(2, "review", occasion=occasion, **style)
    turn = decision(3, occasion=other if case == "other" else occasion)
    if case == "override":
        turn[axis] = "warm" if axis == "tone" else "normal"
    if case == "expired":
        review["expires_utc"] = 3
    before = approved(source, review)
    if case == "changed_source":
        source["text"] = "这句改过了。"
    if case == "changed_review":
        review["expires_utc"] -= 1
    if case == "missing":
        before = None
    after = (None if case == "late_denial" else
             before._replace(revision=2) if case == "late_change" else before)
    reads = []

    def latest(seq):
        reads.append(seq)
        return before if arm == "entry" or len(reads) == 1 else after

    live = session(tokenizer="chars") if arm == "parent" else guarded(latest)
    messages, rows = prime(live, source, review, turn)
    if case in ("revision", "withdrawal"):
        update = (dict(source, version=2) if case == "revision" else
                  dict(scope=source["scope"], speaker=source["speaker"], id="1", version=2, withdrawn=True))
        messages.insert(1, update)
        require(project(live, messages[:-1], rows[:2]) is None, "edit produced a packet")
    if case in ("revoked", "replace"):
        control = (decision(3, "revoke", review=2) if case == "revoked" else
                   decision(3, "review", occasion=occasion, **style))
        rows.insert(2, control)
        rows[-1] = dict(turn, seq=4, at_utc=4)
        require(project(live, messages[:1], rows[:-1]) is None, "control produced a packet")
        if case == "replace":
            before = after = approved(source, control)
    if case == "rollback":
        old = before
        before = after = old._replace(revision=2)
        require(project(live, messages, rows)["selected"]["sources"][axis] == 2, "missing first approval")
        reads.clear()
        before = after = old
        messages.append(message(4))
        rows.append(decision(4, occasion=occasion))

    wall, cpu = perf_counter_ns(), process_time_ns()
    try:
        packet = project(live, messages, rows)
    except ContractError as exc:
        if arm == "parent" or case not in NEGATIVE or str(exc) != NEGATIVE[case]:
            raise
        return None, None
    timing = perf_counter_ns() - wall, process_time_ns() - cpu
    expected = {"override": "turn", "revoked": "edition", "expired": "edition",
                "other": "edition", "replace": 3}.get(case, 2)
    require(packet is not None and packet["selected"]["sources"][axis] == expected,
            f"unexpected profile {arm}/{case}/{occasion}/{axis}")
    if arm != "parent":
        require(reads == ([expected, expected] if type(expected) is int else []), "wrong approval reads")
    return digest(packet), timing


def compare(case, occasion, axis, results):
    require(set(results) == set(ARMS), "incomplete arms")
    if case in VALID:
        require(results["parent"] and len(set(results.values())) == 1,
                f"control drift {case}/{occasion}/{axis}")
    else:
        require(results["parent"] and results["full"] is None, "negative drift")
        cached = case in ("late_denial", "late_change")
        require(results["entry"] == (results["parent"] if cached else None), "entry drift")


def worker(seed, small=False, repeats=1):
    rng = random.Random(seed)
    controls, errors = {}, {arm: Counter() for arm in ARMS}
    cost = {arm: [] for arm in ARMS}
    for occasion, axis in AXES[:1] if small else AXES:
        for case in VALID * repeats + tuple(NEGATIVE):
            results = {}
            for arm in rng.sample(ARMS, len(ARMS)):
                fingerprint, timing = trial(arm, case, occasion, axis)
                results[arm] = fingerprint
                if case in VALID:
                    cost[arm].append(timing)
                elif fingerprint:
                    errors[arm][case] += 1
            compare(case, occasion, axis, results)
            if case in VALID:
                key = f"{case}/{occasion}/{axis}"
                require(controls.setdefault(key, results["parent"]) == results["parent"], "repeat drift")
    scores = dict(controls=controls, control_count=len(controls), errors=errors,
                  false_releases={a: sum(e.values()) for a, e in errors.items()})
    return dict(seed=seed, scores=scores, timings=cost, cost={k: distribution(v) for k, v in cost.items()},
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


REPEATS = 6
SCOPE = dict(schema="s90.preference.v1", host="NOT_RUN", generation_calls=0, external_effects=0,
             parent="4c9e0e5 PersonalitySession (also default)", candidate="eb476cf PreferenceSession",
             entry="same candidate with the first approval cached during the read",
             groups=AXES, synthetic=True, repeats=REPEATS,
             timings="final control turn only, in ns (wall, cpu), excluding setup",
             order="occasion/axis in groups, then repeats of VALID, randomized arms per case",
             valid=VALID, negative=NEGATIVE)


def validate(run, scores, seed, *, repeats):
    require(type(run["seed"]) is int and run["seed"] == seed and encoded(run["scores"]) == encoded(scores),
            "changed seed, packets or verdicts")
    require(type(run["rss_kib"]) is int and run["rss_kib"] > 0, "invalid memory record")
    require(set(run["timings"]) == set(run["cost"]) == set(ARMS), "missing arm")
    for arm, times in run["timings"].items():
        require(len(times) == scores["control_count"] * repeats and all(
            len(t) == 2 and all(type(v) is int and v > 0 for v in t) for t in times), "incomplete samples")
        require(encoded(distribution(times)) == encoded(run["cost"][arm]), "bad timing summary")


def sources():
    files = delivery.sources()
    for name in ("s90_lanes/personality_preference.py", "s90_lanes/test_personality_preference.py",
                 "scripts/replay_personality_preference.py", "scripts/test_replay_personality_preference.py",
                 "scripts/replay_personality98.py"):
        files[name] = sha256((ROOT/name).read_bytes()).hexdigest()
    return files


def process(seed):
    wall = perf_counter_ns()
    raw = subprocess.check_output(
        [sys.executable, "-B", "-m", "scripts.replay_personality_preference", "--worker"],
        cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=150)
    return dict(json.loads(raw), elapsed_ms=(perf_counter_ns()-wall)/1e6)


def verify(raw, files, reference):
    doc = json.loads(raw)
    revision = doc["source_commit"]
    require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision), "invalid revision")
    runs = doc["runs"]
    require(raw == encoded(dict(SCOPE, source_commit=revision, sources=files, runs=runs)),
            "archive or source drift")
    for run, seed in zip(runs, SEEDS, strict=True):
        validate(run, reference, seed, repeats=REPEATS)
        elapsed = run["elapsed_ms"]
        require(type(elapsed) is float and isfinite(elapsed) and
                elapsed * 1e6 > sum(t[0] for times in run["timings"].values() for t in times),
                "invalid overall time")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("worker", "write", "check"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.worker:
        result = worker(int(os.environ["PYTHONHASHSEED"]), repeats=REPEATS)
        print(encoded(result).decode(), end="")
        return
    head, files = git("rev-parse", "HEAD"), sources()
    require(not git("status", "--short", "--", *files), "commit replay inputs first")
    if args.write:
        require(not OUT.exists(), "immutable evidence already exists")
        raw = encoded(dict(SCOPE, source_commit=head, sources=files, runs=[process(s) for s in SEEDS]))
    else:
        raw = OUT.read_bytes()
    reference = worker(0)["scores"]
    doc = verify(raw, files, reference)
    require(not git("diff", "--name-only", doc["source_commit"], "--", *files), "changed inputs")
    require(head == git("rev-parse", "HEAD") and files == sources(), "late source drift")
    if args.write:
        publish_json(OUT, raw, create_only=True)
    require(OUT.read_bytes() == raw, "output drift")
    for run in doc["runs"]:
        cost = run["cost"]
        ratios = [round(cost["full"][key]/cost["parent"][key], 4) for key in ("cpu_p95_ms", "cpu_p99_ms")]
        print(run["seed"], run["scores"]["control_count"], run["scores"]["false_releases"],
              cost["full"]["samples"], ratios, run["rss_kib"], round(run["elapsed_ms"], 3))


if __name__ == "__main__":
    main()
