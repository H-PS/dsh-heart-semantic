"""Recount offline personality projections against separately pinned evolution logs."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import isfinite
import os
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.reviewed_voice import ReviewedVoice
from s90_lanes.test_reviewed_voice import IDENTITY, NOW, config, current, release, turn
from scripts import replay_evolution27 as evo
from scripts import replay_personality98 as voice
from scripts.export_s90_matrix import publish_json
from scripts.replay_agenda_runner import ROOT, SEEDS, encode, git, quantiles, require


OUTPUT = ROOT / "reports/s90-final/v3/EVOLUTION27-r42.json"
ARMS = ("catalog", "revision", "joint")
CASES = ("valid", "withdraw", "rollback", "default", "source", "basis", "alternate",
         "missing", "expiry", "inflight", "pending")
MODES = ("daily", "brief", "preference", "work")
SCOPE = dict(schema="s90.reviewed.voice.v1", scope="synthetic local PAS", generation_calls=0,
             host="NOT_RUN", live_approval="NOT_RUN", independent_history="NOT_RUN")


def trial(case, mode, arm):
    require(case in CASES and mode in MODES and arm in ARMS, "unregistered scenario")
    book = evo.ledger()
    rows = evo.pair()
    if case == "pending":
        book.propose(rows, audience="voice", now_utc=evo.NOW)
    else:
        evo.cycle(book, rows)
    pub = release()
    approved = current(book.checkpoint(), pub)[1]
    if case == "withdraw":
        book.withdraw("r1", reviewer="host", at_utc=NOW)
    elif case == "rollback":
        book.rollback("edition-1", reviewer="host", at_utc=NOW)
    elif case == "default":
        for row in pub["styles"]:
            row["default"] = (row["tone"], row["length"]) == ("plain", "normal")
    elif case == "source":
        book = evo.ledger()
        evo.cycle(book, [dict(row, source_id="other"+row["source_id"]) for row in rows])
    elif case == "basis":
        pub["basis"] = "Different basis"
    elif case == "alternate":
        pub["styles"][-1]["expression"] = "Different expression"
    elif case == "missing":
        approved = None
    elif case == "expiry":
        pub["expires_utc"] = 10*evo.DAY+1
    raw = book.checkpoint()
    if case in ("withdraw", "rollback", "default", "basis", "expiry"):
        approved = current(raw, pub)[1]  # isolate business checks from digest equality
    pins = (sha256(raw).hexdigest(), approved)

    def count(text):
        nonlocal pins
        if case == "inflight":
            pins = (pins[0], None)
        return len(text)

    messages, decisions = [], []
    start, cpu = perf_counter_ns(), process_time_ns()
    try:
        if arm == "joint":
            live = ReviewedVoice(**(config(raw, pub, lambda: pins) | dict(count_tokens=count)))
        else:
            if arm == "revision":
                active = book.snapshot(now_utc=NOW)["current"]
                if any(active[k] != pub[k] for k in ("edition", "revision")):
                    raise ContractError("different edition")
            live = voice.session(scope="private", agent="owner", audience="voice", publication=pub,
                                 count_tokens=count)
        if mode == "preference":
            review = voice.decision(1, "review", **IDENTITY, tone="plain", at_utc=NOW, expires_utc=NOW+20)
            require(voice.step(live, messages, decisions, review) is None, "control produced a reply")
        request = turn(1 + len(decisions), length="brief" if mode == "brief" else None,
                       occasion="work" if mode == "work" else "daily")
        packet = voice.step(live, messages, decisions, request)
    except ContractError as error:
        require((arm == "revision" and str(error) == "different edition") or
                (arm == "joint" and str(error) in {"stale voice", "wrong personality edition or basis",
                 "unmatched personality default", "support expires before voice"}), "unexpected refusal")
        packet = None
    cost = ((perf_counter_ns()-start)/1e6, (process_time_ns()-cpu)/1e6)
    if packet is not None:
        pas = packet["shadow"]["pas"]["packet"]
        require(not pas["generation_calls"] and json.loads(pas["request_json"])["messages"] ==
                [dict(role="user", content=messages[-1]["text"])], "changed message or generation")
        if case == "inflight":
            require(pins[1] is None, "did not reach the counting interleave")
    return packet, cost


def panel(smoke=False, reverse=False):
    cases = product(CASES[:4], MODES[:1]) if smoke else product(CASES, MODES)
    wrong = dict.fromkeys(ARMS, 0)
    costs = {arm: [] for arm in ARMS}
    rejected = {}
    valid = 0
    trace = []
    start = perf_counter_ns()
    for i, (case, mode) in enumerate(cases):
        result = {}
        for arm in (reversed(ARMS) if reverse != bool(i % 2) else ARMS):
            result[arm], timing = trial(case, mode, arm)
            costs[arm].append(timing)
        if case == "valid":
            require(result["catalog"] is not None and result["joint"] == result["catalog"] == result["revision"],
                    "valid voice drift")
            valid += 1
        else:
            rejected.setdefault(case, dict.fromkeys(ARMS, 0))
            for arm, packet in result.items():
                wrong[arm] += int(packet is not None)
                rejected[case][arm] += int(packet is None)
        trace.append([case, mode, {arm: r["selected"] if r else None for arm, r in result.items()}])
    wall = (perf_counter_ns()-start)/1e9
    require(wrong["joint"] == 0, "unapproved packet")
    return dict(evidence=dict(scenes=len(trace), wrong=wrong, valid=valid, rejected=rejected,
                              trace_sha256=sha256(encode(trace)).hexdigest()),
                scenes_per_second=len(trace)/wall,
                costs={a: dict(zip(("wall","cpu"), map(quantiles, zip(*v)))) for a, v in costs.items()})


def files():
    names = ("s90_lanes/reviewed_voice.py", "s90_lanes/test_reviewed_voice.py",
             "s90_lanes/personality_evolution.py", "s90_lanes/personality.py",
             "s90_lanes/affect/api.py", "s90_lanes/integration/views.py",
             "s90_lanes/integration/focus.py", "s90_lanes/attested_prefix.py",
             "scripts/replay_reviewed_voice.py", "scripts/test_replay_reviewed_voice.py",
             "scripts/replay_evolution27.py", "scripts/replay_personality98.py",
             "scripts/replay_agenda_runner.py", "scripts/export_s90_matrix.py")
    return {k: sha256((ROOT / k).read_bytes()).hexdigest() for k in names}


def verify(doc, expected):
    require(all(encode(doc[k]) == encode(v) for k, v in SCOPE.items()) and doc["inputs"] == files()
            and re.fullmatch("[a-f0-9]{40}", doc["source_commit"])
            and len(doc["runs"]) == len(SEEDS), "invalid provenance")
    for seed, run in zip(SEEDS, doc["runs"], strict=True):
        require(type(run["seed"]) is int and run["seed"] == seed
                and encode(run["evidence"]) == encode(expected)
                and type(run["rss_kib"]) is int and run["rss_kib"] > 0
                and run["costs"].keys() == set(ARMS), "wrong replay")
        for group in run["costs"].values():
            require(group.keys() == {"cpu", "wall"}, "missing costs")
            for seq in group.values():
                values = (*seq, run["cold_ms"], run["scenes_per_second"])
                require(all(type(v) in (int, float) and isfinite(v) and v > 0 for v in values)
                        and len(seq) == 3 and sorted(seq) == seq and seq[-1] < run["cold_ms"], "bad time")


def measure():
    inputs, head = files(), git("rev-parse", "HEAD")
    require(not git("status", "--short", "--", *inputs), "commit inputs first")
    runs = []
    for seed in SEEDS:
        start = perf_counter_ns()
        raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_reviewed_voice", "--worker"],
                                      cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=90)
        runs.append(dict(json.loads(raw), cold_ms=(perf_counter_ns()-start)/1e6))
    return dict(SCOPE, source_commit=head, inputs=inputs, runs=runs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    for option in ("smoke", "write", "check", "worker"):
        modes.add_argument("--"+option, action="store_true")
    args = cli.parse_args()
    if args.smoke:
        print(panel(smoke=True)["evidence"])
    elif args.worker:
        run = panel()
        run.update(seed=int(os.environ["PYTHONHASHSEED"]), rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(json.dumps(run, allow_nan=False))
    else:
        doc = json.loads(OUTPUT.read_bytes()) if args.check else measure()
        expected = panel(reverse=True)["evidence"]
        verify(doc, expected)
        if args.write:
            require(git("rev-parse", "HEAD") == doc["source_commit"] and files() == doc["inputs"],
                    "changed voice inputs")
            publish_json(OUTPUT, encode(doc), create_only=True)
        print(encode(expected).decode(), end="")
