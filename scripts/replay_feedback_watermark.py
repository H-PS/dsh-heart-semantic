"""Paired replica rollback and equal-length replacement on fixed feedback controls."""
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
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.feedback_group import FeedbackGroup
from s90_lanes.feedback_watermark import PinnedFeedbackGroup, provision
from scripts.export_s90_matrix import publish_json
from scripts.feedback_group_cases import counts, localize, logs, undo
from scripts.replay_feedback102 import message
from scripts import replay_feedback_group as prior
from scripts.replay_feedback_recovery import SEEDS, cases, controls, denied, digest, distribution, require


ARMS = ("replica", "length", "last", "progress")
CUTS = ("complete", "partial")
ATTACKS = ("old", "replacement")
OUTPUT = prior.OUTPUT.with_name("FEEDBACK-WATERMARK-r50.json")
SCOPE = dict(schema="s90.feedback.watermark.v1", arms=list(ARMS), host="NOT_RUN",
             scope="synthetic host replicas, two audiences, separate local observation database",
             external_calls=0, generation_calls=0)


def panel(smoke):
    for index, base in enumerate(cases(smoke)):
        original = {n: localize(n, base) for n in prior.NAMES}
        original["right"][-1]["expires_utc"] = 475
        for reason, tail, now in controls(base):
            updated = localize("left", base + tail)
            other = [message(i, f"other-{i}") for i in range(len(base)+1, len(updated)+1)]
            for cut in CUTS:
                right = original["right"]
                if cut == "partial":
                    right = right + localize("right", [message(len(right)+1, "later")])
                final = dict(left=updated, right=right)
                batch = dict(left=updated, right=original["right"])
                replacement = dict(left=localize("left", base + other), right=right)
                yield index, reason, cut, original, batch, final, replacement, now


def restored(raw, rows, high, now, who="left"):
    return FeedbackGroup.restore_and_project(
        raw, expected_sha256=sha256(raw).hexdigest(), **prior.binding(),
        records=rows, through=high, now_utc=now, audience=who)


def host(path, creation):
    return PinnedFeedbackGroup(path, creation, **prior.binding())


def projected(path, creation, rows, now, who="left", high=None):
    return host(path, creation).project(rows, through=high if high is not None else counts(rows),
                                        now_utc=now, audience=who)


def attempt(path, case, order, times):
    index, reason, cut, original, batch, final, replacement, now = case
    before = FeedbackGroup(**prior.binding())
    initial = before.project(**prior.options(original, 30, "left"))
    require(len(initial["feedback"]) == 1, "missing positive control")
    first = last = before.checkpoint()
    creation = provision(path, **prior.binding())
    require(projected(path, creation, original, 30) == initial, "wrong initial feedback")
    reference = prior.independent(final, now)
    require(not reference["left"]["feedback"] and len(reference["right"]["feedback"]) == 1,
            "unpaired control")
    high = counts(final)
    for arm in order:
        wall, cpu = perf_counter_ns(), process_time_ns()
        try:
            if arm == "progress":
                view = projected(path, creation, batch, now, high=high)
            else:
                if arm == "length":
                    lengths = high.copy()
                live, view = restored(first, batch, high, now)
                if arm == "last":
                    last = live.checkpoint()
        except ContractError:
            view = None
        times[cut][arm].append((perf_counter_ns()-wall, process_time_ns()-cpu))
        require(view == (reference["left"] if cut == "complete" else None), "wrong delivery result")

    # The old replica adds no rows or later clock, leaving the same starting
    # state for replacement. That second probe can complete the right peer.
    observed = path.read_bytes()
    rebounds = {}
    for attack, rows, at in (("old", original, 30), ("replacement", replacement, min(now, 449))):
        outcome = []
        for arm in ARMS:
            try:
                if arm == "progress":
                    view = projected(path, creation, rows, at)
                elif arm == "length" and any(len(rows[n]) < lengths[n] for n in lengths):
                    view = None
                else:
                    _, view = restored(last if arm == "last" else first, rows, counts(rows), at)
            except ContractError:
                view = None
            require(view is None or view["feedback"] == initial["feedback"], "unexpected rebound")
            outcome.append(int(view is not None))
        expected = [1, int(attack == "replacement" or (reason == "expired" and cut == "complete")),
                    int(cut == "partial"), 0]
        require(outcome == expected, "rollback or control mismatch")
        if attack == "old":
            require(path.read_bytes() == observed, "old replica changed the paired state")
        rebounds[attack] = outcome
    for who in prior.NAMES:
        require(projected(path, creation, final, now, who) == reference[who], "continuation drift")
    return rebounds, digest([index, reason, cut, reference, rebounds])


def interruptions(root):
    results = []
    original = FeedbackGroup.project
    for effect in (False, True):
        base = logs(effect)
        retired = dict(base, left=base["left"]+[undo("left", base["left"])])
        replacement = dict(base, left=base["left"]+localize("left", [message(len(retired["left"]), "other")]))
        for code in (51, 52):
            path = root / f"interrupt-{effect}-{code}"
            creation = provision(path, **prior.binding())
            require(projected(path, creation, base, 30)["feedback"], "exit control inactive")
            child = os.fork()
            if child == 0:
                def stop(*args, **kwargs):
                    if code == 52:
                        original(*args, **kwargs)
                    os._exit(code)
                try:
                    with patch.object(FeedbackGroup, "project", stop):
                        projected(path, creation, retired, 30)
                finally:
                    os._exit(53)
            actual = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
            require(actual == code, "did not reach exit boundary")
            results.append(actual)
            for stale in (base, replacement):
                denied(lambda: projected(path, creation, stale, 30))
            require(not projected(path, creation, retired, 30)["feedback"], "undo lost on exit")
    return results


def worker(seed, smoke=False):
    times = {cut: {arm: [] for arm in ARMS} for cut in CUTS}
    rebound = {cut: {attack: [0]*len(ARMS) for attack in ATTACKS} for cut in CUTS}
    reasons = Counter()
    inputs, traces, sizes = [], [], []
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for i, case in enumerate(panel(smoke)):
            index, reason, cut = case[:3]
            inputs.append(digest(case))
            if cut == "complete":
                reasons[reason] += 1
            turn = (seed+i//2+(i%2)*2) % len(ARMS)
            path = root / str(i)
            result, trace = attempt(path, case, ARMS[turn:]+ARMS[:turn], times)
            traces.append(trace)
            sizes.append(path.stat().st_size)
            for attack in ATTACKS:
                rebound[cut][attack] = [a+b for a, b in zip(rebound[cut][attack], result[attack], strict=True)]
        exits = interruptions(root)
    n = sum(reasons.values())
    require(len(traces) == 2*n and min(sizes) > 0, "missing pairing or progress file")
    evidence = dict(cases=index+1, controls=n, by_reason=reasons, rebound=rebound,
                    denied_partial=[len(times["partial"][arm]) for arm in ARMS],
                    continuations=2*len(traces), exit_codes=exits,
                    panel_sha256=digest(inputs), trace_sha256=digest(traces))
    metrics = {}
    for cut in CUTS:
        metrics[cut] = {arm: dict(distribution(pairs), per_second=len(pairs)*1e9/sum(t[0] for t in pairs))
                        for arm, pairs in times[cut].items()}
    return dict(seed=seed, evidence=evidence, metrics=metrics, max_store_bytes=max(sizes),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs():
    name = "scripts/feedback_watermark_inputs.txt"
    files = (prior.ROOT / name).read_text().splitlines()
    require(len(files) == 46 and files == sorted(set(files)) and set(prior.inputs()) <= set(files),
            "unexpected source inventory")
    for path in files:
        require(re.fullmatch(r"(s90_lanes|s90_integrated|scripts)/[\w/]+\.py", path)
                and not re.search(r"/(source|holdout|notice|copying|license)", path, re.I)
                and (prior.ROOT / path).resolve() == prior.ROOT / path, "unexpected dependency")
    return {p: sha256((prior.ROOT / p).read_bytes()).hexdigest() for p in [name, *files]}


def measure(smoke=False):
    revision, files = prior.head(), inputs()
    runs = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        command = [sys.executable, "-B", "-m", "scripts.replay_feedback_watermark", "--worker"]
        start = perf_counter_ns()
        data = subprocess.check_output(command + (["--smoke"] if smoke else []), cwd=prior.ROOT,
                                       env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=120)
        elapsed = perf_counter_ns()-start
        run = json.loads(data)
        runs.append(dict(run, cold_ms=(run.pop("ready_ns")-start)/1e6, elapsed_ms=elapsed/1e6))
    require(revision == prior.head() and inputs() == files, "study inputs changed")
    return dict(SCOPE, source_commit=revision, inputs=files, runs=runs)


def encoded(record):
    return (json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def verify(doc, evidence, smoke=False):
    seeds = SEEDS[:1] if smoke else SEEDS
    require(all(encoded(doc.get(k)) == encoded(v) for k, v in SCOPE.items())
            and doc["inputs"] == inputs() and re.fullmatch("[0-9a-f]{40}", doc["source_commit"])
            and len(doc["runs"]) == len(seeds), "scope, inputs or seeds changed")
    expected_cases, expected_n = (4, 43) if smoke else (16, 176)
    require((evidence["cases"], evidence["controls"]) == (expected_cases, expected_n),
            "unexpected calibration or panel")
    fields = {"samples", "per_second", *(f"{kind}_p{p}_ms"
                                        for kind in ("cpu", "wall") for p in (50, 95, 99))}
    for seed, run in zip(seeds, doc["runs"], strict=True):
        require(type(run["seed"]) is int and run["seed"] == seed
                and encoded(run["evidence"]) == encoded(evidence)
                and run["metrics"].keys() == set(CUTS), "paired evidence drift")
        require(all(type(run[k]) is int and run[k] > 0 for k in ("rss_kib", "max_store_bytes"))
                and all(type(run[k]) in (float, int) and isfinite(run[k]) for k in ("cold_ms", "elapsed_ms"))
                and 0 < run["cold_ms"] < run["elapsed_ms"], "invalid resources")
        for metrics in run["metrics"].values():
            require(metrics.keys() == set(ARMS), "missing control")
            for item in metrics.values():
                require(item.keys() == fields and type(item["samples"]) is int
                        and item["samples"] == expected_n
                        and all(type(v) in (int, float) and isfinite(v) and v > 0 for v in item.values())
                        and all(item[f"{kind}_p50_ms"] <= item[f"{kind}_p95_ms"] <= item[f"{kind}_p99_ms"]
                                <= run["elapsed_ms"] for kind in ("cpu", "wall"))
                        and 0 < expected_n*1000/item["per_second"] <= run["elapsed_ms"],
                        "wrong denominator, throughput or timings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    for action in ("smoke", "write", "check"):
        modes.add_argument("--"+action, action="store_true")
    args = parser.parse_args()
    if args.worker:
        ready = perf_counter_ns()
        result = worker(int(os.environ["PYTHONHASHSEED"]), args.smoke)
        print(json.dumps(dict(result, ready_ns=ready), allow_nan=False))
        return
    if not (args.smoke or args.write or args.check):
        parser.error("choose --smoke, --write or --check")
    if args.write:
        require(not subprocess.check_output(["git", "status", "--short", "--", *inputs()], cwd=prior.ROOT),
                "commit study inputs before recording results")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    reference = worker(SEEDS[0], args.smoke)["evidence"]
    verify(doc, reference, args.smoke)
    if args.write:
        require(doc["source_commit"] == prior.head() and doc["inputs"] == inputs(), "late input drift")
        publish_json(OUTPUT, encoded(doc), create_only=True)
    if args.check:
        require(OUTPUT.read_bytes() == encoded(doc), "noncanonical record")
    print(reference["cases"], reference["controls"], reference["rebound"], digest(reference)[:12])


if __name__ == "__main__":
    main()
