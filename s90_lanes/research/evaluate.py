from __future__ import annotations

import argparse
import json
import math
import pickle
import resource
import statistics
import time
from collections import Counter
from pathlib import Path

from .api import DModel, EModel
from .core import DATA_PATH, ROLES, load_records, materialize_gold, span_to_text
from .decoding import decode_proposals


GROUPS = (
    (1, 2, 5, 7, 8, 14, 16, 23, 31, 35, 38, 45),
    (6, 11, 12, 15, 22, 24, 27, 33, 39, 41, 42, 48),
    (3, 10, 17, 18, 19, 28, 30, 34, 40, 43, 44, 46),
    (4, 9, 13, 20, 21, 25, 26, 29, 32, 36, 37, 47),
)
RISK_SLICES = ("negation", "quotation", "hypothesis", "factuality")


def split_records(records, split):
    if split == "transfer":
        test = load_records(DATA_PATH.with_name("transfer.jsonl"))
        if {row["id"] for row in records} & {row["id"] for row in test}:
            raise ValueError("overlapping transfer IDs")
        yield records, test
    elif split == "legacy":
        yield [row for index, row in enumerate(records) if index % 4], records[::4]
    else:
        groups = [{f"r{identifier:02d}" for identifier in group} for group in GROUPS]
        if set.union(*groups) != {row["id"] for row in records} or sum(map(len, groups)) != len(records):
            raise ValueError("group assignment must cover every development ID exactly once")
        for group in groups:
            yield [row for row in records if row["id"] not in group], [row for row in records if row["id"] in group]


def _roles(events):
    return {(tuple(event["predicate"]), item["role"], tuple(item["span"]))
            for event in events for item in event["arguments"]}


def _pool(result):
    return {(tuple(item["predicate"]), item["role"], tuple(item["span"])) for item in result["argument_candidates"]}


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _scores(counts):
    hits, predicted, gold = counts["hits"], counts["predicted"], counts["gold"]
    return {"hits": hits, "predicted": predicted, "gold": gold, "precision": _ratio(hits, predicted),
            "recall": _ratio(hits, gold), "f1": _ratio(2 * hits, predicted + gold)}


def _update(counts, predicted, gold):
    counts.update(hits=len(predicted & gold), predicted=len(predicted), gold=len(gold))


def _slices(record, index):
    yield "factuality"
    yield from record["events"][index].get("slices", [])


def summarize(samples):
    metric_names = ("candidates", "predicates", "semantic_role", "history_role", "complete_event", "oov_candidates", "oracle_role_pool")
    metrics = {key: Counter() for key in metric_names}
    by_role = {role: Counter() for role in ROLES}
    statuses = {name: Counter() for name in RISK_SLICES}
    errors = Counter({key: 0 for key in ("no_predicate", "rejected_predicate", "missing_argument", "wrong_choice")})
    exact = negative = false_positive = 0
    for record, result, oracle, vocabulary in samples:
        gold = materialize_gold(record)
        expected = {tuple(item["predicate"]): item for item in gold}
        events = {tuple(item["predicate"]): item for item in result["events"]}
        candidates = {tuple(item["predicate"]) for item in result["candidates"]}
        _update(metrics["candidates"], candidates, expected.keys())
        _update(metrics["predicates"], events.keys(), expected.keys())
        oov = {key for key in candidates | expected.keys() if span_to_text(record["turns"], key) not in vocabulary}
        _update(metrics["oov_candidates"], candidates & oov, expected.keys() & oov)
        wanted, output = _roles(gold), _roles(result["events"])
        _update(metrics["semantic_role"], output, wanted)
        _update(metrics["oracle_role_pool"], _pool(oracle), wanted)
        _update(metrics["history_role"], {key for key in output if key[2][0] < key[0][0]},
                {key for key in wanted if key[2][0] < key[0][0]})
        for role in ROLES:
            _update(by_role[role], {key for key in output if key[1] == role}, {key for key in wanted if key[1] == role})
        pool = _pool(result)
        for key in wanted - output:
            if key[0] not in candidates:
                errors["no_predicate"] += 1
            elif key[0] not in events:
                errors["rejected_predicate"] += 1
            elif key not in pool:
                errors["missing_argument"] += 1
            else:
                errors["wrong_choice"] += 1
        complete = 0
        for index, (predicate, event) in enumerate(expected.items()):
            prediction = events.get(predicate)
            correct = prediction is not None and prediction["status"] == event["status"]
            for label in _slices(record, index):
                statuses[label].update(gold=1, hits=int(correct))
            if correct and _roles([event]) == _roles([prediction]):
                complete += 1
        metrics["complete_event"].update(hits=complete, predicted=len(events), gold=len(expected))
        exact += int(complete == len(expected) == len(events))
        if not expected:
            negative += 1
            false_positive += bool(events)
    history = metrics["history_role"]
    return {
        **{key: _scores(counts) for key, counts in metrics.items()},
        "samples": len(samples), "exact_dialogues": exact,
        "negative_dialogues": negative, "false_positive_dialogues": false_positive,
        "candidate_width": _ratio(metrics["candidates"]["predicted"], len(samples)),
        "error_reference_rate": _ratio(history["predicted"] - history["hits"], history["predicted"]),
        "by_role": {key: _scores(counts) for key, counts in by_role.items()},
        "role_misses": dict(errors),
        "status": {name: {"hits": counts["hits"], "gold": counts["gold"], "accuracy": _ratio(counts["hits"], counts["gold"])}
                   for name, counts in statuses.items()},
    }


def latency(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    return {"n": len(values), "mean": statistics.mean(values), "p50": statistics.median(ordered),
            "p95": ordered[math.ceil(len(values) * 0.95) - 1], "p99": ordered[math.ceil(len(values) * 0.99) - 1]}


def _fit(route, train, history):
    model = DModel(use_history=history) if route == "D" else EModel(use_history=history, use_pos=route == "E-pos")
    return model.fit(train)


def run(route, split, history):
    samples, folds, wall, cpu = [], [], [], []
    for train, test in split_records(load_records(), split):
        model = _fit(route, train, history)
        folds.append({"train": len(train), "test": len(test)})
        for row in test:
            turns = row["turns"]
            started = time.perf_counter_ns()
            cpu_start = time.process_time_ns()
            result = model.decode(turns)
            cpu.append((time.process_time_ns() - cpu_start) / 1e6)
            wall.append((time.perf_counter_ns() - started) / 1e6)
            supplied = [{"predicate": event["predicate"], "confidence": 1.0} for event in materialize_gold(row)]
            oracle = decode_proposals(model, turns, route[0], "diagnostic-only", supplied, 0.0)
            samples.append((row, result, oracle, model.predicate_lexicon))
    return {"route": route, "split": split, "history": history, "folds": folds, **summarize(samples),
            "dialogue_wall_ms": latency(wall), "dialogue_cpu_ms": latency(cpu),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def benchmark(route, repeats):
    records = load_records()
    turns = [turn for row in records for turn in row["turns"]]
    started = time.perf_counter_ns()
    model = _fit(route, records, True)
    model.decode(turns[:1])
    cold = (time.perf_counter_ns() - started) / 1e6
    size = len(pickle.dumps(model, protocol=5))
    results = {}
    for length in (1, 2, 20, 50):
        wall, cpu = [], []
        for index in range(repeats):
            start = 2 * index % len(turns)
            dialogue = (turns + turns)[start:start + length]
            started = time.perf_counter_ns()
            cpu_start = time.process_time_ns()
            model.decode(dialogue)
            cpu.append((time.process_time_ns() - cpu_start) / 1e6)
            wall.append((time.perf_counter_ns() - started) / 1e6)
        results[length] = {"wall_ms": latency(wall), "cpu_ms": latency(cpu)}
    return {"route": route, "fit_and_first_decode_ms": cold, "model_pickle_bytes": size, "lengths": results,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local development comparisons, not the independent S90 HOLDOUT.")
    parser.add_argument("--route", choices=("D", "E", "E-pos"), required=True)
    parser.add_argument("--split", choices=("grouped", "legacy", "transfer"), default="grouped")
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--benchmark", type=int, metavar="REPEATS")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.benchmark is not None:
        if args.benchmark < 1 or args.no_history:
            parser.error("benchmark requires a positive repeat count and the default history setting")
        result = benchmark(args.route, args.benchmark)
    else:
        result = run(args.route, args.split, not args.no_history)
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
