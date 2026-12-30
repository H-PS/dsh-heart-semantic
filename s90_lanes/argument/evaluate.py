"""Reproducible local experiments. Never reads the evaluation lane's data."""
from __future__ import annotations

import argparse
import json
import math
import resource
import statistics
import time
from collections import Counter
from pathlib import Path

from s90_integrated.schema import ROLES

from .api import oracle_coverage, predict_arguments
from .corpus import load


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else 0.


def metrics(hit, predicted, gold):
    return {"hit": hit, "predicted": predicted, "gold": gold, "p": ratio(hit, predicted),
            "r": ratio(hit, gold), "f1": ratio(2 * hit, predicted + gold)}


def triples(items):
    return {(tuple(item["predicate"]), item["role"], tuple(item["span"])) for item in items}


def keys(events):
    return {tuple(event["predicate"]) for event in events}


def arguments(events):
    return [{"predicate": event["predicate"], **item} for event in events for item in event["arguments"]]


def baseline(rows):
    from baselines.s89_b.engine import Engine
    from baselines.s89_b.ranker import Ranker

    model = Path(__file__).resolve().parents[2] / "baselines/s89_b/models/B.json"
    engine = Engine(Ranker.load(model))
    outputs = []
    for row in rows:
        last = len(row["turns"]) - 1
        result, pools = engine.run(row["turns"])
        events = [event for event in result["events"] if event["predicate"][0] == last]
        candidates = [item for item in result["candidates"] if item["predicate"][0] == last]
        pool = [{"predicate": predicate, "role": role, "span": span}
                for predicate, groups in pools.items() if predicate[0] == last
                for role, spans in groups.items() for span in spans]
        output = [{"predicate": event["predicate"], "role": role, "span": span}
                  for event in events for role, span in event["roles"].items()]
        outputs.append((candidates, events, pool, output))
    return outputs


def facts(rows, outputs):
    fields = ("negated", "quoted", "hypothetical", "factuality")
    correct = Counter()
    positives = {field: [0, 0, 0] for field in fields[:-1]}
    matches = total = 0
    for row, (_, events, _, _) in zip(rows, outputs, strict=True):
        by_pred = {tuple(event["predicate"]): event for event in events}
        for field in positives:
            expected = {tuple(event["predicate"]) for event in row["gold"]["events"] if event[field]}
            found = {pred for pred, event in by_pred.items() if event[field]}
            for index, group in enumerate((expected & found, found, expected)):
                positives[field][index] += len(group)
        for event in row["gold"]["events"]:
            total += 1
            predicted = by_pred.get(tuple(event["predicate"]))
            if predicted is not None:
                matches += 1
                for field in fields:
                    correct[field] += predicted[field] == event[field]
    result = {field: {"correct": correct[field], "matched": matches, "gold": total,
                      "matched_accuracy": ratio(correct[field], matches), "accuracy": ratio(correct[field], total)}
              for field in fields}
    for field, values in positives.items():
        result[field]["positive"] = metrics(*values)
    return result


def evaluate(rows, upstream=None, *, use_base=False, **options):
    role_counts = {role: [0, 0, 0] for role in sorted(ROLES)}
    counts = Counter()
    misses = Counter()
    squared_error = 0.
    for index, row in enumerate(rows):
        turns = row["turns"]
        gold_events = row["gold"]["events"]
        expected = triples(arguments(gold_events))
        targets = keys(gold_events)
        if upstream is None:
            events = candidates = [{"predicate": list(pred)} for pred in sorted(targets)]
        else:
            candidates, events, pool, output = upstream[index]
        if not use_base:
            offered = [{"span": event["predicate"]} for event in events]
            pool = predict_arguments(turns, offered, **options)
            output = predict_arguments(turns, offered, mode="selected", **options)
        offered = keys(candidates)
        chosen = keys(events)
        actual = triples(output)
        reachable = triples(pool)
        hits = expected & actual
        counts["wrong_predicate_fp"] += sum(pred not in targets for pred, role, span in actual - expected)
        counts["chosen_gold_roles"] += sum(pred in chosen for pred, role, span in expected)
        counts["offered_gold_roles"] += sum(pred in offered for pred, role, span in expected)
        counts["not_exported"] += len(actual - reachable)
        if not use_base:
            for item in pool:
                key = tuple(item["predicate"]), item["role"], tuple(item["span"])
                squared_error += (item["confidence"] - int(key in expected)) ** 2
        for triple in expected - actual:
            if triple[0] not in offered:
                misses["no_predicate"] += 1
            elif triple[0] not in chosen:
                misses["unselected"] += 1
            elif triple not in reachable:
                misses["out_of_pool"] += 1
            else:
                misses["selection"] += 1
        for position, group in enumerate((hits, actual, expected)):
            for pred, role, span in group:
                role_counts[role][position] += 1
                if span[0] < pred[0]:
                    counts[f"history{position}"] += 1
        counts["candidate_hit"] += len(targets & offered)
        counts["offered"] += len(offered)
        counts["chosen_hit"] += len(chosen & targets)
        counts["chosen"] += len(chosen)
        counts["events"] += len(targets)
        counts["pool_hit"] += len(expected & reachable)
        counts["pool_size"] += len(reachable)
        counts["exact_turn"] += int(actual == expected and targets == chosen)
        counts["empty_gold"] += int(not targets)
        counts["empty_false"] += int(not targets and bool(chosen))
        for predicate in targets & chosen:
            counts["complete"] += int(not any(item[0] == predicate for item in actual ^ expected))
    by_role = {role: metrics(*values) for role, values in role_counts.items()}
    micro = metrics(*(sum(column) for column in zip(*role_counts.values(), strict=True)))
    history = metrics(*(counts[f"history{index}"] for index in range(3)))
    return {
        "rows": len(rows), "conditioned": upstream is None,
        "predicate_pool": metrics(counts["candidate_hit"], counts["offered"], counts["events"]),
        "predicate_chosen": metrics(counts["chosen_hit"], counts["chosen"], counts["events"]),
        "pool": metrics(counts["pool_hit"], counts["pool_size"], micro["gold"]),
        "pool_brier": None if use_base else ratio(squared_error, counts["pool_size"]),
        "not_exported": counts["not_exported"], "wrong_predicate_fp": counts["wrong_predicate_fp"],
        "offered_gold_roles": counts["offered_gold_roles"], "chosen_gold_roles": counts["chosen_gold_roles"],
        "width": ratio(counts["pool_size"], counts["chosen"]),
        "roles": micro, "by_role": by_role,
        "macro_f1": round(statistics.mean(item["f1"] for item in by_role.values()), 6),
        "history": history,
        "wrong_reference": ratio(history["predicted"] - history["hit"], history["predicted"]) if history["predicted"] else None,
        "complete": counts["complete"], "event_accuracy": ratio(counts["complete"], counts["events"]),
        "exact_turns": counts["exact_turn"], "turn_accuracy": ratio(counts["exact_turn"], len(rows)),
        "negative_turns": counts["empty_gold"], "negative_false": counts["empty_false"], "misses": dict(misses),
    }


def timing(rows, *, method="hybrid", repeat=20):
    timings = []
    calls = [(row["turns"], [{"span": event["predicate"]} for event in row["gold"]["events"]]) for row in rows]
    for turns, candidates in calls:
        predict_arguments(turns, candidates, method=method)
    for _ in range(repeat):
        for turns, candidates in calls:
            started = time.process_time_ns()
            predict_arguments(turns, candidates, method=method)
            timings.append((time.process_time_ns() - started) / 1e6)
    timings.sort()
    return {"calls": len(timings), "cpu_ms_mean": round(statistics.mean(timings), 5),
            "calls_per_cpu_s": round(1000 / statistics.mean(timings), 1),
            **{f"cpu_ms_p{pct}": round(timings[math.ceil(len(timings) * pct / 100) - 1], 5)
               for pct in (50, 95, 99)}}


def benchmark(rows):
    first = rows[0]
    started = time.process_time_ns()
    predict_arguments(first["turns"], first["gold"]["events"])
    cold = (time.process_time_ns() - started) / 1e6
    result = {method: timing(rows, method=method) for method in ("rules", "lr", "hybrid")}
    for size in (2, 20, 50):
        turns = [{"speaker": str(index % 2), "text": "小杨买了两份报纸。"} for index in range(size - 1)]
        turns = [*turns, {"speaker": "B", "text": "他读完了。"}]
        sample = {"turns": turns, "gold": {"events": [{"predicate": [size - 1, 1, 3]}]}}
        result[f"stress_{size}"] = timing([sample], repeat=200)
    result["first_call_cpu_ms"] = round(cold, 5)
    result["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["weights_bytes"] = Path(__file__).with_name("weights.json").stat().st_size
    return result


def compare(rows):
    report = {method: evaluate(rows, method=method) for method in ("rules", "lr", "hybrid")}
    report["no_history"] = evaluate(rows, history_window=0)
    report["top1"] = evaluate(rows, max_per_role=1)
    report["oracle"] = oracle_coverage(rows)
    try:
        upstream = baseline(rows)
    except (ImportError, FileNotFoundError) as exc:
        report["baseline"] = {"status": "NOT_RUN", "reason": str(exc)}
        return report
    report["baseline"] = evaluate(rows, upstream, use_base=True)
    report["baseline_hybrid"] = evaluate(rows, upstream)
    report["baseline_facts"] = facts(rows, upstream)
    report["before_predicate_selection"] = oracle_coverage([
        {**row, "candidates": candidates} for row, (candidates, _, _, _) in zip(rows, upstream, strict=True)])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("cal", "dev", "challenge", "long"), default="dev")
    parser.add_argument("--bench", action="store_true")
    options = parser.parse_args()
    rows = load(options.split)
    if options.bench:
        report = benchmark(rows)
    elif options.split == "cal":
        report = {str(threshold): evaluate(rows, threshold=threshold)["roles"]
                  for threshold in (.4, .45, .5, .55, .6, .65, .7)}
    else:
        report = compare(rows)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
