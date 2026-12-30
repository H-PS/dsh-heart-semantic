"""Replay stored predictions offline and independently cross-check exact scores."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .api import score_all
from .dataset import read_rows, split_name
from .run import digest, protocol


def read_predictions(path):
    predictions = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record["id"] in predictions:
                raise ValueError("duplicate prediction ID")
            predictions[record["id"]] = record["result"]
    return predictions


def _bindings(output):
    bindings = set()
    for event in output.get("events", []):
        key = tuple(event["predicate"])
        for name, span in event.get("roles", {}).items():
            bindings.add((key, name, tuple(span)))
        for argument in event.get("arguments", []):
            bindings.add((key, argument["role"], tuple(argument["span"])))
    for item in output.get("triples", []):
        bindings.add((tuple(item["predicate"]), item["role"], tuple(item["span"])))
    return bindings


def independent_counts(rows, outputs):
    """Direct per-event reconstruction, independent of api normalization and matching."""
    counts = Counter()
    for row in rows:
        output = outputs[row["id"]]
        found = {tuple(event["predicate"]) for event in output.get("events", [])}
        offered = set()
        for candidate in output.get("candidates", []):
            if isinstance(candidate, dict):
                candidate = candidate["predicate"] if "predicate" in candidate else candidate["span"]
            offered.add(tuple(candidate))
        bindings = _bindings(output)
        counts["predicate_predicted"] += len(found)
        counts["role_predicted"] += len(bindings)
        counts["historical_role_predicted"] += sum(span[0] < predicate[0] for predicate, _, span in bindings)
        for event in row["gold"]["events"]:
            predicate = tuple(event["predicate"])
            complete = predicate in found
            counts["predicate_gold"] += 1
            counts["predicate_hit"] += int(complete)
            counts["predicate_candidates_hit"] += int(predicate in offered)
            for name, span in event["roles"].items():
                correct = (predicate, name, tuple(span)) in bindings
                counts["role_gold"] += 1
                counts["role_hit"] += int(correct)
                if span[0] < predicate[0]:
                    counts["historical_role_gold"] += 1
                    counts["historical_role_hit"] += int(correct)
                complete = complete and correct
            counts["complete"] += int(complete)
    return counts


def cross_check(rows, outputs):
    metrics = score_all(rows, outputs)
    counts = independent_counts(rows, outputs)
    complete = counts.pop("complete", 0)
    if metrics["predicate_candidates_hit"] is None:
        counts.pop("predicate_candidates_hit", None)
    for name, value in counts.items():
        if metrics[name] != value:
            raise ValueError(f"independent count mismatch: {name}")
    accuracy = round(complete / counts["predicate_gold"], 6) if counts["predicate_gold"] else 0.0
    if metrics["complete_event_accuracy"] != accuracy:
        raise ValueError("complete event mismatch")
    return metrics


def diagnostics(rows, outputs):
    history = Counter()
    pools = Counter()
    for row in rows:
        result = outputs[row["id"]]
        gold = {tuple(event["predicate"]): event["roles"] for event in row["gold"]["events"]}
        predicted = _bindings(result)
        for predicate, role, span in predicted:
            if span[0] >= predicate[0]:
                continue
            if predicate not in gold:
                history["wrong_predicate"] += 1
            elif role not in gold[predicate]:
                history["absent_label"] += 1
            elif span == tuple(gold[predicate][role]):
                history["exact"] += 1
            elif gold[predicate][role][0] == predicate[0]:
                history["gold_local"] += 1
            else:
                history["wrong_history_span"] += 1
        if "argument_candidates" in result:
            pool = {(tuple(item["predicate"]), item["role"], tuple(item["span"]))
                    for item in result["argument_candidates"]}
            truth = {(predicate, role, tuple(span)) for predicate, roles in gold.items() for role, span in roles.items()}
            pools["correct_outside_pool"] += len((predicted & truth) - pool)
            pools["in_pool_missed"] += len((pool & truth) - predicted)
    return dict(history=dict(history), argument_pool=dict(pools))


def replay(split, predictions, report=None):
    rows = read_rows(split)
    meta = protocol(split, rows)
    checksum = digest(predictions)
    outputs = read_predictions(predictions)
    metrics = cross_check(rows, outputs)
    checked = []
    if report:
        recorded = json.loads(report.read_text(encoding="utf-8"))
        for key in ("split_sha256", "scorer_sha256"):
            if recorded["protocol"][key] != meta[key]:
                raise ValueError(f"{key} mismatch")
        for arm in recorded["arms"]:
            if arm.get("predictions_sha256") != checksum:
                continue
            if any(arm["metrics"][name] != value for name, value in metrics.items()):
                raise ValueError(f"report mismatch: {arm['arm']}")
            checked.append(arm["arm"])
        if not checked:
            raise ValueError("prediction digest not found in report")
    return dict(protocol=meta, predictions_sha256=checksum, matched_arms=checked,
                metrics=metrics, diagnostics=diagnostics(rows, outputs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, type=split_name)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(args.split, args.predictions, args.report), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
