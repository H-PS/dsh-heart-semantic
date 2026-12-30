"""Reproducible local evaluation for the joint lane.

The baseline intentionally concatenates predicate and argument proposals. It
does not apply role compatibility, same-span role competition or frame
consistency checks; both routes use the same attribution cue extractor.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import resource
import statistics
import time
from typing import Any

from .api import (
    ARGUMENT_THRESHOLD,
    PREDICATE_THRESHOLD,
    _factuality,
    _surface_predicate,
    decode,
)


DATA = Path(__file__).with_name("data") / "scenarios.jsonl"


def _span(text: str, needle: str, turn: int, occurrence: int = 0) -> list[int]:
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(needle, start + 1)
    before = text[:start]
    value = text[start:start + len(needle)]
    return [turn, len(before.encode("utf-16-le")) // 2,
            len((before + value).encode("utf-16-le")) // 2]


def _load_rows() -> list[dict[str, Any]]:
    return [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]


def _inputs(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[set[tuple[tuple[int, int, int], str, tuple[int, int, int]]]], list[tuple[list[int], str]]]:
    candidates: list[dict[str, Any]] = []
    arguments: list[dict[str, Any]] = []
    golds: list[set[tuple[tuple[int, int, int], str, tuple[int, int, int]]]] = []
    labels: list[tuple[list[int], str]] = []
    for predicate_spec in row["predicates"]:
        turn = predicate_spec["turn"]
        predicate = _span(row["turns"][turn]["text"], predicate_spec["needle"], turn)
        candidates.append({"predicate": predicate, "confidence": 0.92, "kind": "explicit"})
        expected: set[tuple[tuple[int, int, int], str, tuple[int, int, int]]] = set()
        for argument_spec in predicate_spec.get("arguments", []):
            arg_turn = argument_spec["turn"]
            span = _span(row["turns"][arg_turn]["text"], argument_spec["needle"], arg_turn)
            arguments.append({"predicate": predicate, "role": argument_spec["role"], "span": span, "confidence": 0.88})
            expected.add((tuple(predicate), argument_spec["role"], tuple(span)))
        if predicate_spec["needle"] in {"送给", "寄给", "发给", "交给"}:
            recipient = next((item for item in predicate_spec.get("arguments", []) if item["role"] == "recipient"), None)
            if recipient is not None:
                wrong_span = _span(row["turns"][recipient["turn"]]["text"], recipient["needle"], recipient["turn"])
                arguments.append({"predicate": predicate, "role": "location", "span": wrong_span, "confidence": 0.88})
        golds.append(expected)
        labels.append((predicate, predicate_spec["factuality"]))
    return candidates, arguments, golds, labels


def _baseline(turns: list[dict[str, str]], candidates: list[dict[str, Any]], arguments: list[dict[str, Any]]) -> dict[str, Any]:
    events = []
    triples = []
    for index, candidate in enumerate(candidates):
        predicate = list(candidate["predicate"])
        factual = _factuality(turns, predicate, None)
        selected = []
        seen = set()
        for argument in arguments:
            if argument["predicate"] != predicate or argument["confidence"] < ARGUMENT_THRESHOLD:
                continue
            key = (argument["role"], tuple(argument["span"]))
            if key in seen:
                continue
            seen.add(key)
            value = {
                "role": argument["role"],
                "span": list(argument["span"]),
                "status": factual["factuality"],
                "confidence": argument["confidence"],
                "provenance": {"route": "independent_concat", "commit": "local", "artifact": "evaluate.py", "mode": "baseline"},
            }
            selected.append(value)
            triples.append({"predicate": predicate, "role": argument["role"], "span": list(argument["span"]), "confidence": argument["confidence"]})
        if candidate["confidence"] < PREDICATE_THRESHOLD:
            continue
        events.append({
            "id": f"baseline:e{index}", "predicate": predicate, "lemma": "", "kind": "explicit",
            "roles": list(selected), "arguments": selected,
            "factuality": factual["factuality"], "status": factual["factuality"],
            "confidence": candidate["confidence"], "memory_eligible": factual["memory_eligible"],
            "unresolved": factual["unresolved"], "source": factual["source"],
        })
    return {"events": events, "candidates": [{"predicate": item["predicate"], "status": "candidate"} for item in candidates], "argument_candidates": arguments, "triples": triples}


def _triples(result: dict[str, Any]) -> set[tuple[tuple[int, int, int], str, tuple[int, int, int]]]:
    return {(tuple(item["predicate"]), item["role"], tuple(item["span"])) for item in result.get("triples", [])}


def _f1(tp: int, predicted: int, gold: int) -> float:
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold if gold else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def _score(rows: list[dict[str, Any]], outputs: list[dict[str, Any]], prepared: list[tuple[list[dict[str, Any]], list[dict[str, Any]], list[set[tuple[tuple[int, int, int], str, tuple[int, int, int]]]], list[tuple[list[int], str]]]]) -> dict[str, Any]:
    predicate_gold = predicate_hit = predicate_offered = 0
    role_tp = role_pred = role_gold = 0
    history_tp = history_pred = history_gold = 0
    complete_exact = complete_subset = complete_total = 0
    factual_correct = factual_total = 0
    category_counts: dict[str, dict[str, int]] = {}
    for row, result, (_, _, gold_sets, labels) in zip(rows, outputs, prepared, strict=True):
        offered = {tuple(item["predicate"]) for item in result.get("candidates", [])}
        predicted = _triples(result)
        predicate_gold += len(labels)
        predicate_hit += sum(tuple(predicate) in offered for predicate, _ in labels)
        predicate_offered += len(offered)
        expected = set().union(*gold_sets) if gold_sets else set()
        role_tp += len(predicted & expected)
        role_pred += len(predicted)
        role_gold += len(expected)
        for gold in expected:
            if gold[2][0] < gold[0][0]:
                history_gold += 1
                if gold in predicted:
                    history_tp += 1
        for predicted_item in predicted:
            if predicted_item[2][0] < predicted_item[0][0]:
                history_pred += 1
        event_by_pred = {tuple(event["predicate"]): event for event in result.get("events", [])}
        for predicate, expected_label in labels:
            complete_total += 1
            gold_for_event = gold_sets[labels.index((predicate, expected_label))]
            predicted_for_event = {item for item in predicted if item[0] == tuple(predicate)}
            complete_exact += predicted_for_event == gold_for_event
            complete_subset += gold_for_event <= predicted_for_event
            event = event_by_pred.get(tuple(predicate))
            if event is not None:
                factual_total += 1
                factual_correct += event.get("factuality") == expected_label
        for row_label, (_, expected_label) in zip([row["id"].split("_")[0]], labels):
            counts = category_counts.setdefault(row_label, {"tp": 0, "pred": 0, "gold": 0})
            target = {"neg": "not_asserted", "report": "unknown", "hyp": "possible", "plan": "possible", "imp": "not_asserted", "fact": "asserted", "multi": expected_label}.get(row_label, expected_label)
            event = next(iter(result.get("events", [])), None)
            predicted_label = event.get("factuality") if event else "missing"
            counts["gold"] += expected_label == target
            counts["pred"] += predicted_label == target
            counts["tp"] += predicted_label == target and expected_label == target
    subtask = {}
    for category, counts in category_counts.items():
        subtask[category] = {"f1": round(_f1(counts["tp"], counts["pred"], counts["gold"]), 6), "target_positive": counts["gold"]}
    return {
        "predicate_candidate_recall": round(predicate_hit / predicate_gold, 6) if predicate_gold else 0.0,
        "predicate_candidate_precision": round(predicate_hit / predicate_offered, 6) if predicate_offered else 0.0,
        "role_precision": round(role_tp / role_pred, 6) if role_pred else 0.0,
        "role_recall": round(role_tp / role_gold, 6) if role_gold else 0.0,
        "role_f1": round(_f1(role_tp, role_pred, role_gold), 6),
        "historical_role_recall": round(history_tp / history_gold, 6) if history_gold else 0.0,
        "historical_role_precision": round(history_tp / history_pred, 6) if history_pred else 0.0,
        "historical_wrong_reference_rate": round((history_pred - history_tp) / history_pred, 6) if history_pred else 0.0,
        "complete_event_accuracy": round(complete_exact / complete_total, 6) if complete_total else 0.0,
        "complete_event_coverage": round(complete_subset / complete_total, 6) if complete_total else 0.0,
        "factuality_accuracy": round(factual_correct / factual_total, 6) if factual_total else 0.0,
        "subtask_f1": subtask,
        "samples": len(rows),
    }


def _run_route(rows: list[dict[str, Any]], route: str) -> tuple[list[dict[str, Any]], list[float], int]:
    outputs = []
    timings = []
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for row in rows:
        candidates, arguments, _, _ = _inputs(row)
        started = time.perf_counter()
        if route == "joint":
            output = decode(row["turns"], candidates, arguments)
        else:
            output = _baseline(row["turns"], candidates, arguments)
        timings.append((time.perf_counter() - started) * 1000.0)
        outputs.append(output)
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return outputs, timings, max(0, rss_after - rss_before)


def _rejection_curve(row: dict[str, Any]) -> list[dict[str, Any]]:
    predicate = _span(row["turns"][0]["text"], row["predicates"][0]["needle"], 0)
    curve = []
    for score in (0.20, 0.35, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        result = decode(row["turns"], [{"predicate": predicate, "confidence": score}], [])
        accepted = bool(result["events"])
        curve.append({"candidate_confidence": score, "accepted": accepted, "coverage": 1.0 if accepted else 0.0, "event_count": len(result["events"])})
    return curve


def evaluate() -> dict[str, Any]:
    rows = _load_rows()
    prepared = [_inputs(row) for row in rows]
    joint_outputs, joint_timings, joint_rss = _run_route(rows, "joint")
    baseline_outputs, baseline_timings, baseline_rss = _run_route(rows, "baseline")
    route_report = {}
    for name, outputs, timings, rss in (("independent_concat", baseline_outputs, baseline_timings, baseline_rss), ("joint", joint_outputs, joint_timings, joint_rss)):
        route_report[name] = {
            "metrics": _score(rows, outputs, prepared),
            "cpu_ms_p50": round(statistics.median(timings), 6),
            "cpu_ms_p95": round(_percentile(timings, 0.95), 6),
            "rss_delta_kb": rss,
        }
    artifact_bytes = sum(path.stat().st_size for path in (Path(__file__), DATA))
    return {
        "dataset": {"path": str(DATA), "samples": len(rows)},
        "routes": route_report,
        "joint_thresholds": {"predicate": PREDICATE_THRESHOLD, "argument": ARGUMENT_THRESHOLD},
        "rejection_coverage_curve": _rejection_curve(rows[0]),
        "artifact_bytes": artifact_bytes,
        "external_llm_calls": 0,
    }


def main() -> int:
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
