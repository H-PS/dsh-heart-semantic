"""One frozen, same-sample scorer for the four stage-0 arms."""
from __future__ import annotations

import json
import resource
import statistics
import time
from pathlib import Path
from typing import Any

from .decoder import RouteUnavailable, decode_dialogue
from .schema import span_key, validate_turns

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "fixtures" / "s90_stage0_input.jsonl"
GOLD = ROOT / "fixtures" / "s90_stage0_gold.jsonl"


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _gold_triples(gold: dict[str, Any]) -> set[tuple[tuple[int, int, int], str, tuple[int, int, int]]]:
    return {(span_key(event["predicate"]), argument["role"], span_key(argument["span"]))
            for event in gold.get("events", []) for argument in event.get("arguments", [])}


def _gold_predicates(gold: dict[str, Any]) -> set[tuple[int, int, int]]:
    return {span_key(event["predicate"]) for event in gold.get("events", [])}


def _predicted_triples(result: dict[str, Any]) -> set[tuple[tuple[int, int, int], str, tuple[int, int, int]]]:
    return {(span_key(item["predicate"]), str(item["role"]), span_key(item["span"]))
            for item in result.get("triples", [])}


def _event_map(result: dict[str, Any]) -> dict[tuple[int, int, int], dict[str, Any]]:
    return {span_key(event["predicate"]): event for event in result.get("events", [])}


def _score(rows: list[dict[str, Any]], golds: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, Any]:
    gold_count = pred_hit = 0
    gold_roles = pred_roles = tp = 0
    history_gold = history_tp = history_pred = history_wrong = 0
    complete = complete_total = 0
    factual_total = factual_correct = 0
    oracle_total = oracle_hit = 0
    for row, gold, result in zip(rows, golds, results, strict=True):
        turns = validate_turns(row["turns"])
        gold_preds = _gold_predicates(gold)
        offered = {span_key(item["predicate"]) for item in result.get("candidates", [])}
        gold_count += len(gold_preds)
        pred_hit += len(gold_preds & offered)
        expected = _gold_triples(gold)
        predicted = _predicted_triples(result)
        tp += len(expected & predicted)
        gold_roles += len(expected)
        pred_roles += len(predicted)
        by_pred = _event_map(result)
        argument_candidates = {(span_key(item["predicate"]), str(item["role"]), span_key(item["span"]))
                              for item in result.get("argument_candidates", [])}
        for predicate, role, span in expected:
            if span[0] < predicate[0]:
                history_gold += 1
                if (predicate, role, span) in predicted:
                    history_tp += 1
            if (predicate, role, span) in argument_candidates:
                oracle_hit += 1
            oracle_total += 1
        for predicate, role, span in predicted:
            if span[0] < predicate[0]:
                history_pred += 1
                if (predicate, role, span) not in expected:
                    history_wrong += 1
        for event_gold in gold.get("events", []):
            predicate = span_key(event_gold["predicate"])
            complete_total += 1
            expected_event = {(predicate, a["role"], span_key(a["span"])) for a in event_gold.get("arguments", [])}
            if expected_event <= predicted:
                complete += 1
            if predicate in by_pred and "status" in event_gold:
                factual_total += 1
                if by_pred[predicate].get("status") == event_gold["status"]:
                    factual_correct += 1
    precision = tp / pred_roles if pred_roles else 0.0
    recall = tp / gold_roles if gold_roles else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "predicate_candidate_recall": round(pred_hit / gold_count, 6) if gold_count else 0.0,
        "predicate_candidates_hit": pred_hit,
        "predicate_candidates_gold": gold_count,
        "argument_oracle_coverage": round(oracle_hit / oracle_total, 6) if oracle_total else 0.0,
        "argument_oracle_hit": oracle_hit,
        "argument_oracle_gold": oracle_total,
        "role_precision": round(precision, 6),
        "role_recall": round(recall, 6),
        "role_f1": round(f1, 6),
        "historical_role_recall": round(history_tp / history_gold, 6) if history_gold else 0.0,
        "historical_wrong_reference_rate": round(history_wrong / history_pred, 6) if history_pred else 0.0,
        "complete_event_accuracy": round(complete / complete_total, 6) if complete_total else 0.0,
        "factuality_accuracy": round(factual_correct / factual_total, 6) if factual_total else 0.0,
        "samples": len(rows),
    }


def _measure(route: str, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    outputs = []
    timings = []
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    for row in rows:
        started = time.perf_counter_ns()
        result = decode_dialogue(
            row["turns"], route=route,
            shadow_routes=["local_s89", "s88"] if route == "s90-integrated" else [],
        )
        timings.append((time.perf_counter_ns() - started) / 1_000_000)
        outputs.append(result)
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return outputs, {
        "cpu_ms_p50": round(statistics.median(timings), 4) if timings else 0.0,
        "cpu_ms_p95": round(sorted(timings)[max(0, int(len(timings) * 0.95) - 1)], 4) if timings else 0.0,
        "rss_ru_maxrss_kb": int(rss_after),
        "rss_ru_maxrss_delta_kb": max(0, int(rss_after - rss_before)),
    }


def evaluate() -> dict[str, Any]:
    rows = _load(INPUT)
    golds = _load(GOLD)
    if len(rows) != len(golds):
        raise ValueError("stage-0 fixture input/gold count mismatch")
    arms = [("S88", "s88"), ("local S89", "local_s89"),
            ("S89-B", "external_b"), ("S90-integrated", "s90-integrated")]
    report = {
        "protocol": {
            "input": str(INPUT.relative_to(ROOT)),
            "gold": str(GOLD.relative_to(ROOT)),
            "new_samples": len(rows),
            "scorer": "s90_integrated.score",
            "source": "hand-authored synthetic stage-0 fixture, not production evidence",
        },
        "arms": [],
    }
    for label, route in arms:
        started = time.perf_counter_ns()
        try:
            outputs, perf = _measure(route, rows)
        except RouteUnavailable as exc:
            report["arms"].append({"arm": label, "route": route, "status": "NOT_RUN",
                                   "reason": str(exc), "metrics": {}})
            continue
        metrics = _score(rows, golds, outputs)
        metrics.update(perf)
        metrics["wall_ms"] = round((time.perf_counter_ns() - started) / 1_000_000, 4)
        report["arms"].append({"arm": label, "route": route, "status": "RUN", "metrics": metrics})
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
