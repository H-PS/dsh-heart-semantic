"""Reproducible local evaluation for the cross-turn lane."""
from __future__ import annotations

import json
from pathlib import Path
import resource
import time
from typing import Any

from .api import resolve, resolve_single_focus


DATA = Path(__file__).with_name("data") / "dialogues.json"


def _offsets(text: str) -> list[int]:
    values = [0]
    for char in text:
        values.append(values[-1] + (2 if ord(char) > 0xFFFF else 1))
    return values


def _span(turn: int, text: str, needle: str, occurrence: int = 0) -> list[int]:
    cursor = 0
    start = -1
    for _ in range(occurrence + 1):
        start = text.find(needle, cursor)
        if start < 0:
            raise ValueError(f"cannot find {needle!r} in turn {turn}: {text!r}")
        cursor = start + len(needle)
    offsets = _offsets(text)
    return [turn, offsets[start], offsets[start + len(needle)]]


def materialise(row: dict[str, Any]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    turns = row["turns"]
    events = []
    for spec in row["events"]:
        turn = int(spec["turn"])
        text = turns[turn]["text"]
        event = {
            "id": spec["id"],
            "predicate": _span(turn, text, spec["predicate"], int(spec.get("predicate_occurrence", 0))),
            "arguments": [],
        }
        for role, value in spec.get("arguments", {}).items():
            if isinstance(value, dict) and value.get("zero"):
                event["arguments"].append({"role": role, "zero": True})
            else:
                mention = value["text"] if isinstance(value, dict) else value
                occurrence = int(value.get("occurrence", 0)) if isinstance(value, dict) else 0
                event["arguments"].append({"role": role, "span": _span(turn, text, mention, occurrence)})
        events.append(event)
    return turns, events


def _binding_set(row: dict[str, Any], result: dict[str, Any], input_events: list[dict[str, Any]]) -> tuple[set[tuple[str, str, tuple[int, int, int]]], set[tuple[str, str, tuple[int, int, int]]]]:
    expected: set[tuple[str, str, tuple[int, int, int]]] = set()
    input_by_id = {event["id"]: event for event in input_events}
    for item in row.get("expected_bindings", []):
        target_event, target_role = item["to"].split(":", 1)
        target_span = next(argument["span"] for argument in input_by_id[target_event]["arguments"]
                           if argument["role"] == target_role)
        expected.add((item["event"], item["role"], tuple(target_span)))
    predicted: set[tuple[str, str, tuple[int, int, int]]] = set()
    for event in result["events"]:
        for argument in event.get("arguments", []):
            if argument.get("mention_span") or argument.get("implicit"):
                predicted.add((event["id"], argument["role"], tuple(argument["span"])))
    return expected, predicted


def evaluate(rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = rows if rows is not None else json.loads(DATA.read_text(encoding="utf-8"))
    expected_total = multi_hits = baseline_hits = 0
    predicted_total = false_positive = 0
    status_total = status_hits = 0
    source_total = source_hits = 0
    complete_total = complete_hits = 0
    correction_total = correction_hits = 0
    cancel_total = cancel_hits = 0
    negation_total = negation_hits = 0
    hypothesis_total = hypothesis_hits = 0
    quoted_total = quoted_hits = 0
    start = time.perf_counter()
    for row in rows:
        turns, events = materialise(row)
        result = resolve(turns, events)
        baseline = resolve_single_focus(turns, events)
        expected, predicted = _binding_set(row, result, events)
        gold_slots = {(item["event"], item["role"]) for item in row.get("expected_bindings", [])}
        scoped_predicted = {item for item in predicted if item[:2] in gold_slots}
        expected_total += len(expected)
        multi_hits += len(expected & scoped_predicted)
        predicted_total += len(scoped_predicted)
        false_positive += len(scoped_predicted - expected)
        by_id = {event["id"]: event for event in result["events"]}
        row_complete = True
        for event_id, status in row.get("expected_status", {}).items():
            status_total += 1
            hit = by_id.get(event_id, {}).get("status") == status
            status_hits += int(hit)
            row_complete = row_complete and hit
        if row.get("expected_status"):
            label = row["label"]
            if label == "correction":
                correction_total += 1
                correction_hits += int(row_complete)
            if label == "cancel":
                cancel_total += 1
                cancel_hits += int(row_complete)
            if label == "negation":
                negation_total += 1
                negation_hits += int(row_complete)
        if row.get("expected_source"):
            source_total += 1
            event = by_id[next(iter(row["expected_source"]))]
            hit = event.get("source") == next(iter(row["expected_source"].values())) and not event.get("memory_eligible")
            source_hits += int(hit)
            if row["label"] == "hypothetical":
                hypothesis_total += 1
                hypothesis_hits += int(hit)
            if row["label"] == "reported":
                quoted_total += 1
                quoted_hits += int(hit)
        if row.get("expected_bindings") or row.get("expected_status") or row.get("expected_source"):
            complete_total += 1
            complete_hits += int(row_complete and len(result["events"]) == len(events) and len(expected & scoped_predicted) == len(expected))
        baseline_by_id = {event["id"]: event for event in baseline["events"]}
        for item in row.get("expected_bindings", []):
            event = baseline_by_id.get(item["event"], {})
            if any(argument.get("role") == item["role"] for argument in event.get("arguments", [])):
                target_event, target_role = item["to"].split(":", 1)
                target_span = next(argument["span"] for argument in events if argument["id"] == target_event for argument in argument.get("arguments", []) if argument["role"] == target_role)
                baseline_hits += int(next(argument for argument in event["arguments"] if argument["role"] == item["role"])["span"] == target_span)
    elapsed = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    size = sum(path.stat().st_size for path in Path(__file__).parent.rglob("*.py"))
    return {
        "cases": len(rows),
        "cross_turn_binding": {
            "expected": expected_total,
            "multi_hypothesis_hits": multi_hits,
            "multi_hypothesis_recall": round(multi_hits / expected_total, 6) if expected_total else 0.0,
            "multi_hypothesis_precision": round(multi_hits / predicted_total, 6) if predicted_total else 0.0,
            "error_reference_rate": round(false_positive / predicted_total, 6) if predicted_total else 0.0,
            "single_focus_hits": baseline_hits,
            "single_focus_recall": round(baseline_hits / expected_total, 6) if expected_total else 0.0,
        },
        "status": {
            "all_expected_status_accuracy": round(status_hits / status_total, 6) if status_total else 0.0,
            "correction_accuracy": round(correction_hits / correction_total, 6) if correction_total else 0.0,
            "cancel_accuracy": round(cancel_hits / cancel_total, 6) if cancel_total else 0.0,
            "negation_accuracy": round(negation_hits / negation_total, 6) if negation_total else 0.0,
            "quoted_source_accuracy": round(quoted_hits / quoted_total, 6) if quoted_total else 0.0,
            "hypothetical_source_accuracy": round(hypothesis_hits / hypothesis_total, 6) if hypothesis_total else 0.0,
            "factuality_accuracy": round(source_hits / source_total, 6) if source_total else 0.0,
        },
        "complete_event": {"accuracy": round(complete_hits / complete_total, 6) if complete_total else 0.0,
                           "correct": complete_hits, "total": complete_total},
        "performance": {"cpu_seconds": round(elapsed, 6), "rss_kb": int(rss), "python_bytes": size},
        "not_run": ["predicate_candidate_recall", "precise_semantic_role_f1"],
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2, sort_keys=True))
