#!/usr/bin/env python3
"""Strict evaluator for the frozen S85 cross-turn challenge set.

Only aggregated counts are printed/written; never echo input texts or spans.
Prediction contract (one JSON line per dialogue, same order as input):
  {"triples":[{"predicate":[turn,start,end],"role":"actor"|"theme",
               "span":[turn,start,end],"confidence":0.0..1.0}, ...]}
Coordinates are 0-based UTF-16 half-open offsets.  Role spans may refer to an
earlier turn (<= predicate turn), never a future turn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "input.jsonl"
DEFAULT_GOLD = HERE / "gold.jsonl"
DEFAULT_FREEZE = HERE / "FREEZE-SHA256.txt"
ROLES = ("actor", "theme")


class ContractError(ValueError):
    def __init__(self, code: str, line: int | None = None):
        self.code = code
        self.line = line
        super().__init__(code if line is None else f"{code} at line {line}")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _utf16_boundaries(text: str) -> tuple[set[int], int]:
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    return set(offsets), offsets[-1]


def load_jsonl(path: Path, *, name: str) -> list[dict]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"read_{name}") from exc
    lines = raw.splitlines()
    if not lines:
        raise ContractError(f"empty_{name}")
    rows = []
    for index, line in enumerate(lines, start=1):
        if not line.strip():
            raise ContractError(f"blank_{name}_line", index)
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ContractError(f"invalid_{name}_json", index) from exc
        if not isinstance(value, dict):
            raise ContractError(f"{name}_not_object", index)
        rows.append(value)
    return rows


def verify_freeze() -> None:
    try:
        lines = DEFAULT_FREEZE.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ContractError("read_freeze") from exc
    pins = {}
    for line in lines:
        parts = line.split()
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ContractError("bad_freeze_format")
        pins[parts[1]] = parts[0].lower()
    for name, path in (("input.jsonl", DEFAULT_INPUT), ("gold.jsonl", DEFAULT_GOLD)):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if pins.get(name) != digest:
            raise ContractError("freeze_mismatch_" + name)


def _turn_tables(dialogues: list[dict]) -> list[list[set[int]]]:
    return [
        [_utf16_boundaries(turn["text"])[0] for turn in dialogue["turns"]]
        for dialogue in dialogues
    ]


def validate_input(dialogues: list[dict]) -> None:
    for index, dialogue in enumerate(dialogues, start=1):
        if not isinstance(dialogue, dict) or set(dialogue) != {"turns"}:
            raise ContractError("bad_input_line", index)
        turns = dialogue["turns"]
        if not isinstance(turns, list) or not turns:
            raise ContractError("bad_input_turns", index)
        for turn in turns:
            if not isinstance(turn, dict) or set(turn) != {"speaker", "text"}:
                raise ContractError("bad_input_turn", index)
            if not isinstance(turn["speaker"], str) or not turn["speaker"]:
                raise ContractError("bad_input_speaker", index)
            if not isinstance(turn["text"], str) or not turn["text"]:
                raise ContractError("bad_input_text", index)


def _validate_span(value, bounds: list[set[int]], line: int, label: str) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3 or not all(_is_int(x) for x in value):
        raise ContractError(f"bad_{label}_shape", line)
    turn, start, end = value
    if not 0 <= turn < len(bounds):
        raise ContractError(f"bad_{label}_turn", line)
    if start not in bounds[turn] or end not in bounds[turn]:
        raise ContractError(f"bad_{label}_utf16_boundary", line)
    if start >= end:
        raise ContractError(f"bad_{label}_empty_range", line)
    return (turn, start, end)


def validate_gold(gold_rows: list[dict], dialogues: list[dict]) -> list[dict]:
    if len(gold_rows) != len(dialogues):
        raise ContractError("gold_line_count")
    all_bounds = _turn_tables(dialogues)
    for index, (gold, dialogue) in enumerate(zip(gold_rows, dialogues), start=1):
        if not isinstance(gold, dict) or not {"dialogue_id", "domain", "tags", "triples"} <= set(gold):
            raise ContractError("bad_gold_line", index)
        if gold["domain"] not in ("chat", "task"):
            raise ContractError("bad_gold_domain", index)
        if not isinstance(gold["tags"], list) or not all(isinstance(x, str) for x in gold["tags"]):
            raise ContractError("bad_gold_tags", index)
        triples = gold["triples"]
        if not isinstance(triples, list):
            raise ContractError("bad_gold_triples", index)
        bounds = all_bounds[index - 1]
        seen = set()
        pred_roles: dict[tuple[int, int, int], set[str]] = {}
        for triple in triples:
            if not isinstance(triple, dict) or set(triple) != {"predicate", "role", "span"}:
                raise ContractError("bad_gold_triple_shape", index)
            role = triple["role"]
            if role not in ROLES:
                raise ContractError("bad_gold_role", index)
            pred = _validate_span(triple["predicate"], bounds, index, "gold_predicate")
            span = _validate_span(triple["span"], bounds, index, "gold_span")
            if span[0] > pred[0]:
                raise ContractError("gold_future_role_span", index)
            key = (pred, role, span)
            if key in seen:
                raise ContractError("gold_duplicate_triple", index)
            seen.add(key)
            if role in pred_roles.setdefault(pred, set()):
                raise ContractError("gold_duplicate_role", index)
            pred_roles[pred].add(role)
        for roles in pred_roles.values():
            if roles != set(ROLES):
                raise ContractError("gold_incomplete_event", index)
    return gold_rows


def validate_predictions(pred_rows: list[dict], dialogues: list[dict]) -> None:
    if len(pred_rows) != len(dialogues):
        raise ContractError("prediction_line_count")
    all_bounds = _turn_tables(dialogues)
    for index, (prediction, dialogue) in enumerate(zip(pred_rows, dialogues), start=1):
        if not isinstance(prediction, dict) or set(prediction) != {"triples"}:
            raise ContractError("bad_prediction_line", index)
        triples = prediction["triples"]
        if not isinstance(triples, list):
            raise ContractError("bad_prediction_triples", index)
        bounds = all_bounds[index - 1]
        seen_exact = set()
        seen_pred_role = set()
        for triple in triples:
            if not isinstance(triple, dict) or set(triple) != {
                "predicate", "role", "span", "confidence"
            }:
                raise ContractError("bad_prediction_triple_shape", index)
            role = triple["role"]
            if role not in ROLES:
                raise ContractError("bad_prediction_role", index)
            pred = _validate_span(triple["predicate"], bounds, index, "predicate")
            span = _validate_span(triple["span"], bounds, index, "span")
            if span[0] > pred[0]:
                raise ContractError("prediction_future_role_span", index)
            confidence = triple["confidence"]
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise ContractError("bad_prediction_confidence", index)
            if not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0:
                raise ContractError("prediction_confidence_range", index)
            key = (pred, role, span)
            if key in seen_exact:
                raise ContractError("prediction_duplicate_triple", index)
            if (pred, role) in seen_pred_role:
                raise ContractError("prediction_duplicate_role_for_predicate", index)
            seen_exact.add(key)
            seen_pred_role.add((pred, role))


def _ratio(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _prf(tp: int, fp: int, fn: int) -> dict:
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
    }


def _empty_bucket() -> dict:
    return {
        "dialogues": 0, "turns": 0, "gold_triples": 0, "pred_triples": 0,
        "tp": 0, "fp": 0, "fn": 0,
        "role": {role: {"gold": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0} for role in ROLES},
        "events": {
            "gold": 0, "pred_complete": 0, "tp": 0, "incomplete_pred": 0,
        },
        "cross_turn": {"gold": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0},
        "earlier_turn": {"gold": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0},
        "empty_turns": 0, "empty_turn_pred_triples": 0,
        "empty_dialogues": 0, "empty_dialogue_false_alarms": 0,
        "conf_all": [0.0, 0], "conf_tp": [0.0, 0], "conf_fp": [0.0, 0],
    }


def _add_subset(bucket: dict, key: str, gold: set, pred: set) -> None:
    bucket[key]["gold"] += len(gold)
    bucket[key]["pred"] += len(pred)
    bucket[key]["tp"] += len(gold & pred)
    bucket[key]["fp"] += len(pred - gold)
    bucket[key]["fn"] += len(gold - pred)


def _add_dialogue(bucket: dict, turns_count: int, last_turn: int,
                  gold_set: set, pred_set: set,
                  preds_with_conf: list[tuple[tuple, str, tuple, float]]) -> None:
    bucket["dialogues"] += 1
    bucket["turns"] += turns_count
    bucket["gold_triples"] += len(gold_set)
    bucket["pred_triples"] += len(pred_set)
    bucket["tp"] += len(gold_set & pred_set)
    bucket["fp"] += len(pred_set - gold_set)
    bucket["fn"] += len(gold_set - pred_set)
    for role in ROLES:
        gs = {x for x in gold_set if x[1] == role}
        ps = {x for x in pred_set if x[1] == role}
        r = bucket["role"][role]
        r["gold"] += len(gs)
        r["pred"] += len(ps)
        r["tp"] += len(gs & ps)
        r["fp"] += len(ps - gs)
        r["fn"] += len(gs - ps)

    gold_by_pred = {}
    for pred, role, span in gold_set:
        gold_by_pred.setdefault(pred, {})[role] = span
    pred_by_pred = {}
    for pred, role, span in pred_set:
        pred_by_pred.setdefault(pred, {})[role] = span
    gold_event_count = len(gold_by_pred)
    pred_complete = 0
    event_tp = 0
    for pred, roles in pred_by_pred.items():
        if set(roles) == set(ROLES):
            pred_complete += 1
            if pred in gold_by_pred and all(roles[r] == gold_by_pred[pred][r] for r in ROLES):
                event_tp += 1
    bucket["events"]["gold"] += gold_event_count
    bucket["events"]["pred_complete"] += pred_complete
    bucket["events"]["tp"] += event_tp
    bucket["events"]["incomplete_pred"] += sum(1 for roles in pred_by_pred.values() if len(roles) == 1)

    # Cross-turn role = role span resolves to a previous turn (historical antecedent).
    g_cross = {x for x in gold_set if x[2][0] < x[0][0]}
    p_cross = {x for x in pred_set if x[2][0] < x[0][0]}
    _add_subset(bucket, "cross_turn", g_cross, p_cross)
    # Earlier-turn roles = events located before the dialogue's final turn.
    g_hist = {x for x in gold_set if x[0][0] < last_turn}
    p_hist = {x for x in pred_set if x[0][0] < last_turn}
    _add_subset(bucket, "earlier_turn", g_hist, p_hist)

    gold_turns = {x[0][0] for x in gold_set}
    bucket["empty_turns"] += max(0, turns_count - len(gold_turns))
    if not gold_set:
        bucket["empty_dialogues"] += 1
        if pred_set:
            bucket["empty_dialogue_false_alarms"] += 1
    for pred, role, span, conf in preds_with_conf:
        key = (pred, role, span)
        is_tp = key in gold_set
        bucket["conf_all"][0] += conf
        bucket["conf_all"][1] += 1
        if is_tp:
            bucket["conf_tp"][0] += conf
            bucket["conf_tp"][1] += 1
        else:
            bucket["conf_fp"][0] += conf
            bucket["conf_fp"][1] += 1
        if pred[0] not in gold_turns:
            bucket["empty_turn_pred_triples"] += 1


def _finalize(bucket: dict) -> dict:
    role_out = {}
    for role in ROLES:
        r = bucket["role"][role]
        role_out[role] = {
            "gold": r["gold"], "pred": r["pred"], **_prf(r["tp"], r["fp"], r["fn"]),
        }
    role_micro = _prf(bucket["tp"], bucket["fp"], bucket["fn"])
    role_macro_f1 = (role_out["actor"]["f1"] + role_out["theme"]["f1"]) / 2.0
    ev = bucket["events"]
    event_out = {
        "gold": ev["gold"], "pred_complete": ev["pred_complete"],
        "tp": ev["tp"], "fp": ev["pred_complete"] - ev["tp"],
        "fn": ev["gold"] - ev["tp"], "incomplete_pred": ev["incomplete_pred"],
        **_prf(ev["tp"], ev["pred_complete"] - ev["tp"], ev["gold"] - ev["tp"]),
    }
    cross = bucket["cross_turn"]
    hist = bucket["earlier_turn"]
    empty_turn_fp = bucket["empty_turn_pred_triples"]
    return {
        "dialogues": bucket["dialogues"],
        "turns": bucket["turns"],
        "gold_triples": bucket["gold_triples"],
        "pred_triples": bucket["pred_triples"],
        "triple_metrics": {**role_micro, "macro_role_f1": role_macro_f1},
        "role_metrics": role_out,
        "complete_event": event_out,
        "historical_roles": {
            "cross_turn_resolved": {
                "gold": cross["gold"], "pred": cross["pred"],
                **_prf(cross["tp"], cross["fp"], cross["fn"]),
            },
            "earlier_turn_events": {
                "gold": hist["gold"], "pred": hist["pred"],
                **_prf(hist["tp"], hist["fp"], hist["fn"]),
            },
        },
        "false_positives": {
            "fp_triples": bucket["fp"],
            "fp_share_of_pred": _ratio(bucket["fp"], bucket["pred_triples"]),
            "empty_turns": bucket["empty_turns"],
            "empty_turn_pred_triples": empty_turn_fp,
            "empty_turn_fp_share_of_all_pred": _ratio(empty_turn_fp, bucket["pred_triples"]),
            "empty_dialogues": bucket["empty_dialogues"],
            "empty_dialogue_false_alarms": bucket["empty_dialogue_false_alarms"],
        },
        "confidence": {
            "mean_all": _ratio(bucket["conf_all"][0], bucket["conf_all"][1]),
            "mean_tp": _ratio(bucket["conf_tp"][0], bucket["conf_tp"][1]),
            "mean_fp": _ratio(bucket["conf_fp"][0], bucket["conf_fp"][1]),
        },
    }


def score_dataset(dialogues: list[dict], gold_rows: list[dict], pred_rows: list[dict]) -> dict:
    validate_input(dialogues)
    validate_gold(gold_rows, dialogues)
    validate_predictions(pred_rows, dialogues)
    overall = _empty_bucket()
    by_domain = {"chat": _empty_bucket(), "task": _empty_bucket()}
    for dialogue, gold, prediction in zip(dialogues, gold_rows, pred_rows):
        gold_set = {
            (tuple(t["predicate"]), t["role"], tuple(t["span"])) for t in gold["triples"]
        }
        preds_with_conf = [
            (tuple(t["predicate"]), t["role"], tuple(t["span"]), float(t["confidence"]))
            for t in prediction["triples"]
        ]
        pred_set = {(p, r, s) for p, r, s, _ in preds_with_conf}
        last_turn = len(dialogue["turns"]) - 1
        for bucket in (overall, by_domain[gold["domain"]]):
            _add_dialogue(bucket, len(dialogue["turns"]), last_turn,
                          gold_set, pred_set, preds_with_conf)
    return {
        "schema_version": 1,
        "scope": "aggregate-only; no texts or labels emitted",
        "overall": _finalize(overall),
        "by_domain": {domain: _finalize(bucket) for domain, bucket in by_domain.items()},
        "contract": {"valid": True},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        if args.input.resolve() == DEFAULT_INPUT and args.gold.resolve() == DEFAULT_GOLD:
            verify_freeze()
        dialogues = load_jsonl(args.input, name="input")
        validate_input(dialogues)
        gold_rows = load_jsonl(args.gold, name="gold")
        validate_gold(gold_rows, dialogues)
        pred_rows = load_jsonl(args.predictions, name="predictions")
        result = score_dataset(dialogues, gold_rows, pred_rows)
    except ContractError as exc:
        print(json.dumps({"error": {"code": exc.code, "line": exc.line}}, separators=(",", ":")),
              file=sys.stderr)
        return 2
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.json_out is not None:
        args.json_out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
