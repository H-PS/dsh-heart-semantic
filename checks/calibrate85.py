#!/usr/bin/env python3
"""Independent confidence calibration and coarse FP/FN cause analysis for S85.

Reuses audit85/score85.py for frozen-data and strict prediction-contract
validation.  Outputs aggregate statistics only (no texts or spans).
Usage: python -B -X utf8 checks/calibrate85.py --predictions PATH --json-out PATH
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AUDIT = ROOT / "audit85"
sys.path.insert(0, str(AUDIT))
import score85  # noqa: E402

ROLES = ("actor", "theme")
CAUSES = (
    "predicate_miss",
    "role_missing",
    "historical_turn_misalignment",
    "same_turn_boundary_misalignment",
    "other",
)
BIN_COUNT = 10


def _key(triple: dict) -> tuple:
    return (tuple(triple["predicate"]), triple["role"], tuple(triple["span"]))


def _ratio(num: float, den: float):
    return (float(num) / float(den)) if den else None


def _calibration_entry(items: list[tuple[bool, float]]) -> dict:
    n = len(items)
    if not n:
        return {
            "n": 0, "tp": 0, "fp": 0,
            "mean_confidence": None, "mean_confidence_tp": None, "mean_confidence_fp": None,
            "brier": None, "ece": None,
            "bins": [{
                "lo": i / BIN_COUNT, "hi": (i + 1) / BIN_COUNT,
                "n": 0, "tp": 0, "fp": 0,
                "mean_confidence": None, "precision": None,
            } for i in range(BIN_COUNT)],
        }
    bins = [{"n": 0, "tp": 0, "conf_sum": 0.0} for _ in range(BIN_COUNT)]
    brier_sum = 0.0
    tp = 0
    conf_tp_sum = 0.0
    conf_fp_sum = 0.0
    for is_tp, conf in items:
        target = 1.0 if is_tp else 0.0
        brier_sum += (conf - target) ** 2
        idx = min(BIN_COUNT - 1, int(conf * BIN_COUNT))
        b = bins[idx]
        b["n"] += 1
        b["tp"] += int(is_tp)
        b["conf_sum"] += conf
        if is_tp:
            tp += 1
            conf_tp_sum += conf
        else:
            conf_fp_sum += conf
    bins_out = []
    ece = 0.0
    for i, b in enumerate(bins):
        if b["n"]:
            mean_conf = b["conf_sum"] / b["n"]
            precision = b["tp"] / b["n"]
            ece += (b["n"] / n) * abs(precision - mean_conf)
            bins_out.append({
                "lo": i / BIN_COUNT, "hi": (i + 1) / BIN_COUNT,
                "n": b["n"], "tp": b["tp"], "fp": b["n"] - b["tp"],
                "mean_confidence": mean_conf, "precision": precision,
            })
        else:
            bins_out.append({
                "lo": i / BIN_COUNT, "hi": (i + 1) / BIN_COUNT,
                "n": 0, "tp": 0, "fp": 0,
                "mean_confidence": None, "precision": None,
            })
    conf_all = sum(conf for _, conf in items)
    return {
        "n": n, "tp": tp, "fp": n - tp,
        "mean_confidence": conf_all / n,
        "mean_confidence_tp": _ratio(conf_tp_sum, tp),
        "mean_confidence_fp": _ratio(conf_fp_sum, n - tp),
        "brier": brier_sum / n,
        "ece": ece,
        "bins": bins_out,
    }


def _confidence_analysis(dialogues, gold_rows, pred_rows) -> dict:
    overall: list[tuple[bool, float]] = []
    by_domain = {"chat": [], "task": []}
    by_role = {role: [] for role in ROLES}
    for dialogue, gold, prediction in zip(dialogues, gold_rows, pred_rows):
        gold_set = {_key(t) for t in gold["triples"]}
        domain = gold["domain"]
        for triple in prediction["triples"]:
            item = (_key(triple) in gold_set, float(triple["confidence"]))
            overall.append(item)
            by_domain[domain].append(item)
            by_role[triple["role"]].append(item)
    return {
        "overall": _calibration_entry(overall),
        "by_domain": {d: _calibration_entry(v) for d, v in by_domain.items()},
        "by_role": {r: _calibration_entry(v) for r, v in by_role.items()},
    }


def _empty_causes() -> dict:
    return {cause: 0 for cause in CAUSES}


def _classify_fp(pred_key, pred_roles: dict, gold_roles: dict) -> str:
    pred, role, span = pred_key
    if pred not in gold_roles:
        return "predicate_miss"
    gold_span = gold_roles[pred][role]  # gold is validated complete for both roles
    if span[0] != gold_span[0]:
        return "historical_turn_misalignment"
    if span != gold_span:
        return "same_turn_boundary_misalignment"
    return "other"


def _classify_fn(gold_key, pred_roles: dict) -> str:
    pred, role, span = gold_key
    if pred not in pred_roles:
        return "predicate_miss"
    if role not in pred_roles[pred]:
        return "role_missing"
    pred_span = pred_roles[pred][role]
    if pred_span[0] != span[0]:
        return "historical_turn_misalignment"
    if pred_span != span:
        return "same_turn_boundary_misalignment"
    return "other"


def _error_bucket() -> dict:
    return {"fp_total": 0, "fp_causes": _empty_causes(),
            "fn_total": 0, "fn_causes": _empty_causes()}


def _error_breakdown(dialogues, gold_rows, pred_rows) -> dict:
    overall = _error_bucket()
    by_domain = {"chat": _error_bucket(), "task": _error_bucket()}
    for dialogue, gold, prediction in zip(dialogues, gold_rows, pred_rows):
        gold_set = {_key(t) for t in gold["triples"]}
        pred_set = {_key(t) for t in prediction["triples"]}
        gold_roles = {}
        for pred, role, span in gold_set:
            gold_roles.setdefault(pred, {})[role] = span
        pred_roles = {}
        for pred, role, span in pred_set:
            pred_roles.setdefault(pred, {})[role] = span
        domain = gold["domain"]
        for key in pred_set - gold_set:
            cause = _classify_fp(key, pred_roles, gold_roles)
            for bucket in (overall, by_domain[domain]):
                bucket["fp_total"] += 1
                bucket["fp_causes"][cause] += 1
        for key in gold_set - pred_set:
            cause = _classify_fn(key, pred_roles)
            for bucket in (overall, by_domain[domain]):
                bucket["fn_total"] += 1
                bucket["fn_causes"][cause] += 1
    for bucket in [overall, *by_domain.values()]:
        bucket["unclassified_fp"] = bucket["fp_total"] - sum(bucket["fp_causes"].values())
        bucket["unclassified_fn"] = bucket["fn_total"] - sum(bucket["fn_causes"].values())
    return {"overall": overall, "by_domain": by_domain}


def analyze(dialogues, gold_rows, pred_rows, strict_report: dict | None = None) -> dict:
    if strict_report is None:
        strict_report = score85.score_dataset(dialogues, gold_rows, pred_rows)
    overall_strict = strict_report["overall"]["triple_metrics"]
    confidence = _confidence_analysis(dialogues, gold_rows, pred_rows)
    breakdown = _error_breakdown(dialogues, gold_rows, pred_rows)
    if confidence["overall"]["tp"] != overall_strict["tp"] or \
            confidence["overall"]["fp"] != overall_strict["fp"]:
        raise RuntimeError("calibration/strict mismatch")
    if breakdown["overall"]["fp_total"] != overall_strict["fp"] or \
            breakdown["overall"]["fn_total"] != overall_strict["fn"]:
        raise RuntimeError("cause/strict mismatch")
    return {
        "schema_version": 1,
        "scope": "aggregate-only calibration; no texts or spans emitted",
        "contract": {"valid": True},
        "strict_validation": {
            "dialogues": len(dialogues),
            "turns": sum(len(d["turns"]) for d in dialogues),
            "gold_triples": strict_report["overall"]["gold_triples"],
            "pred_triples": strict_report["overall"]["pred_triples"],
            "tp": overall_strict["tp"], "fp": overall_strict["fp"], "fn": overall_strict["fn"],
        },
        "confidence": confidence,
        "error_breakdown": breakdown,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        score85.verify_freeze()
        dialogues = score85.load_jsonl(score85.DEFAULT_INPUT, name="input")
        gold_rows = score85.load_jsonl(score85.DEFAULT_GOLD, name="gold")
        pred_rows = score85.load_jsonl(args.predictions, name="predictions")
        # Strict scorer validates coordinates, UTF-16 boundaries, dedupe and shape.
        strict_report = score85.score_dataset(dialogues, gold_rows, pred_rows)
        report = analyze(dialogues, gold_rows, pred_rows, strict_report)
    except score85.ContractError as exc:
        print(json.dumps({"error": {"code": exc.code, "line": exc.line}}), file=sys.stderr)
        return 2
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    summary = {
        "ok": True,
        "dialogues": report["strict_validation"]["dialogues"],
        "pred_triples": report["strict_validation"]["pred_triples"],
        "brier": report["confidence"]["overall"]["brier"],
        "ece": report["confidence"]["overall"]["ece"],
        "fp_total": report["error_breakdown"]["overall"]["fp_total"],
        "fn_total": report["error_breakdown"]["overall"]["fn_total"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
