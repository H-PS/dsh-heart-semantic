#!/usr/bin/env python3
"""Fit bounded m88 reranking weights for joint88 on the approved training fold.

Only the local development files ``tmp/split/{input,gold}.jsonl`` and
``tmp/devbase88.jsonl`` are read.  The base model is
``delivery87/expanded.json``; all non-joint sections are copied verbatim.
No dialogue text is written to the model or diagnostic output.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN_ROWS = list(range(334, 357))
DEFAULT_L2 = 0.1
DEFAULT_GUARD_WEIGHT = 1.0


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def load_joint_module():
    path = ROOT / "joint88" / "run.py"
    spec = importlib.util.spec_from_file_location("fit88_joint88_run", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load joint88 module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def collect_slots(inputs, golds, devbase, joint, deps, base_model, *, rows=None):
    """Collect aligned slots. The historical CLI keeps its 23-row selection."""
    slots = []
    raw_feature_names = set()
    for offset, row_id in enumerate(TRAIN_ROWS if rows is None else rows):
        turns = inputs[row_id]["turns"]
        gold_triples = golds[row_id]["triples"]
        base_triples = devbase[offset]["triples"]
        for gold in gold_triples:
            pred = list(gold["predicate"])
            role = gold["role"]
            gold_span = tuple(int(x) for x in gold["span"])
            causal = joint._causal_base_rows(base_triples, pred[0])
            original = deps.core.build_slot_candidates(turns, causal, pred, role)
            augmented = deps.augment(turns, causal, pred, role, original)
            items, _, _, _ = joint._normalize_augment_return(
                augmented, turns, pred[0], deps, None, False)
            items = [
                {"cand": it["cand"],
                 "ctx": joint._complete_ctx(it.get("ctx"), turns, pred, role, False, None, deps)}
                for it in items
            ]
            base_span = items[0]["ctx"].get("base_span") if items else None
            candidates = []
            for item in items:
                cand = item["cand"]
                span = tuple(int(x) for x in cand["span"])
                if span[0] > pred[0]:
                    raise AssertionError("future candidate leaked into training slot")
                features = deps.core.featurize_link(item)
                base_logit = float(base_model.link_bias) + float(joint.linear_score(
                    base_model.link_weights, base_model.link_features, features))
                m88_keys = sorted(k for k in cand if k.startswith("m88_"))
                raw_feature_names.update(m88_keys)
                candidates.append({
                    "span": span,
                    "base_logit": base_logit,
                    "has_m88": bool(m88_keys),
                    "raw_features": {k: float(cand[k]) for k in m88_keys},
                })
            slots.append({
                "row": row_id,
                "pred": tuple(pred),
                "role": role,
                "gold_span": gold_span,
                "historical": gold_span[0] < pred[0],
                "base_span": tuple(int(x) for x in base_span) if base_span is not None else None,
                "candidates": candidates,
            })
    feature_names = sorted(raw_feature_names)
    if not feature_names:
        raise RuntimeError("no m88_* features found; mention88 augmentation did not run")
    for slot in slots:
        for cand in slot["candidates"]:
            cand["x"] = np.array(
                [cand["raw_features"].get(name, 0.0) for name in feature_names], dtype=float)
            del cand["raw_features"]
    return slots, feature_names


def build_pairs(slots, feature_names, guard_weight=DEFAULT_GUARD_WEIGHT):
    """Exact-span positive/negative pairs with normalized per-slot mass."""
    rows, margins, diffs, weights = [], [], [], []
    counts = {"hist_slots": 0, "hist_pairs": 0, "guard_slots": 0, "guard_pairs": 0,
              "missing_hist_positive": 0}
    for slot in slots:
        positives = [c for c in slot["candidates"] if c["span"] == slot["gold_span"]]
        if not positives:
            if slot["historical"]:
                counts["missing_hist_positive"] += 1
            continue
        positive = positives[0]
        if slot["historical"]:
            negatives = [c for c in slot["candidates"] if c["span"] != slot["gold_span"]]
            if not negatives:
                continue
            counts["hist_slots"] += 1
            per_pair = 1.0 / len(negatives)
            counts["hist_pairs"] += len(negatives)
            kind = 1
        else:
            # Guard slots: current gold is positive; augmented historical
            # candidates carrying m88 features are negatives.
            negatives = [
                c for c in slot["candidates"]
                if c["has_m88"] and c["span"] != slot["gold_span"]
            ]
            if not negatives or guard_weight <= 0.0:
                continue
            counts["guard_slots"] += 1
            per_pair = float(guard_weight) / len(negatives)
            counts["guard_pairs"] += len(negatives)
            kind = 2
        for negative in negatives:
            if negative["span"] == slot["gold_span"]:
                raise AssertionError("positive/negative exact-span collision")
            rows.append(slot["row"])
            margins.append(float(positive["base_logit"] - negative["base_logit"]))
            diffs.append(positive["x"] - negative["x"])
            weights.append(float(per_pair))
            # kind is retained only implicitly via row/slot weights; keep the
            # array length aligned for assertions and diagnostics.
            if kind not in (1, 2):
                raise AssertionError("bad pair kind")
    return {
        "rows": np.asarray(rows, dtype=int),
        "margins": np.asarray(margins, dtype=float),
        "diffs": np.asarray(diffs, dtype=float) if diffs else np.zeros((0, len(feature_names))),
        "weights": np.asarray(weights, dtype=float),
        "counts": counts,
    }


def fit_pairwise_logistic(margins, diffs, weights, l2=DEFAULT_L2):
    """Regularized pairwise logistic ranker; returns weights in raw feature units.

    Feature scales are RMS-normalized for conditioning/regularization without
    centering, because joint88 applies m88_bias to every candidate and it
    therefore cancels in within-slot ranking.
    """
    n_features = diffs.shape[1]
    if len(margins) == 0:
        return np.zeros(n_features, dtype=float)
    total_weight = max(1e-12, float(weights.sum()))
    rms = np.sqrt((weights[:, None] * diffs * diffs).sum(axis=0) / total_weight)
    scale = np.where(rms > 1e-6, np.maximum(rms, 0.25), 1.0)
    scaled = diffs / scale
    w = np.zeros(n_features, dtype=float)

    def loss(vec):
        z = margins + scaled @ vec
        term = np.where(
            z >= 0.0,
            weights * np.log1p(np.exp(-np.clip(z, 0.0, 60.0))),
            weights * (-z + np.log1p(np.exp(np.clip(z, -60.0, 0.0)))),
        )
        return float(0.5 * l2 * (vec @ vec) + term.sum())

    current = loss(w)
    for _ in range(50):
        z = margins + scaled @ w
        prob = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        grad = -scaled.T @ (weights * (1.0 - prob)) + l2 * w
        hess = (scaled * (weights * prob * (1.0 - prob))[:, None]).T @ scaled + l2 * np.eye(n_features)
        step = np.linalg.solve(hess + 1e-12 * np.eye(n_features), grad)
        alpha = 1.0
        accepted = False
        while alpha > 1e-6:
            candidate = w - alpha * step
            candidate_loss = loss(candidate)
            if candidate_loss <= current - 1e-12:
                w = candidate
                current = candidate_loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted or float(np.max(np.abs(alpha * step))) < 1e-8:
            break
    return w / scale


def choose_candidate(slot, weight_by_name, feature_names):
    weights = np.array([weight_by_name.get(name, 0.0) for name in feature_names], dtype=float)
    best = None
    best_key = None
    scores = []
    for index, cand in enumerate(slot["candidates"]):
        bonus = float(cand["x"] @ weights)
        score = float(cand["base_logit"] + bonus) + float(weight_by_name.get("__bias__", 0.0))
        tie = 1.0 if slot["base_span"] is not None and cand["span"] == slot["base_span"] else 0.0
        key = (score, tie, len(cand["span"]), -index)
        scores.append((score, cand, bonus))
        if best_key is None or key > best_key:
            best_key = key
            best = (score, cand, bonus)
    return best, scores


def evaluate(weight_by_name, slots, feature_names, row_filter=None):
    metrics = {
        "slots": 0, "hist_total": 0, "hist_top1": 0, "hist_recall_at5": 0,
        "hist_mrr_sum": 0.0, "guard_total": 0, "guard_false_history": 0,
        "guard_active_total": 0, "guard_active_false_history": 0,
        "guard_active_gold_top1": 0, "all_gold_top1": 0,
    }
    for slot in slots:
        if row_filter is not None and slot["row"] not in row_filter:
            continue
        best, scores = choose_candidate(slot, weight_by_name, feature_names)
        gold_present = any(c["span"] == slot["gold_span"] for c in slot["candidates"])
        best_is_gold = best[1]["span"] == slot["gold_span"]
        metrics["slots"] += 1
        metrics["all_gold_top1"] += int(best_is_gold)
        if slot["historical"]:
            metrics["hist_total"] += 1
            metrics["hist_top1"] += int(best_is_gold)
            gold_scores = [score for score, cand, _ in scores if cand["span"] == slot["gold_span"]]
            if gold_scores:
                gs = gold_scores[0]
                rank = 1 + sum(1 for score, _, _ in scores if score > gs)
                metrics["hist_recall_at5"] += int(rank <= 5)
                metrics["hist_mrr_sum"] += 1.0 / rank
            else:
                rank = None
        else:
            metrics["guard_total"] += 1
            hist_best = best[1]["span"][0] < slot["pred"][0]
            metrics["guard_false_history"] += int(hist_best)
            active_negs = [c for c in slot["candidates"]
                           if c["has_m88"] and c["span"] != slot["gold_span"]]
            if gold_present and active_negs:
                metrics["guard_active_total"] += 1
                metrics["guard_active_false_history"] += int(hist_best)
                metrics["guard_active_gold_top1"] += int(best_is_gold)
    if metrics["hist_total"]:
        metrics["hist_mrr"] = round(metrics["hist_mrr_sum"] / metrics["hist_total"], 6)
    else:
        metrics["hist_mrr"] = 0.0
    del metrics["hist_mrr_sum"]
    return metrics


def family_hash_check(inputs, rows=TRAIN_ROWS):
    owners = {}
    for row in rows:
        for turn in inputs[row]["turns"]:
            digest = hashlib.sha256(turn["text"].encode("utf-8")).hexdigest()
            owners.setdefault(digest, set()).add(row)
    shared = [sorted(v) for v in owners.values() if len(v) > 1]
    return {
        "families": len(rows),
        "family_definition": "one dialogue row per family; exact turn-text hashes",
        "turn_count": sum(len(inputs[r]["turns"]) for r in rows),
        "shared_turn_hash_count": len(shared),
    }


def accept_diagnostic(slots, inputs, devbase, joint, deps, model_data, feature_names):
    model = joint.JointModel(model_data)
    accepted = accepted_gold = top1_gold = 0
    for slot in slots:
        if not slot["historical"]:
            continue
        offset = slot["row"] - TRAIN_ROWS[0]
        turns = inputs[slot["row"]]["turns"]
        causal = joint._causal_base_rows(devbase[offset]["triples"], slot["pred"][0])
        out, info, audit = joint.score_slot(
            turns, causal, list(slot["pred"]), slot["role"], deps, model)
        accepted += int(out is not None)
        accepted_gold += int(out is not None and tuple(out["span"]) == slot["gold_span"])
        top1_gold += int(tuple(audit.get("best_candidate", [])) == slot["gold_span"])
    return {"hist_slots": len([s for s in slots if s["historical"]]),
            "accepted": accepted, "accepted_gold": accepted_gold,
            "best_candidate_gold": top1_gold}


def process_diagnostic(inputs, golds, devbase, joint, deps, model_data):
    """Full joint88 decoding diagnostic; never reads evaluation/blind files."""
    model = joint.JointModel(model_data)
    hist_exact = hist_total = all_exact = all_total = 0
    for offset, row_id in enumerate(TRAIN_ROWS):
        triples, _ = joint.process_dialogue(
            inputs[row_id]["turns"], devbase[offset]["triples"], deps, model)
        output = {(tuple(t["predicate"]), t["role"], tuple(t["span"])) for t in triples}
        for gold in golds[row_id]["triples"]:
            key = (tuple(gold["predicate"]), gold["role"], tuple(gold["span"]))
            all_total += 1
            all_exact += int(key in output)
            if gold["span"][0] < gold["predicate"][0]:
                hist_total += 1
                hist_exact += int(key in output)
    return {"rows": len(TRAIN_ROWS), "hist_total": hist_total, "hist_exact": hist_exact,
            "all_total": all_total, "all_exact": all_exact}


def run_training(args):
    inputs = load_jsonl(args.input)
    golds = load_jsonl(args.gold)
    devbase = load_jsonl(args.base)
    if len(inputs) != 357 or len(golds) != 357:
        raise ValueError(f"expected 357 training rows, got input={len(inputs)} gold={len(golds)}")
    if len(devbase) != len(TRAIN_ROWS):
        raise ValueError(f"expected 23 devbase rows, got {len(devbase)}")
    joint = load_joint_module()
    deps = joint.load_dependencies(ROOT)
    base_data = load_json(args.base_model)
    base_model = joint.JointModel(base_data)
    slots, feature_names = collect_slots(inputs, golds, devbase, joint, deps, base_model)
    pairs = build_pairs(slots, feature_names, args.guard_weight)
    raw_weights = fit_pairwise_logistic(
        pairs["margins"], pairs["diffs"], pairs["weights"], args.l2)
    learned = {
        name: (0.0 if abs(float(value)) < 1e-15 else float(value))
        for name, value in zip(feature_names, raw_weights)
    }
    default_joint = copy.deepcopy(joint.DEFAULT_JOINT["m88_weights"])
    zero_weights = {name: 0.0 for name in feature_names}

    families = sorted({s["row"] for s in slots})
    family_rows = []
    oof_rows = []
    for fam in families:
        train_mask = pairs["rows"] != fam
        fold_weights = fit_pairwise_logistic(
            pairs["margins"][train_mask], pairs["diffs"][train_mask],
            pairs["weights"][train_mask], args.l2)
        fold_map = {name: float(v) for name, v in zip(feature_names, fold_weights)}
        m = evaluate(fold_map, slots, feature_names, row_filter={fam})
        family_rows.append({"row": fam, **m})
        oof_rows.append(m)

    def aggregate(parts):
        keys = ["slots", "hist_total", "hist_top1", "hist_recall_at5", "guard_total",
                "guard_false_history", "guard_active_total", "guard_active_false_history",
                "guard_active_gold_top1", "all_gold_top1"]
        out = {k: sum(int(p[k]) for p in parts) for k in keys}
        out["hist_mrr"] = round(sum(float(p["hist_mrr"]) * int(p["hist_total"]) for p in parts)
                                / max(1, out["hist_total"]), 6)
        return out

    learned_full = evaluate(learned, slots, feature_names)
    default_full = evaluate(default_joint, slots, feature_names)
    zero_full = evaluate(zero_weights, slots, feature_names)

    # Check that the learned weights actually alter the candidate ranking.
    changed_slots = 0
    changed_hist = 0
    for slot in slots:
        b_learned, _ = choose_candidate(slot, learned, feature_names)
        b_zero, _ = choose_candidate(slot, zero_weights, feature_names)
        changed = b_learned[1]["span"] != b_zero[1]["span"]
        changed_slots += int(changed)
        changed_hist += int(changed and slot["historical"])

    model_data = copy.deepcopy(base_data)
    joint_section = copy.deepcopy(model_data.get("joint", {}))
    joint_section["m88_fallback_weight"] = 0.0
    joint_section["m88_bias"] = 0.0
    joint_section["m88_weights"] = {name: learned[name] for name in feature_names}
    model_data["joint"] = joint_section

    coverage = {"gold_triples": len(slots), "historical_slots": sum(s["historical"] for s in slots)}
    base_hist = aug_hist = 0
    hist_upstream_predicate = 0
    upstream_by_row = {
        row_id: {tuple(t["predicate"]) for t in devbase[offset]["triples"]}
        for offset, row_id in enumerate(TRAIN_ROWS)
    }
    for slot in slots:
        if not slot["historical"]:
            continue
        hist_upstream_predicate += int(slot["pred"] in upstream_by_row[slot["row"]])
        base_hist += int(any(c["span"] == slot["gold_span"] and not c["has_m88"]
                             for c in slot["candidates"]))
        aug_hist += int(any(c["span"] == slot["gold_span"] for c in slot["candidates"]))
    coverage["historical_exact_in_pool_base_derived"] = base_hist
    coverage["historical_exact_in_pool_augmented"] = aug_hist
    coverage["historical_predicates_present_upstream"] = hist_upstream_predicate
    coverage["historical_predicates_missing_upstream"] = coverage["historical_slots"] - hist_upstream_predicate

    diagnostics = {
        "schema": "heart.fit88.diagnostics.v1",
        "training_rows": [TRAIN_ROWS[0], TRAIN_ROWS[-1]],
        "families": family_hash_check(inputs),
        "hyperparameters": {"l2": args.l2, "guard_slot_weight": args.guard_weight,
                            "optimizer": "newton_pairwise_logistic", "max_iterations": 50},
        "features": feature_names,
        "coverage": coverage,
        "pairs": pairs["counts"],
        "baseline_zero_m88": zero_full,
        "baseline_default_joint_prior": default_full,
        "learned_in_sample": learned_full,
        "family_holdout_learned": aggregate(oof_rows),
        "family_holdout_rows": family_rows,
        "feature_effect": {"weights_nonzero": sum(abs(v) > 1e-12 for v in learned.values()),
                           "top1_changed_vs_zero": changed_slots,
                           "historical_top1_changed_vs_zero": changed_hist},
        "joint88_accept_head_on_training_fold": {
            "default_prior": accept_diagnostic(slots, inputs, devbase, joint, deps, base_data, feature_names),
            "learned": accept_diagnostic(slots, inputs, devbase, joint, deps, model_data, feature_names),
        },
        "joint88_process_on_training_fold": {
            "default_prior": process_diagnostic(inputs, golds, devbase, joint, deps, base_data),
            "learned": process_diagnostic(inputs, golds, devbase, joint, deps, model_data),
        },
        "interface_limits": [
            "joint88 applies m88_bias to every candidate, so it cancels within a slot; kept at 0",
            "joint88 clamps total m88 bonus to [-6, 6]",
            "4/25 historical gold spans are already link87 base candidates without m88 features and cannot be rereanked by these weights",
            "the frozen S87 accept head still gates emitted triples; better m88 ranking can be rejected or accepted with a different span",
            "joint88 only scores predicates emitted upstream or recovered by its predicate head; m88 weights cannot create missing event87 predicate frames",
            "linear m88 features show a recall/guard tradeoff in leave-one-family-out diagnostics",
        ],
    }
    return model_data, diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "tmp/split/input.jsonl")
    parser.add_argument("--gold", type=Path, default=ROOT / "tmp/split/gold.jsonl")
    parser.add_argument("--base", type=Path, default=ROOT / "tmp/devbase88.jsonl")
    parser.add_argument("--base-model", type=Path, default=ROOT / "delivery87/expanded.json")
    parser.add_argument("--model-out", type=Path, default=HERE / "model.json")
    parser.add_argument("--diagnostics-out", type=Path, default=HERE / "diagnostics.json")
    parser.add_argument("--l2", type=float, default=DEFAULT_L2)
    parser.add_argument("--guard-weight", type=float, default=DEFAULT_GUARD_WEIGHT)
    args = parser.parse_args(argv)
    if not math.isfinite(args.l2) or args.l2 <= 0.0:
        parser.error("--l2 must be a finite positive number")
    if not math.isfinite(args.guard_weight) or args.guard_weight < 0.0:
        parser.error("--guard-weight must be finite and nonnegative")
    model_data, diagnostics = run_training(args)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.diagnostics_out.parent.mkdir(parents=True, exist_ok=True)
    args.model_out.write_text(json.dumps(model_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.diagnostics_out.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "model": str(args.model_out), "diagnostics": str(args.diagnostics_out),
        "features": len(diagnostics["features"]),
        "pairs": diagnostics["pairs"],
        "learned_in_sample": diagnostics["learned_in_sample"],
        "family_holdout_learned": diagnostics["family_holdout_learned"],
        "feature_effect": diagnostics["feature_effect"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
