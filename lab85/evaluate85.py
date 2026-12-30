"""Reproduce S84 talkDev baseline and the S85 causal policy numbers.

Development diagnostics only (V70 talkDev, allowed local cache). Never reads
blind data or audit85. Run with parser-venv:
  python -B -X utf8 lab85/evaluate85.py
"""
from __future__ import annotations

import json
from pathlib import Path

import predict85 as P

TALK_DEV = P.V66 / "v70" / "talkDev"


def row_triples(pred: dict):
    return {(tuple(x["predicate"]), x["role"], tuple(x["span"]))
            for x in pred["triples"]}


def counts(gold_rows, preds):
    tp = fp = fn = 0
    hist_total = hist_tp = 0
    empty_rows = empty_fp = 0
    for gold, pred in zip(gold_rows, preds, strict=True):
        truth = row_triples(gold)
        got = row_triples(pred)
        tp += len(truth & got)
        fp += len(got - truth)
        fn += len(truth - got)
        for triple in truth:
            if triple[2][0] != triple[0][0]:
                hist_total += 1
                hist_tp += int(triple in got)
        if not truth:
            empty_rows += 1
            empty_fp += len(got)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return {
        "triples": tp + fp,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "micro_f1": round(f1, 6),
        "history_gold": hist_total,
        "history_tp": hist_tp,
        "no_event_dialogues": empty_rows,
        "no_event_false_triples": empty_fp,
    }


def main() -> None:
    rows = [json.loads(line) for line in
            (TALK_DEV / "input.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    gold = [json.loads(line) for line in
            (TALK_DEV / "gold.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    model = P.load_frozen_model()
    store = P.FeatureStore()
    baseline = [P.predict_dialogue(r["turns"], store, model, threshold=0.5,
                                   max_frames=1, use_binder=False)
                for r in rows]
    binder_single = [P.predict_dialogue(r["turns"], store, model, threshold=0.5,
                                        max_frames=1, use_binder=True)
                     for r in rows]
    policy = [P.predict_dialogue(r["turns"], store, model,
                                 threshold=P.THRESHOLD,
                                 max_frames=P.MAX_FRAMES, use_binder=True)
              for r in rows]
    base_counts = counts(gold, baseline)
    binder_counts = counts(gold, binder_single)
    policy_counts = counts(gold, policy)
    report = json.loads((P.ROOT / "semantic" / "report.json").read_bytes())
    frozen = report["metrics"]["talkDev"]["top_keep"]
    if (base_counts["tp"], base_counts["fp"], base_counts["fn"]) != (
            frozen["tp"], frozen["fp"], frozen["fn"]):
        raise ValueError("baseline no longer reproduces frozen S84 top_keep")
    base_sets = [row_triples(x) for x in baseline]
    policy_sets = [row_triples(x) for x in policy]
    truth_sets = [row_triples(x) for x in gold]
    gained = sum(len((p - b) & t) for b, p, t in zip(base_sets, policy_sets, truth_sets, strict=True))
    lost = sum(len((b - p) & t) for b, p, t in zip(base_sets, policy_sets, truth_sets, strict=True))
    fp_removed = sum(len((b - p) - t) for b, p, t in zip(base_sets, policy_sets, truth_sets, strict=True))
    fp_added = sum(len((p - b) - t) for b, p, t in zip(base_sets, policy_sets, truth_sets, strict=True))
    print(json.dumps({
        "scope": "V70 talkDev only; development diagnostic, not blind/independent",
        "dialogues": len(rows),
        "policy": {"threshold": P.THRESHOLD, "max_frames": P.MAX_FRAMES,
                   "binder": True, "context_turns": P.CONTEXT_TURNS},
        "s84_current_turn_baseline": base_counts,
        "ablation_binder_single_frame": binder_counts,
        "s85_cross_turn_policy": policy_counts,
        "changes_vs_baseline": {"tp_gained": gained, "tp_lost": lost,
                                "fp_removed": fp_removed, "fp_added": fp_added},
        "micro_f1_delta": round(policy_counts["micro_f1"] - base_counts["micro_f1"], 6),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
