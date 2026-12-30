"""Independent ablation diagnostics for causal86 on V70 talkDev (development only).

This script reads talkDev gold to compute diagnostic metrics only; it does not
train, tune or write weights.  The frozen model.json is used unchanged.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
S86 = HERE.parent
WORK = S86.parent
DEV = HERE / "dev"
TALKDEV = WORK / "HEART-R7-V70-check-52288557" / "v70" / "talkDev"
sys.path.insert(0, str(HERE))

from causal_core import build_candidates, featurize_accept, featurize_link  # noqa: E402
from rerank import Model, linear_score, predict_dialogue, sigmoid  # noqa: E402


def load_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def triple_set(row):
    return {(tuple(t["predicate"]), t["role"], tuple(t["span"])) for t in row["triples"]}


def apply_variant(turns, base_triples, model, mode):
    if mode == "full":
        triples, _st = predict_dialogue(turns, base_triples, model)
        return triples
    kept = {}
    for triple in base_triples:
        items = build_candidates(turns, base_triples, triple)
        if mode == "reject_only":
            items = [it for it in items if it["cand"].get("is_base", 0.0)]
        elif mode == "no_history":
            items = [it for it in items if not it["cand"].get("is_history", 0.0)]
        if not items:
            continue
        scored = []
        for it in items:
            li = featurize_link(it)
            lg = model.link_bias + linear_score(model.link_weights, model.link_features, li)
            scored.append({"cand": it["cand"], "logit": lg, "prob": sigmoid(lg)})
        bi = max(range(len(scored)), key=lambda i: (scored[i]["logit"], scored[i]["cand"].get("is_base", 0.0), len(scored[i]["cand"]["span"]), -i))
        best = scored[bi]
        if mode != "link_only":
            af = featurize_accept(items[bi]["ctx"], scored, bi)
            al = model.accept_bias + linear_score(model.accept_weights, model.accept_features, af)
            if sigmoid(al) < model.accept_threshold:
                continue
        span = list(best["cand"]["span"])
        conf = float(triple.get("confidence", 0.5))
        if span != triple["span"]:
            conf *= max(0.35, float(best["prob"]))
        out = {"predicate": list(triple["predicate"]), "role": triple["role"], "span": span,
               "confidence": round(max(0.0, min(1.0, conf)), 6)}
        key = (tuple(out["predicate"]), out["role"], tuple(out["span"]))
        if key not in kept or out["confidence"] > kept[key]["confidence"]:
            kept[key] = out
    return sorted(kept.values(), key=lambda t: (t["predicate"][0], t["predicate"][1], t["predicate"][2], 0 if t["role"] == "actor" else 1, t["span"][0], t["span"][1], t["span"][2]))


def score_outputs(preds, gold):
    tp = fp = fn = 0
    per = defaultdict(lambda: [0, 0, 0])
    hist_total = hist_hit = 0
    for pred, g in zip(preds, gold):
        P, G = triple_set(pred), triple_set(g)
        tp += len(P & G)
        fp += len(P - G)
        fn += len(G - P)
        sc = g["scenario"]
        per[sc][0] += len(P & G)
        per[sc][1] += len(P - G)
        per[sc][2] += len(G - P)
        for p, role, span in G:
            if span[0] < p[0]:
                hist_total += 1
                if (p, role, span) in P:
                    hist_hit += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 6), "recall": round(recall, 6), "micro_f1": round(f1, 6),
        "historical_gold_hits": [hist_hit, hist_total],
        "by_scenario": {
            k: {"tp": v[0], "fp": v[1], "fn": v[2],
                "micro_f1": round(2 * v[0] / (2 * v[0] + v[1] + v[2]), 6) if 2 * v[0] + v[1] + v[2] else 0.0}
            for k, v in sorted(per.items())
        },
    }


def main():
    model = Model.load(HERE / "model.json")
    inp = load_jsonl(DEV / "talkDev.input.jsonl")
    base = load_jsonl(DEV / "base_talkDev.jsonl")
    gold = load_jsonl(TALKDEV / "gold.jsonl")
    turns_list = [r["turns"] for r in inp]
    variants = {}
    variants["upstream_base"] = base
    for mode in ("reject_only", "link_only", "no_history", "full"):
        rows = []
        for turns, b in zip(turns_list, base):
            triples = apply_variant(turns, b["triples"], model, mode)
            rows.append({"triples": triples})
        variants[mode] = rows
    # timing full rerank on frozen model
    t0 = time.perf_counter()
    for _ in range(5):
        for turns, b in zip(turns_list, base):
            predict_dialogue(turns, b["triples"], model)
    elapsed = time.perf_counter() - t0
    per_dialogue_ms = elapsed / (5 * len(turns_list)) * 1000.0
    slots = sum(len(b["triples"]) for b in base)
    per_slot_us = elapsed / (5 * slots) * 1_000_000.0
    # compare full to saved CLI output when present
    cli_match = None
    cli_path = DEV / "out_talkDev.jsonl"
    if cli_path.is_file():
        cli_match = [triple_set(r) for r in load_jsonl(cli_path)] == [triple_set(r) for r in variants["full"]]
    report = {
        "scope": "V70 talkDev development diagnostic only; not blind/acceptance; no tuning",
        "dialogues": len(turns_list), "base_slots": slots,
        "model_sha256": __import__("hashlib").sha256((HERE / "model.json").read_bytes()).hexdigest(),
        "variants": {k: score_outputs(v, gold) for k, v in variants.items()},
        "summary_counts": {
            k: {"triples": sum(len(r["triples"]) for r in v),
                "changed_vs_base": sum(1 for a, b in zip(base, v) if triple_set(a) != triple_set(b))}
            for k, v in variants.items()},
        "timing": {"repeat": 5, "mean_ms_per_dialogue": round(per_dialogue_ms, 4),
                   "mean_us_per_base_slot": round(per_slot_us, 3)},
        "full_matches_cli_output": cli_match,
    }
    (HERE / "ablation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {"micro_f1": report["variants"][k]["micro_f1"], "tp": report["variants"][k]["tp"],
                          "fp": report["variants"][k]["fp"], "fn": report["variants"][k]["fn"],
                          "historical_gold_hits": report["variants"][k]["historical_gold_hits"]}
                      for k in report["variants"]}, ensure_ascii=False, indent=2))
    print("counts", json.dumps(report["summary_counts"], ensure_ascii=False))
    print("timing", json.dumps(report["timing"], ensure_ascii=False), "cli_match", cli_match)


if __name__ == "__main__":
    main()
