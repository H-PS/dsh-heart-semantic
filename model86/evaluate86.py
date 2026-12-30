"""Development-only diagnostic on V70 talkDev (allowed local dev set).

Compares the frozen S84 current-turn top_keep baseline against model86 through
its real CLI entry point. Never reads blind/independent86/private data and is
not used to fit model86 weights or choose its threshold.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
TALK_DEV = V66 / "v70" / "talkDev"
sys.path[:0] = [str(HERE), str(ROOT / "lab85"), str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import predict85 as P  # noqa: E402


def row_triples(pred):
    return {(tuple(x["predicate"]), x["role"], tuple(x["span"]))
            for x in pred["triples"]}


def counts(gold_rows, preds):
    tp = fp = fn = 0
    pred_tp = pred_fp = pred_fn = 0
    no_event_rows = no_event_fp = 0
    event_rows = event_hit = 0
    hist_total = hist_tp = 0
    for gold, pred in zip(gold_rows, preds, strict=True):
        truth = row_triples(gold)
        got = row_triples(pred)
        tp += len(truth & got)
        fp += len(got - truth)
        fn += len(truth - got)
        truth_pred = {x[0] for x in truth}
        got_pred = {x[0] for x in got}
        pred_tp += len(truth_pred & got_pred)
        pred_fp += len(got_pred - truth_pred)
        pred_fn += len(truth_pred - got_pred)
        if not truth:
            no_event_rows += 1
            no_event_fp += len(got)
        else:
            event_rows += 1
            event_hit += int(bool(truth_pred & got_pred))
        for tri in truth:
            if tri[2][0] != tri[0][0]:
                hist_total += 1
                hist_tp += int(tri in got)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    pp = pred_tp / max(1, pred_tp + pred_fp)
    pr = pred_tp / max(1, pred_tp + pred_fn)
    pf1 = 2 * pred_tp / max(1, 2 * pred_tp + pred_fp + pred_fn)
    return {
        "triples": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 6), "recall": round(recall, 6),
        "micro_f1": round(f1, 6),
        "predicate": {"tp": pred_tp, "fp": pred_fp, "fn": pred_fn,
                      "precision": round(pp, 6), "recall": round(pr, 6),
                      "micro_f1": round(pf1, 6)},
        "event_dialogues": event_rows, "event_dialogues_detected": event_hit,
        "no_event_dialogues": no_event_rows,
        "no_event_false_triples": no_event_fp,
        "history_gold": hist_total, "history_tp": hist_tp,
    }


def main() -> None:
    rows = [json.loads(l) for l in (TALK_DEV / "input.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gold = [json.loads(l) for l in (TALK_DEV / "gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    model = P.load_frozen_model()
    store = P.FeatureStore()
    baseline = [P.predict_dialogue(r["turns"], store, model, threshold=0.5,
                                   max_frames=1, use_binder=False) for r in rows]
    tmp = HERE / "tmp" / "dev-talkDev"
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / "model86.output.jsonl"
    if out.exists():
        out.unlink()
    env = os.environ.copy()
    env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "QQ_BRIDGE_TEST_LIVE": "0"})
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(HERE / "predict.py"),
         "--input", str(TALK_DEV / "input.jsonl"), "--output", str(out)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("model86 predict failed: " + proc.stderr[-500:])
    preds = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(preds) != len(rows):
        raise ValueError("output row count mismatch")
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    by_scenario = defaultdict(lambda: {"gold": [], "base": [], "m86": []})
    for g, b, m in zip(gold, baseline, preds, strict=True):
        s = g["scenario"]
        by_scenario[s]["gold"].append(g)
        by_scenario[s]["base"].append(b)
        by_scenario[s]["m86"].append(m)
    scenario_report = {}
    for s, pack in sorted(by_scenario.items()):
        scenario_report[s] = {
            "dialogues": len(pack["gold"]),
            "baseline": counts(pack["gold"], pack["base"]),
            "model86": counts(pack["gold"], pack["m86"]),
        }
    report = {
        "scope": "V70 talkDev development diagnostic only; NOT independent/blind acceptance; includes 6 historical triples current-turn model cannot bind",
        "model86_config": config,
        "baseline_s84_current_turn": counts(gold, baseline),
        "model86_current_turn": counts(gold, preds),
        "delta_micro_f1": round(counts(gold, preds)["micro_f1"] - counts(gold, baseline)["micro_f1"], 6),
        "by_scenario": scenario_report,
    }
    (HERE / "dev_talkDev_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"scope": report["scope"],
                      "threshold": config["threshold"], "max_frames": config["max_frames"],
                      "baseline": report["baseline_s84_current_turn"],
                      "model86": report["model86_current_turn"],
                      "delta_micro_f1": report["delta_micro_f1"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
