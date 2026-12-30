"""Development-only V70 talkDev diagnostic for strict86 (never blind)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
TALK_DEV = V66 / "v70" / "talkDev"
sys.path[:0] = [str(HERE), str(ROOT / "model86"), str(ROOT / "lab85"),
                str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import predict85 as P  # noqa: E402


def row_triples(pred):
    return {(tuple(x["predicate"]), x["role"], tuple(x["span"])) for x in pred["triples"]}


def counts(gold_rows, preds):
    tp = fp = fn = ptp = pfp = pfn = 0
    ne_rows = ne_fp = ev_rows = ev_hit = hist_total = hist_tp = 0
    for gold, pred in zip(gold_rows, preds, strict=True):
        truth, got = row_triples(gold), row_triples(pred)
        tp += len(truth & got); fp += len(got - truth); fn += len(truth - got)
        gp, pp = {x[0] for x in truth}, {x[0] for x in got}
        ptp += len(gp & pp); pfp += len(pp - gp); pfn += len(gp - pp)
        if not truth:
            ne_rows += 1; ne_fp += len(got)
        else:
            ev_rows += 1; ev_hit += int(bool(gp & pp))
        for tri in truth:
            if tri[2][0] != tri[0][0]:
                hist_total += 1; hist_tp += int(tri in got)
    return {
        "triples": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "precision": round(tp / max(1, tp + fp), 6),
        "recall": round(tp / max(1, tp + fn), 6),
        "micro_f1": round(2 * tp / max(1, 2 * tp + fp + fn), 6),
        "predicate": {
            "tp": ptp, "fp": pfp, "fn": pfn,
            "precision": round(ptp / max(1, ptp + pfp), 6),
            "recall": round(ptp / max(1, ptp + pfn), 6),
            "micro_f1": round(2 * ptp / max(1, 2 * ptp + pfp + pfn), 6),
        },
        "event_dialogues": ev_rows, "event_dialogues_detected": ev_hit,
        "no_event_dialogues": ne_rows, "no_event_false_triples": ne_fp,
        "history_gold": hist_total, "history_tp": hist_tp,
    }


def main() -> None:
    rows = [json.loads(l) for l in (TALK_DEV / "input.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gold = [json.loads(l) for l in (TALK_DEV / "gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    model = P.load_frozen_model()
    store = P.FeatureStore()
    baseline = [P.predict_dialogue(r["turns"], store, model, threshold=0.5,
                                   max_frames=1, use_binder=False) for r in rows]
    tmp = ROOT / "tmp" / "strict86" / "dev-talkDev"
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / "strict86.output.jsonl"
    if out.exists():
        out.unlink()
    env = os.environ.copy()
    env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "QQ_BRIDGE_TEST_LIVE": "0", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(HERE / "predict.py"),
         "--input", str(TALK_DEV / "input.jsonl"), "--output", str(out)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError("strict86 predict failed: " + proc.stderr[-800:])
    preds = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(preds) != len(rows):
        raise ValueError("output row count mismatch")
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    base = counts(gold, baseline)
    strict = counts(gold, preds)
    report = {
        "scope": "V70 talkDev development diagnostic only; not independent/blind acceptance; includes 6 historical triples current-turn model cannot bind",
        "threshold_source": config.get("threshold_source"),
        "model86_strict_config": config,
        "baseline_s84_current_turn": base,
        "strict86_current_turn": strict,
        "delta_micro_f1_vs_baseline": round(strict["micro_f1"] - base["micro_f1"], 6),
    }
    (HERE / "dev_talkDev_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"threshold": config["threshold"], "max_frames": config["max_frames"],
                      "baseline": base, "strict86": strict,
                      "delta_micro_f1_vs_baseline": report["delta_micro_f1_vs_baseline"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
