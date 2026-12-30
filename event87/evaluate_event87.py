"""Development-only V70 talkDev diagnostic + coverage/ranking/rejection decomposition."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
TALK_DEV = V66 / "v70" / "talkDev"
sys.path[:0] = [str(HERE), str(ROOT / "strict86"), str(ROOT / "model86"),
                str(ROOT / "lab85"), str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import predict as E  # noqa: E402
import predict85 as P  # noqa: E402
import features as F  # noqa: E402
import net  # noqa: E402
from proposal import propose_wide, BUDGET, BOUNDARY_K, SPAN_K  # noqa: E402
from neural import tag75  # noqa: E402


def row_triples(pred):
    return {(tuple(x["predicate"]), x["role"], tuple(x["span"])) for x in pred["triples"]}


def counts(gold_rows, preds):
    tp = fp = fn = ptp = pfp = pfn = 0
    ne_rows = ne_fp = ev_rows = ev_hit = 0
    by_scene = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for gold, pred in zip(gold_rows, preds, strict=True):
        truth, got = row_triples(gold), row_triples(pred)
        a, b, c = len(truth & got), len(got - truth), len(truth - got)
        tp += a; fp += b; fn += c
        s = by_scene[gold.get("scenario", "unknown")]
        s["tp"] += a; s["fp"] += b; s["fn"] += c
        gp, pp = {x[0] for x in truth}, {x[0] for x in got}
        ptp += len(gp & pp); pfp += len(pp - gp); pfn += len(gp - pp)
        if not truth:
            ne_rows += 1; ne_fp += len(got)
        else:
            ev_rows += 1; ev_hit += int(bool(gp & pp))
    def f1(a, b, c):
        p = a / max(1, a + b); r = a / max(1, a + c)
        return round(2 * a / max(1, 2 * a + b + c), 6), round(p, 6), round(r, 6)
    role_f1, role_p, role_r = f1(tp, fp, fn)
    pred_f1, pred_p, pred_r = f1(ptp, pfp, pfn)
    scene_out = {k: {"f1": round(2 * v["tp"] / max(1, 2 * v["tp"] + v["fp"] + v["fn"]), 6), **v}
                 for k, v in sorted(by_scene.items())}
    return {
        "triples": tp + fp, "tp": tp, "fp": fp, "fn": fn,
        "precision": role_p, "recall": role_r, "micro_f1": role_f1,
        "predicate": {"tp": ptp, "fp": pfp, "fn": pfn, "micro_f1": pred_f1,
                      "precision": pred_p, "recall": pred_r},
        "event_dialogues": ev_rows, "event_dialogues_detected": ev_hit,
        "no_event_dialogues": ne_rows, "no_event_false_triples": ne_fp,
        "by_scenario": scene_out,
    }


def gold_frames(gold_row):
    by = defaultdict(lambda: {"actor": [], "theme": []})
    for tri in gold_row["triples"]:
        p = tuple(tri["predicate"])
        if tri["span"][0] == p[0] and tri["role"] in ("actor", "theme"):
            by[p][tri["role"]].append(tuple(tri["span"]))
    frames = set()
    for p, v in by.items():
        for a in v["actor"]:
            for t in v["theme"]:
                frames.add((p, a, t))
    return frames


def decomposition(rows, gold, event_config, params, mean, std, proj, tagger, store):
    total = reachable = rank1 = rank3 = rank10 = 0
    ranks = []
    per_dialogue_events = []
    for di, (row, grow) in enumerate(zip(rows, gold, strict=True)):
        all_cands = []
        for ti, turn in enumerate(row["turns"]):
            text = turn["text"]
            feat = store.get(text)
            prob = tag75.predict(tagger, feat)
            opts = [tuple(tuple(int(x) for x in s) for s in o)
                    for o in propose_wide(text, prob, BUDGET, BOUNDARY_K, SPAN_K)]
            X, kept = F.extract_features(text, prob, feat, opts, proj)
            scores = net.predict_proba(X, params, mean, std)
            scored = sorted(((float(scores[j]), kept[j]) for j in range(len(kept))),
                            key=lambda z: (-z[0], z[1]))
            all_cands.append(scored)
        for (p, a, t) in gold_frames(grow):
            total += 1
            cand = all_cands[p[0]]
            opt = (p[1:], a[1:], t[1:])
            rank = next((i + 1 for i, (_s, o) in enumerate(cand) if o == opt), None)
            if rank is not None:
                reachable += 1; ranks.append(rank)
                if rank <= 1: rank1 += 1
                if rank <= 3: rank3 += 1
                if rank <= 10: rank10 += 1
        per_dialogue_events.append((sum(len(c) > 0 for c in all_cands), len(grow["triples"])))
    return {
        "gold_full_current_turn_frames": total,
        "wide_candidate_reachable": reachable,
        "coverage_rate": round(reachable / max(1, total), 6),
        "gold_frame_rank_top1": rank1, "gold_frame_rank_top3": rank3,
        "gold_frame_rank_top10": rank10,
        "reachable_rank_median": float(sorted(ranks)[len(ranks) // 2]) if ranks else None,
        "reachable_rank_max": max(ranks) if ranks else None,
    }


def main() -> None:
    rows = [json.loads(l) for l in (TALK_DEV / "input.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gold = [json.loads(l) for l in (TALK_DEV / "gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    model = P.load_frozen_model()
    store = P.FeatureStore()
    baseline = [P.predict_dialogue(r["turns"], store, model, threshold=0.5, max_frames=1, use_binder=False) for r in rows]
    # Trained event87 regression candidate (in-process; same wide proposal).
    # Frozen strict86 weights + wide proposal are also evaluated in-process.
    sconf, sparams, smean, sstd, sproj = E.load_bundle(ROOT / "strict86")
    rollback = [E.predict_dialogue(r["turns"], store, model, sconf, sparams, smean, sstd, sproj) for r in rows]
    tconf, tparams, tmean, tstd, tproj = E.load_bundle(HERE)
    trained = [E.predict_dialogue(r["turns"], store, model, tconf, tparams, tmean, tstd, tproj) for r in rows]
    # Actual CLI for the serving bundle (best development operating point).
    tmp = ROOT / "tmp" / "event87" / "dev-talkDev"
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / "event87.output.jsonl"
    side = tmp / "event87.sidecar.jsonl"
    for p in (out, side):
        if p.exists():
            p.unlink()
    env = os.environ.copy()
    env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "QQ_BRIDGE_TEST_LIVE": "0", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(HERE / "predict.py"),
         "--input", str(TALK_DEV / "input.jsonl"), "--output", str(out),
         "--sidecar", str(side)],
        cwd=str(ROOT), env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError("event87 predict failed: " + proc.stderr[-800:])
    preds = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(preds) != len(rows):
        raise ValueError("output row count mismatch")
    econf, eparams, emean, estd, eproj = E.load_bundle()
    decomp = decomposition(rows, gold, econf, eparams, emean, estd, eproj, model, store)
    report = {
        "scope": "V70 talkDev development diagnostic only; not blind/independent; 6 historical gold triples current-turn cannot bind",
        "event87_config": econf,
        "baseline_s84_current_turn": counts(gold, baseline),
        "trained_event87_weights_wide_regression": counts(gold, trained),
        "serving_rollback_strict86_weights_on_wide_candidates": counts(gold, preds),
        "coverage_ranking_rejection_decomposition": decomp,
        "sidecar_rows": len(side.read_text(encoding="utf-8").splitlines()),
    }
    (HERE / "dev_talkDev_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "baseline": {k: report["baseline_s84_current_turn"][k] for k in ("tp", "fp", "fn", "micro_f1", "no_event_false_triples")},
        "trained_event87_regression": {k: report["trained_event87_weights_wide_regression"][k] for k in ("tp", "fp", "fn", "micro_f1", "no_event_false_triples")},
        "serving_rollback_wide": {k: report["serving_rollback_strict86_weights_on_wide_candidates"][k] for k in ("tp", "fp", "fn", "precision", "recall", "micro_f1", "predicate", "no_event_false_triples", "event_dialogues_detected")},
        "decomp": decomp}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
