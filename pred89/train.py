"""Train pred89 span and turn-gate models from the 357-row training split.

Run:
  python -B -X utf8 pred89/train.py

Outputs pred89/model.json and pred89/diagnostics.json only. No dialogue text
is written to either artifact. Family holdout uses connected components of
exact SHA-256 turn-text hashes so paraphrases sharing a turn stay together.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pred89 import features as F  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def family_roots(rows: list[dict]) -> tuple[list[str], int]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    row_hashes: list[list[str]] = []
    for row in rows:
        hs = sorted({hashlib.sha256(t.get("text", "").encode("utf-8")).hexdigest()
                     for t in row.get("turns", [])})
        if not hs:
            hs = [hashlib.sha256(b"__empty_row__").hexdigest()]
        for h in hs:
            find(h)
        for h in hs[1:]:
            union(hs[0], h)
        row_hashes.append(hs)
    roots = [find(hs[0]) for hs in row_hashes]
    return roots, len({find(h) for hs in row_hashes for h in hs})


def fold_of(root: str, folds: int = 5) -> int:
    return int(hashlib.sha256(root.encode("utf-8")).hexdigest()[:8], 16) % folds


def build_dataset(rows: list[dict], gold: list[dict], max_len: int = 6):
    roots, n_families = family_roots(rows)
    X: list[list[float]] = []
    y: list[float] = []
    gate_X: list[list[float]] = []
    gate_y: list[float] = []
    groups: list[dict] = []
    total_turns = 0
    empty_turns = 0
    multi_event_turns = 0
    gold_slots = 0
    pool_hits = 0
    cand_spans: list[tuple] = []

    for ri, (row, g) in enumerate(zip(rows, gold, strict=True)):
        turns = row.get("turns", [])
        by_turn: dict[int, set[tuple]] = defaultdict(set)
        for t in g.get("triples", []):
            p = t.get("predicate")
            if isinstance(p, (list, tuple)) and len(p) == 3:
                by_turn[int(p[0])].add((int(p[0]), int(p[1]), int(p[2])))
        fold = fold_of(roots[ri])
        for ti, turn in enumerate(turns):
            total_turns += 1
            prefix = turns[:ti + 1]
            text = turn.get("text", "")
            prev_text = turns[ti - 1].get("text", "") if ti > 0 else ""
            gold_set = by_turn.get(ti, set())
            ng = len(gold_set)
            if ng == 0:
                empty_turns += 1
            if ng >= 2:
                multi_event_turns += 1
            gold_slots += ng
            gate_X.append(F.gate_features(prefix, ti))
            gate_y.append(1.0 if ng else 0.0)
            rec = F.recovery_meta(prefix, ti)
            cps = F.clauses(text)
            offs = F.u16_offsets(text)
            start_idx = len(X)
            pool = F.candidate_pool(text, max_len)
            for a, b in pool:
                span = (ti, offs[a], offs[b])
                cand_spans.append(span)
                X.append(F.span_features(text, a, b, cps, ti, prev_text, rec.get((a, b))))
                label = 1.0 if span in gold_set else 0.0
                y.append(label)
                if label:
                    pool_hits += 1
            end_idx = len(X)
            groups.append({
                "start": start_idx, "end": end_idx, "gold": sorted(gold_set),
                "fold": fold, "empty": ng == 0, "multi": ng >= 2, "n_gold": ng,
            })
    return {
        "X": np.asarray(X, dtype=np.float64),
        "y": np.asarray(y, dtype=np.float64),
        "gate_X": np.asarray(gate_X, dtype=np.float64),
        "gate_y": np.asarray(gate_y, dtype=np.float64),
        "groups": groups,
        "cand_spans": cand_spans,
        "fold_of_turn": [g["fold"] for g in groups],
        "dataset": {
            "rows": len(rows),
            "turns": total_turns,
            "gold_predicate_slots": gold_slots,
            "empty_turns": empty_turns,
            "multi_event_turns": multi_event_turns,
        },
        "pool_hits": pool_hits,
        "n_families": n_families,
        "total_candidates": len(X),
    }


def fit_logreg(X: np.ndarray, y: np.ndarray, l2: float = 1.0, max_iter: int = 30, tol: float = 1e-6):
    mean = X[:, 1:].mean(axis=0)
    scale = X[:, 1:].std(axis=0)
    scale[scale < 1e-8] = 1.0
    Z = np.column_stack([np.ones(len(X), dtype=np.float64), (X[:, 1:] - mean) / scale])
    d = Z.shape[1]
    reg = np.full(d, float(l2), dtype=np.float64)
    reg[0] = 0.0
    w = np.zeros(d, dtype=np.float64)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        z = np.clip(Z @ w, -60.0, 60.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Z.T @ (p - y) + reg * w
        W = np.maximum(p * (1.0 - p), 1e-6)
        H = (Z * W[:, None]).T @ Z + np.diag(reg + 1e-9)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        w -= step
        if float(np.max(np.abs(step))) < tol:
            break
    return w, mean, scale, iters


def predict_proba(X: np.ndarray, w: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    z = w[0] + ((X[:, 1:] - mean) / scale) @ w[1:]
    z = np.clip(z, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def evaluate(probs: np.ndarray, cand_spans: list[tuple], groups: list[dict], threshold: float) -> dict:
    top_hits = {k: 0 for k in (1, 5, 10, 24)}
    selected = tp = 0
    empty_fp_turns = 0
    empty_fp_cands = 0
    multi_any = multi_all = 0
    multi_slots = multi_slots_hit = 0
    for g in groups:
        s, e = g["start"], g["end"]
        gold = set(g["gold"])
        local = list(range(s, e))
        local.sort(key=lambda i: (-float(probs[i]), i))
        for k in top_hits:
            top = {cand_spans[i] for i in local[:k]}
            top_hits[k] += len(gold & top)
        sel = [i for i in range(s, e) if float(probs[i]) >= threshold]
        sel_spans = {cand_spans[i] for i in sel}
        hit = len(gold & sel_spans)
        selected += len(sel)
        tp += hit
        if g["empty"]:
            if sel:
                empty_fp_turns += 1
                empty_fp_cands += len(sel)
        if g["multi"]:
            multi_slots += len(gold)
            multi_slots_hit += hit
            if hit:
                multi_any += 1
            if hit == len(gold):
                multi_all += 1
    precision = tp / selected if selected else 0.0
    recall = tp / max(1, sum(g["n_gold"] for g in groups))
    return {
        "top1_hits": top_hits[1],
        "top5_hits": top_hits[5],
        "top10_hits": top_hits[10],
        "top24_hits": top_hits[24],
        "threshold": round(float(threshold), 6),
        "selected_candidates": selected,
        "true_positive": tp,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(2 * precision * recall / (precision + recall), 6) if precision + recall else 0.0,
        "empty_turn_false_positive_turns": empty_fp_turns,
        "empty_turn_candidates_selected": empty_fp_cands,
        "multi_event_slots": multi_slots,
        "multi_event_slots_hit": multi_slots_hit,
        "multi_event_any_hit_turns": multi_any,
        "multi_event_all_hit_turns": multi_all,
    }


def choose_threshold(probs: np.ndarray, cand_spans: list[tuple], groups: list[dict]) -> float:
    best_thr = 0.5
    best_key = (-1.0, -1.0)
    for thr in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7]:
        m = evaluate(probs, cand_spans, groups, thr)
        key = (m["f1"], m["precision"])
        if key > best_key:
            best_key = key
            best_thr = thr
    return best_thr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=ROOT / "tmp/split/input.jsonl")
    ap.add_argument("--gold", type=Path, default=ROOT / "tmp/split/gold.jsonl")
    ap.add_argument("--output-dir", type=Path, default=HERE)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=6)
    args = ap.parse_args()
    rows = load_jsonl(args.input)
    gold = load_jsonl(args.gold)
    if len(rows) != len(gold):
        raise ValueError("input and gold row counts differ")
    ds = build_dataset(rows, gold, args.max_len)
    X, y = ds["X"], ds["y"]
    gX, gy = ds["gate_X"], ds["gate_y"]
    folds = 5
    fold_of_turn = ds["fold_of_turn"]

    oof_span = np.zeros(len(y), dtype=np.float64)
    oof_gate = np.zeros(len(gy), dtype=np.float64)
    for k in range(folds):
        train_cand = np.array([g["fold"] != k for g in ds["groups"] for _ in range(g["end"] - g["start"])])
        train_turn = np.array([f != k for f in fold_of_turn])
        w, mean, scale, _ = fit_logreg(X[train_cand], y[train_cand], l2=args.l2)
        gw, gmean, gscale, _ = fit_logreg(gX[train_turn], gy[train_turn], l2=args.l2)
        held_cand = ~train_cand
        if int(held_cand.sum()):
            oof_span[held_cand] = predict_proba(X[held_cand], w, mean, scale)
        held_turn = ~train_turn
        if int(held_turn.sum()):
            oof_gate[held_turn] = predict_proba(gX[held_turn], gw, gmean, gscale)
    for ti, g in enumerate(ds["groups"]):
        oof_span[g["start"]:g["end"]] *= oof_gate[ti]

    threshold = choose_threshold(oof_span, ds["cand_spans"], ds["groups"])
    holdout = evaluate(oof_span, ds["cand_spans"], ds["groups"], threshold)

    w, mean, scale, iters = fit_logreg(X, y, l2=args.l2)
    gw, gmean, gscale, giters = fit_logreg(gX, gy, l2=args.l2)
    model = {
        "version": "pred89.v1",
        "feature_names": F.FEATURES,
        "weights": [float(v) for v in w],
        "mean": [float(v) for v in mean],
        "scale": [float(v) for v in scale],
        "gate_feature_names": F.GATE_FEATURES,
        "gate_weights": [float(v) for v in gw],
        "gate_mean": [float(v) for v in gmean],
        "gate_scale": [float(v) for v in gscale],
        "max_candidates": 24,
        "max_span_len": int(args.max_len),
        "threshold": float(threshold),
        "combine": "span_times_gate",
        "l2": float(args.l2),
    }
    total = ds["total_candidates"]
    dataset = dict(ds["dataset"])
    dataset["gold_predicate_slots"] = int(dataset["gold_predicate_slots"])
    diagnostics = {
        "version": "pred89.v1",
        "dataset": dataset,
        "candidate_pool": {
            "max_span_len": int(args.max_len),
            "total_candidates": total,
            "avg_candidates_per_turn": round(total / max(1, dataset["turns"]), 4),
            "gold_pool_hits": int(ds["pool_hits"]),
            "gold_predicate_slots": int(dataset["gold_predicate_slots"]),
        },
        "families": {"count": int(ds["n_families"]), "folds": folds},
        "family_holdout": holdout,
        "full_fit": {
            "l2": float(args.l2), "iterations": iters, "gate_iterations": giters,
            "threshold": float(threshold), "train_candidates": total,
        },
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(diagnostics["family_holdout"], ensure_ascii=False))


if __name__ == "__main__":
    main()
