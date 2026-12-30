"""Train the S86 current-turn joint frame scorer on the permitted S84 training fold.

Run with parser-venv from HEART-R7-S86-Local:
  python -B -X utf8 model86/train86.py

Only reads HEART-R7-S84-Local/tmp/s84-semantic-run/{data,encode} training
fold, the frozen S84 semantic weights and the local V75 tagger/proposal code.
No development, blind, private, production or network data is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
S84_RUN = WORK / "HEART-R7-S84-Local" / "tmp" / "s84-semantic-run"
TMP_ROOT = ROOT / "tmp" / "model86-train"

sys.path[:0] = [str(HERE), str(ROOT / "lab85"), str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import features as F  # noqa: E402
import net  # noqa: E402
from spans.pool75 import propose  # noqa: E402
from neural import tag75  # noqa: E402


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def spans_from_labels(y: np.ndarray):
    out = []
    for off in (0, 3, 6):
        active = y[:, off] + y[:, off + 1] + y[:, off + 2] > 0.5
        spans = []
        i, n = 0, len(active)
        while i < n:
            if active[i]:
                j = i
                while j + 1 < n and active[j + 1]:
                    j += 1
                spans.append((i, j + 1))
                i = j + 1
            else:
                i += 1
        out.append(spans)
    return out


def overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def select(options, probs, threshold: float, max_frames: int):
    order = np.argsort(-probs, kind="stable")
    picked, predicates = [], []
    for idx in order:
        if float(probs[idx]) < threshold:
            break
        option = options[int(idx)]
        pred = option[0]
        if any(overlap(pred, old) for old in predicates):
            continue
        picked.append(tuple(option))
        predicates.append(pred)
        if len(picked) >= max_frames:
            break
    return picked


def evaluate_oof(turn_gold, turn_options, turn_slices, oof_probs, threshold, max_frames):
    tp = fp = fn = 0
    ptp = pfp = pfn = 0
    no_event_fp = 0
    event_turns = 0
    event_hit = 0
    no_event_turns = 0
    for gold, options, (lo, hi) in zip(turn_gold, turn_options, turn_slices, strict=True):
        picked = select(options, oof_probs[lo:hi], threshold, max_frames)
        got = set(picked)
        tp += len(got & gold)
        fp += len(got - gold)
        fn += len(gold - got)
        gpred = {g[0] for g in gold}
        ppred = {p[0] for p in got}
        ptp += len(gpred & ppred)
        pfp += len(ppred - gpred)
        pfn += len(gpred - ppred)
        if gold:
            event_turns += 1
            event_hit += int(bool(got & gold))
        else:
            no_event_turns += 1
            if got:
                no_event_fp += len(got)
    frame_f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    pred_f1 = 2 * ptp / max(1, 2 * ptp + pfp + pfn)
    return {
        "threshold": round(float(threshold), 4), "max_frames": int(max_frames),
        "frame_tp": tp, "frame_fp": fp, "frame_fn": fn,
        "frame_precision": round(tp / max(1, tp + fp), 6),
        "frame_recall": round(tp / max(1, tp + fn), 6),
        "frame_f1": round(frame_f1, 6),
        "predicate_tp": ptp, "predicate_fp": pfp, "predicate_fn": pfn,
        "predicate_f1": round(pred_f1, 6),
        "event_turns": event_turns, "event_turns_with_correct_frame": event_hit,
        "no_event_turns": no_event_turns, "no_event_false_frames": no_event_fp,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument("--data-dir", type=Path, default=S84_RUN / "data")
    parser.add_argument("--features-dir", type=Path, default=S84_RUN / "encode")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    data_dir = args.data_dir.resolve()
    feat_dir = args.features_dir.resolve()
    if ROOT.resolve() not in out_dir.parents and out_dir != ROOT.resolve():
        raise ValueError("--out-dir must stay inside HEART-R7-S86-Local")
    if (out_dir / "weights.npz").exists() and not args.force:
        raise FileExistsError("refusing to overwrite existing weights.npz (use --force)")
    for name in ("temp", "home"):
        (TMP_ROOT / name).mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(TMP_ROOT / "temp")
    os.environ["HOME"] = str(TMP_ROOT / "home")
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        os.environ[k] = "1"
    os.environ["QQ_BRIDGE_TEST_LIVE"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

    import predict85 as P  # noqa: E402  frozen S84 loader + UTF-16 helpers

    t0 = time.perf_counter()
    tagger = P.load_frozen_model()
    with np.load(feat_dir / "features.npz", allow_pickle=False) as pack:
        feature_keys = [str(x) for x in pack["keys"].tolist()]
        features = {k: np.array(pack[f"f_{k}"], dtype=np.float32, copy=True) for k in feature_keys}
    with np.load(data_dir / "texts.npz", allow_pickle=False) as pack:
        texts = {str(k): str(v) for k, v in zip(pack["keys"].tolist(), pack["texts"].tolist())}
    with np.load(data_dir / "train.npz", allow_pickle=False) as pack:
        keys = [str(x) for x in pack["keys"].tolist()]
        lengths = np.array(pack["lengths"], dtype=np.int64)
        labels = np.array(pack["labels"], dtype=np.float32)
    for k, feat in features.items():
        if feat.ndim != 2 or feat.shape[1] != 256 or not np.isfinite(feat).all():
            raise ValueError("invalid encoder feature: " + k)

    proj = F.make_projections()
    prob_cache: dict[str, np.ndarray] = {}
    turn_gold, turn_options, turn_kind, X_rows, y_rows = [], [], [], [], []
    skipped_partial = 0
    skipped_other = 0
    gold_frames_total = 0
    for row_i, key in enumerate(keys):
        text = texts[key]
        n = int(lengths[row_i])
        if len(text) != n:
            raise ValueError("train text length mismatch")
        spans = spans_from_labels(labels[row_i, :n])
        n0, n1, n2 = len(spans[0]), len(spans[1]), len(spans[2])
        if n0 > 0 and (n1 == 0 or n2 == 0):
            skipped_partial += 1
            continue
        if n0 == 0 and (n1 > 0 or n2 > 0):
            skipped_other += 1
            continue
        if key not in prob_cache:
            prob_cache[key] = tag75.predict(tagger, features[key])
        prob = prob_cache[key]
        options = [tuple(tuple(int(x) for x in s) for s in opt)
                   for opt in propose(text, prob, F.BUDGET)]
        X, kept = F.extract_features(text, prob, features[key], options, proj)
        if X.shape[0] != len(kept):
            raise ValueError("feature row mismatch")
        gold = set()
        if n0 > 0:
            off = F.u16_offsets(text)
            gp = [(off[a], off[b]) for a, b in spans[0]]
            ga = [(off[a], off[b]) for a, b in spans[1]]
            gt = [(off[a], off[b]) for a, b in spans[2]]
            gold = {(p, a, t) for p in gp for a in ga for t in gt}
        gold_frames_total += len(gold)
        y = np.array([1.0 if tuple(opt) in gold else 0.0 for opt in kept], dtype=np.float32)
        turn_gold.append(gold)
        turn_options.append(kept)
        turn_kind.append("event" if gold else "no_event")
        X_rows.append(X)
        y_rows.append(y)

    if not X_rows:
        raise ValueError("empty training candidates")
    X_all = np.vstack(X_rows).astype(np.float32)
    y_all = np.concatenate(y_rows).astype(np.float32)
    turn_slices = []
    cursor = 0
    for X in X_rows:
        turn_slices.append((cursor, cursor + len(X)))
        cursor += len(X)
    if X_all.shape[1] != F.FEATURE_DIM:
        raise ValueError(f"unexpected feature dim {X_all.shape[1]}")
    if not (len(turn_slices) == len(turn_gold) == len(turn_options)):
        raise ValueError("turn metadata mismatch")

    hyper = {"hidden": 24, "epochs": 36, "batch": 256, "lr": 3e-3,
             "weight_decay": 1e-4, "pos_weight": 3.0, "seed": 8601,
             "noise_std": 0.4}
    noise_idx = np.array(list(range(0, 28)) + list(range(96, 108)), dtype=int)
    oof = np.zeros(len(X_all), dtype=np.float32)
    folds = 5
    turn_count = len(turn_slices)
    fold_reports = []
    for fold in range(folds):
        val_turns = [i for i in range(turn_count) if i % folds == fold]
        train_turns = [i for i in range(turn_count) if i % folds != fold]
        tr_idx = np.concatenate([np.arange(*turn_slices[i]) for i in train_turns])
        va_idx = np.concatenate([np.arange(*turn_slices[i]) for i in val_turns]) if val_turns else np.zeros(0, dtype=int)
        params, mean, std = net.train_mlp(X_all[tr_idx], y_all[tr_idx],
                                          noise_idx=noise_idx, **hyper)
        if len(va_idx):
            oof[va_idx] = net.predict_proba(X_all[va_idx], params, mean, std)
        fold_reports.append({"fold": fold, "train_turns": len(train_turns),
                             "val_turns": len(val_turns), "train_candidates": int(len(tr_idx)),
                             "val_positives": int(y_all[va_idx].sum()) if len(va_idx) else 0})

    grid = []
    for max_frames in (1, 2, 3):
        for threshold in np.arange(0.10, 0.951, 0.025):
            grid.append(evaluate_oof(turn_gold, turn_options, turn_slices, oof, float(threshold), max_frames))
    grid.sort(key=lambda r: (r["frame_f1"], r["predicate_f1"], -r["no_event_false_frames"], r["threshold"]), reverse=True)
    best = grid[0]
    threshold = best["threshold"]
    max_frames = best["max_frames"]

    params, mean, std = net.train_mlp(X_all, y_all, noise_idx=noise_idx, **hyper)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "weights.npz"
    net.save_model(weights_path, params, mean, std, extra=proj)
    # Round-trip verification.
    p2, m2, s2, data = net.load_model(weights_path)
    if not all(np.array_equal(params[k], p2[k]) for k in params):
        raise ValueError("weights roundtrip mismatch")
    if not (np.array_equal(mean, m2) and np.array_equal(std, s2)):
        raise ValueError("normalizer roundtrip mismatch")
    if not all(np.array_equal(proj[k], data[k]) for k in proj):
        raise ValueError("projection roundtrip mismatch")

    config = {
        "version": "HEART-R7-S86-model86-v1",
        "scope": "current-turn structural joint frame scorer; no cross-turn binding",
        "feature_dim": F.FEATURE_DIM,
        "candidate_budget": F.BUDGET,
        "proj_span_dim": F.PROJ_SPAN_DIM,
        "proj_text_dim": F.PROJ_TEXT_DIM,
        "proj_std_dim": F.PROJ_STD_DIM,
        "hidden": hyper["hidden"], "epochs": hyper["epochs"],
        "batch": hyper["batch"], "lr": hyper["lr"],
        "weight_decay": hyper["weight_decay"], "pos_weight": hyper["pos_weight"],
        "seed": hyper["seed"],
        "feature_noise_std": hyper["noise_std"],
        "threshold": threshold, "max_frames": max_frames,
        "weights_sha256": sha_file(weights_path),
        "oof_selection": "threshold/max_frames chosen only by 5-fold OOF on S84 training fold; development diagnostics not used for fitting",
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    report = {
        "version": config["version"],
        "train_turns_used": turn_count,
        "train_turns_event": sum(1 for k in turn_kind if k == "event"),
        "train_turns_no_event": sum(1 for k in turn_kind if k == "no_event"),
        "skipped_partial_role_turns": skipped_partial,
        "skipped_other_turns": skipped_other,
        "gold_frames_in_training_turns": gold_frames_total,
        "candidates_total": int(len(X_all)),
        "candidate_positives": int(y_all.sum()),
        "candidate_positive_rate": round(float(y_all.mean()), 6),
        "fit_seconds_total": round(time.perf_counter() - t0, 3),
        "folds": fold_reports,
        "oof_best": best,
        "oof_top5": grid[:5],
        "input_pins": {
            "train.npz": sha_file(data_dir / "train.npz"),
            "texts.npz": sha_file(data_dir / "texts.npz"),
            "features.npz": sha_file(feat_dir / "features.npz"),
            "semantic_weights": sha_file(ROOT / "semantic" / "weights.npz"),
        },
        "artifact": {"weights.npz": sha_file(weights_path)},
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "weights_sha256": report["artifact"]["weights.npz"],
                      "turns": turn_count, "candidates": int(len(X_all)),
                      "positives": int(y_all.sum()), "oof_best": best}, ensure_ascii=False))


if __name__ == "__main__":
    main()
