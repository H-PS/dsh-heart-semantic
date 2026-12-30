"""Strict86 retrain: predicate-bound raw gold frames + dialogue-grouped CV.

Run with parser-venv from HEART-R7-S86-Local:
  python -B -X utf8 strict86/train_strict.py

Reads only the permitted S84 training fold + original V69/V73 raw training
triples, frozen S84 weights and local V75 proposal/tagger code. Never reads
talkDev during fitting/threshold selection and never touches any blind set.
"""
from __future__ import annotations

import os

# Fix CPU threads before numpy import for reproducible fitting.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ["QQ_BRIDGE_TEST_LIVE"] = "0"
for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[_k] = "1"

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
S84_RUN = WORK / "HEART-R7-S84-Local" / "tmp" / "s84-semantic-run"
TMP_ROOT = ROOT / "tmp" / "strict86"
sys.path[:0] = [str(HERE), str(ROOT / "model86"), str(ROOT / "lab85"),
                str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import gold as G  # noqa: E402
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


def overlap(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def select(options, probs, threshold, max_frames):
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


def load_raw_examples():
    """Rebuild the exact S84 training-example order, but with raw triples."""
    examples = []
    for name in ("authored", "openFit"):
        folder = V66 / "v69" / name
        inputs = [json.loads(l) for l in (folder / "input.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        golds = [json.loads(l) for l in (folder / "gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(inputs) != len(golds):
            raise ValueError(f"raw input/gold length mismatch in {name}")
        for data, gold_row in zip(inputs, golds, strict=True):
            triples = {(tuple(int(x) for x in r["predicate"]), r["role"],
                        tuple(int(x) for x in r["span"]))
                       for r in gold_row["triples"]}
            examples.append((data["turns"], triples, f"{name}:{len(examples)}"))
    extra = V66 / "v73" / "learning" / "extra.txt"
    for line_no, line in enumerate(extra.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        turns, triples = G.annotated_line(line)
        examples.append((turns, triples, f"extra:{line_no}"))
    return examples


def skip_category(raw_triples, turn):
    roles = defaultdict(lambda: {"actor": set(), "theme": set(), "hist": False})
    for pred, role, span in raw_triples:
        if pred[0] != turn:
            continue
        if span[0] != turn:
            roles[pred]["hist"] = True
        elif role in ("actor", "theme"):
            roles[pred][role].add(span)
    if any(g["hist"] for g in roles.values()):
        return "history_or_cross_turn"
    if any(len(g["actor"]) != 1 or len(g["theme"]) != 1 for g in roles.values()):
        if any(len(g["actor"]) > 1 or len(g["theme"]) > 1 for g in roles.values()):
            return "ambiguous_multi_role"
        return "missing_role"
    return "other_invalid"


def evaluate_oof(turn_gold, turn_options, turn_slices, oof_probs, threshold, max_frames):
    tp = fp = fn = ptp = pfp = pfn = no_event_fp = 0
    event_turns = event_hit = no_event_turns = 0
    for gold, options, (lo, hi) in zip(turn_gold, turn_options, turn_slices, strict=True):
        got = set(select(options, oof_probs[lo:hi], threshold, max_frames))
        tp += len(got & gold); fp += len(got - gold); fn += len(gold - got)
        gpred = {g[0] for g in gold}; ppred = {p[0] for p in got}
        ptp += len(gpred & ppred); pfp += len(ppred - gpred); pfn += len(gpred - ppred)
        if gold:
            event_turns += 1; event_hit += int(bool(got & gold))
        else:
            no_event_turns += 1
            if got:
                no_event_fp += len(got)
    ff1 = 2 * tp / max(1, 2 * tp + fp + fn)
    pf1 = 2 * ptp / max(1, 2 * ptp + pfp + pfn)
    return {
        "threshold": round(float(threshold), 4), "max_frames": int(max_frames),
        "frame_tp": tp, "frame_fp": fp, "frame_fn": fn,
        "frame_precision": round(tp / max(1, tp + fp), 6),
        "frame_recall": round(tp / max(1, tp + fn), 6),
        "frame_f1": round(ff1, 6),
        "predicate_tp": ptp, "predicate_fp": pfp, "predicate_fn": pfn,
        "predicate_f1": round(pf1, 6),
        "event_turns": event_turns, "event_turns_with_correct_frame": event_hit,
        "no_event_turns": no_event_turns, "no_event_false_frames": no_event_fp,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out_dir = args.out_dir.resolve()
    if ROOT.resolve() not in out_dir.parents and out_dir != ROOT.resolve():
        raise ValueError("--out-dir must stay inside HEART-R7-S86-Local")
    if (out_dir / "weights.npz").exists() and not args.force:
        raise FileExistsError("refusing to overwrite existing strict86 weights.npz (use --force)")
    (TMP_ROOT / "temp").mkdir(parents=True, exist_ok=True)
    (TMP_ROOT / "home").mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(TMP_ROOT / "temp")
    os.environ["HOME"] = str(TMP_ROOT / "home")
    data_dir = S84_RUN / "data"
    feat_dir = S84_RUN / "encode"
    import predict85 as P

    np.random.seed(8601)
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

    examples = load_raw_examples()
    raw_rows = []
    for turns, triples, group_id in examples:
        for turn_index, turn in enumerate(turns):
            raw_rows.append((turn_index, turn["text"], triples, group_id))
    if len(raw_rows) != len(keys):
        raise ValueError(f"raw turn count {len(raw_rows)} != train.npz {len(keys)}")
    for i, ((_ti, text, _tr, _gid), key) in enumerate(zip(raw_rows, keys, strict=True)):
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != key or len(text) != int(lengths[i]):
            raise ValueError(f"raw training order mismatch at row {i}")
        if text != texts[key]:
            raise ValueError(f"raw training text mismatch at row {i}")

    proj = F.make_projections()
    prob_cache: dict[str, np.ndarray] = {}
    turn_gold, turn_options, turn_kind, turn_groups = [], [], [], []
    X_rows, y_rows = [], []
    skipped_categories = defaultdict(int)
    strict_frames_total = 0
    for row_i, (turn_index, text, raw_triples, group_id) in enumerate(raw_rows):
        bound = G.bind_turn_frames(raw_triples, turn_index)
        if bound is None:
            skipped_categories[skip_category(raw_triples, turn_index)] += 1
            continue
        # bind_turn_frames returns full (turn,start,end) spans; candidate
        # proposal options are turn-local (start,end) pairs for this turn.
        frames = {(p[1:], a[1:], t[1:]) for p, a, t in bound}
        key = keys[row_i]
        if key not in prob_cache:
            prob_cache[key] = tag75.predict(tagger, features[key])
        prob = prob_cache[key]
        options = [tuple(tuple(int(x) for x in s) for s in opt)
                   for opt in propose(text, prob, F.BUDGET)]
        X, kept = F.extract_features(text, prob, features[key], options, proj)
        if X.shape[0] != len(kept):
            raise ValueError("feature row mismatch")
        y = np.array([1.0 if tuple(opt) in frames else 0.0 for opt in kept], dtype=np.float32)
        turn_gold.append(frames)
        turn_options.append(kept)
        turn_kind.append("event" if frames else "no_event")
        turn_groups.append(group_id)
        X_rows.append(X)
        y_rows.append(y)
        strict_frames_total += len(frames)

    if not X_rows:
        raise ValueError("empty strict training set")
    X_all = np.vstack(X_rows).astype(np.float32)
    y_all = np.concatenate(y_rows).astype(np.float32)
    turn_slices = []
    cursor = 0
    for X in X_rows:
        turn_slices.append((cursor, cursor + len(X)))
        cursor += len(X)
    if X_all.shape[1] != F.FEATURE_DIM:
        raise ValueError("feature dim mismatch")
    folds = G.assign_group_folds(turn_groups, 5)

    hyper = {"hidden": 24, "epochs": 36, "batch": 256, "lr": 3e-3,
             "weight_decay": 1e-4, "pos_weight": 3.0, "seed": 8601,
             "noise_std": 0.4}
    noise_idx = np.array(list(range(0, 28)) + list(range(96, 108)), dtype=int)
    oof = np.zeros(len(X_all), dtype=np.float32)
    fold_reports = []
    for fold in range(5):
        val_turns = [i for i, f in enumerate(folds) if f == fold]
        train_turns = [i for i, f in enumerate(folds) if f != fold]
        tr_idx = np.concatenate([np.arange(*turn_slices[i]) for i in train_turns])
        va_idx = np.concatenate([np.arange(*turn_slices[i]) for i in val_turns]) if val_turns else np.zeros(0, dtype=int)
        params, mean, std = net.train_mlp(X_all[tr_idx], y_all[tr_idx],
                                          noise_idx=noise_idx, **hyper)
        if len(va_idx):
            oof[va_idx] = net.predict_proba(X_all[va_idx], params, mean, std)
        fold_reports.append({"fold": fold, "train_turns": len(train_turns),
                             "val_turns": len(val_turns),
                             "train_dialogues": len({turn_groups[i] for i in train_turns}),
                             "val_dialogues": len({turn_groups[i] for i in val_turns}),
                             "train_candidates": int(len(tr_idx)),
                             "val_positives": int(y_all[va_idx].sum()) if len(va_idx) else 0})

    grid = []
    for max_frames in (1, 2, 3):
        for threshold in np.arange(0.05, 0.951, 0.025):
            grid.append(evaluate_oof(turn_gold, turn_options, turn_slices, oof,
                                     float(threshold), max_frames))
    # Tie-break toward the lower threshold on equal F1 (more recall headroom).
    grid.sort(key=lambda r: (r["frame_f1"], r["predicate_f1"],
                             -r["no_event_false_frames"], -r["threshold"]), reverse=True)
    best = grid[0]
    threshold, max_frames = best["threshold"], best["max_frames"]

    params, mean, std = net.train_mlp(X_all, y_all, noise_idx=noise_idx, **hyper)
    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "weights.npz"
    net.save_model(weights_path, params, mean, std, extra=proj)
    p2, m2, s2, data = net.load_model(weights_path)
    if not all(np.array_equal(params[k], p2[k]) for k in params):
        raise ValueError("weights roundtrip mismatch")
    if not (np.array_equal(mean, m2) and np.array_equal(std, s2)):
        raise ValueError("normalizer roundtrip mismatch")
    if not all(np.array_equal(proj[k], data[k]) for k in proj):
        raise ValueError("projection roundtrip mismatch")

    config = {
        "version": "HEART-R7-S86-strict86-v1",
        "scope": "current-turn structural joint frame scorer; predicate-bound raw gold; no cross-turn binding",
        "weights_sha256": sha_file(weights_path),
        "feature_dim": F.FEATURE_DIM, "candidate_budget": F.BUDGET,
        "proj_span_dim": F.PROJ_SPAN_DIM, "proj_text_dim": F.PROJ_TEXT_DIM,
        "proj_std_dim": F.PROJ_STD_DIM,
        "hidden": hyper["hidden"], "epochs": hyper["epochs"],
        "batch": hyper["batch"], "lr": hyper["lr"],
        "weight_decay": hyper["weight_decay"], "pos_weight": hyper["pos_weight"],
        "seed": hyper["seed"], "feature_noise_std": hyper["noise_std"],
        "threshold": threshold, "max_frames": max_frames,
        "threshold_source": "5-fold dialogue-grouped OOF inside training fold only; talkDev never used for fitting or threshold selection",
        "gold_binding": "raw triples per predicate; same-turn actor/theme only; ambiguous/missing/historical turns skipped",
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    report = {
        "version": config["version"],
        "raw_source_rows": len(raw_rows),
        "raw_dialogues": len(examples),
        "train_turns_used": len(turn_slices),
        "train_turns_event": sum(1 for k in turn_kind if k == "event"),
        "train_turns_no_event": sum(1 for k in turn_kind if k == "no_event"),
        "skipped_unsafe_turns": dict(skipped_categories),
        "skipped_unsafe_total": sum(skipped_categories.values()),
        "strict_gold_frames_in_training_turns": strict_frames_total,
        "candidates_total": int(len(X_all)),
        "candidate_positives": int(y_all.sum()),
        "candidate_positive_rate": round(float(y_all.mean()), 6),
        "cv": "5-fold dialogue-grouped (sorted unique group id mod 5)",
        "folds": fold_reports,
        "oof_best": best,
        "oof_top5": grid[:5],
        "fit_seconds_total": round(time.perf_counter() - t0, 3),
        "input_pins": {
            "train.npz": sha_file(data_dir / "train.npz"),
            "texts.npz": sha_file(data_dir / "texts.npz"),
            "features.npz": sha_file(feat_dir / "features.npz"),
            "semantic_weights": sha_file(ROOT / "semantic" / "weights.npz"),
            "authored_gold": sha_file(V66 / "v69" / "authored" / "gold.jsonl"),
            "openFit_gold": sha_file(V66 / "v69" / "openFit" / "gold.jsonl"),
            "extra_txt": sha_file(V66 / "v73" / "learning" / "extra.txt"),
        },
        "artifact": {"weights.npz": sha_file(weights_path)},
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "weights_sha256": report["artifact"]["weights.npz"],
                      "turns": len(turn_slices), "event": report["train_turns_event"],
                      "no_event": report["train_turns_no_event"],
                      "skipped": report["skipped_unsafe_turns"],
                      "strict_frames": strict_frames_total,
                      "positives": int(y_all.sum()), "oof_best": best}, ensure_ascii=False))


if __name__ == "__main__":
    main()
