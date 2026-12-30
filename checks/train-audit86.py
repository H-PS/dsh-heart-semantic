#!/usr/bin/env python3
"""Independent audit of S86 training-label construction.

Reads only permitted training folds (v69 authored/openFit, v73 extra,
S84 training data/encode caches), the frozen S84 tagger needed by train86's
candidate builder, and training code.  Never reads development/blind inputs,
predictions, diagnostics, weights of the audited S86 model, or external data.
Prints aggregate counts only; never prints texts or gold spans.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
V73 = V66 / "v73"
S84_RUN = WORK / "HEART-R7-S84-Local" / "tmp" / "s84-semantic-run"
TMP_ROOT = ROOT / "tmp" / "train-audit86"

for name in ("temp", "home"):
    (TMP_ROOT / name).mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(TMP_ROOT / "temp")
os.environ["HOME"] = str(TMP_ROOT / "home")
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[k] = "1"
os.environ["QQ_BRIDGE_TEST_LIVE"] = "0"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

sys.path[:0] = [str(ROOT / "model86"), str(ROOT / "lab85"), str(V66 / "v75"), str(V73), str(V66)]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load " + name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def u16_index(text: str) -> dict[int, int]:
    out = {0: 0}
    u = 0
    for i, ch in enumerate(text, start=1):
        u += 2 if ord(ch) > 0xFFFF else 1
        out[u] = i
    return out


def annotated80(line: str):
    grouped = collections.defaultdict(dict)
    seq = collections.defaultdict(int)
    turns = []
    for i, part in enumerate(line.split("|")):
        text = ""
        for m in re.finditer(r"\{([^{}]*)\}|<([^<>]*)>|\[([^\[\]]*)\]|([^{}<>\[\]]+)|.", part):
            if not m.lastindex:
                raise ValueError("unmatched delimiter")
            value = m.group(m.lastindex)
            if m.lastindex == 4:
                text += value
                continue
            role = ("actor", "predicate", "theme")[m.lastindex - 1]
            seq[role] += 1
            number = seq[role]
            if re.match(r"^[0-9]+:", value):
                number, value = value.split(":", 1)
                number = int(number)
            if not value or role in grouped[number]:
                raise ValueError("bad annotation")
            a = len(text.encode("utf-16-le")) // 2
            text += value
            grouped[number][role] = (i, a, len(text.encode("utf-16-le")) // 2)
        turns.append({"text": text, "speaker": "AB"[i % 2]})
    gold = set()
    for data in grouped.values():
        if len(data) != 3:
            raise ValueError("missing argument")
        p = data["predicate"]
        for role in ("actor", "theme"):
            span = data[role]
            if span[0] > p[0]:
                raise ValueError("bad binding")
            gold.add((p, role, span))
    return turns, gold


def make_labels(text, turn_i, gold):
    y = np.zeros((len(text), 9), dtype=np.float32)
    index = u16_index(text)
    for p, r, s in gold:
        if p[0] != turn_i:
            continue
        for span, offset in [(p, 0), (s, 3 if r == "actor" else 6)]:
            if span[0] != turn_i:
                continue
            a, b = index[span[1]], index[span[2]]
            y[a, offset] = 1.0
            y[b - 1, offset + 1] = 1.0
            y[a:b, offset + 2] = 1.0
    return y


def ratio(a, b):
    return round(float(a) / float(b), 6) if b else 0.0


def main() -> int:
    T = load_module("train86_audit_target", ROOT / "model86" / "train86.py")
    F = T.F

    # --- rebuild the exact ordered training examples used by prepare_data.py ---
    examples = []
    source_stats = collections.Counter()
    for name in ("authored", "openFit"):
        folder = V66 / "v69" / name
        ins, gs = rows(folder / "input.jsonl"), rows(folder / "gold.jsonl")
        for d, g in zip(ins, gs, strict=True):
            gold = {(tuple(r["predicate"]), r["role"], tuple(r["span"])) for r in g["triples"]}
            examples.append((name, d["turns"], gold))
            source_stats[name] += 1
    extra_path = V73 / "learning" / "extra.txt"
    for line in extra_path.read_text(encoding="utf-8").splitlines():
        turns, gold = annotated80(line)
        examples.append(("extra", turns, gold))
        source_stats["extra"] += 1

    c = collections.Counter()
    by_source = collections.defaultdict(collections.Counter)
    by_pred_bucket = collections.defaultdict(collections.Counter)
    by_mode = collections.defaultdict(collections.Counter)
    product_hist = collections.Counter()
    extra_hist = collections.Counter()
    turn_rows = []
    for d_i, (src, turns, gold) in enumerate(examples):
        by_source[src]["dialogues"] += 1
        by_source[src]["triples_total"] += len(gold)
        by_source[src]["events_total"] += len({p for p, r, s in gold})
        c["original_triples_total"] += len(gold)
        c["original_events_total"] += len({p for p, r, s in gold})
        c["original_cross_history_role_triples_total"] += sum(1 for p, r, s in gold if s[0] < p[0])
        for t_i, turn in enumerate(turns):
            turn_rows.append((src, d_i, t_i, turn["text"], turns, gold))

    with np.load(S84_RUN / "data/texts.npz", allow_pickle=False) as pack:
        texts = {str(k): str(v) for k, v in zip(pack["keys"].tolist(), pack["texts"].tolist())}
    with np.load(S84_RUN / "data/train.npz", allow_pickle=False) as pack:
        keys = [str(x) for x in pack["keys"].tolist()]
        lengths = np.array(pack["lengths"], dtype=np.int64)
        labels = np.array(pack["labels"], dtype=np.float32)
    with np.load(S84_RUN / "encode/features.npz", allow_pickle=False) as pack:
        feature_keys = [str(x) for x in pack["keys"].tolist()]
        features = {k: np.array(pack[f"f_{k}"], dtype=np.float32, copy=True) for k in feature_keys}

    if len(turn_rows) != len(keys) or len(keys) != 442:
        raise SystemExit(f"training row count mismatch: rebuilt={len(turn_rows)} npz={len(keys)}")
    labels_equal = 0
    for i, (src, d_i, t_i, text, turns, gold) in enumerate(turn_rows):
        if hashlib.sha256(text.encode("utf-8")).hexdigest() != keys[i]:
            raise SystemExit(f"text key mismatch at row {i}")
        if len(text) != int(lengths[i]):
            raise SystemExit(f"text length mismatch at row {i}")
        expected = make_labels(text, t_i, gold)
        if np.array_equal(expected, labels[i, :len(text)]):
            labels_equal += 1
    if labels_equal != len(turn_rows):
        raise SystemExit(f"S84 label replay mismatch: {labels_equal}/{len(turn_rows)}")

    # --- recreate train86 kept candidates exactly (proposal depends on frozen S84 tagger) ---
    P = __import__("predict85")
    tagger = P.load_frozen_model()
    proj = F.make_projections()
    prob_cache = {}

    for i, (src, d_i, t_i, text, turns, gold) in enumerate(turn_rows):
        by_source[src]["turns"] += 1
        # Original events whose predicate is in this turn.
        roles = collections.defaultdict(dict)
        for p, r, s in gold:
            if p[0] == t_i:
                roles[p][r] = s
                if s[0] < t_i:
                    c["original_cross_history_role_triples"] += 1
                    by_source[src]["cross_history_role_triples"] += 1
        events_here = {p: d for p, d in roles.items() if set(d) == {"actor", "theme"}}
        same_turn_frames = {(p[1:], d["actor"][1:], d["theme"][1:]) for p, d in events_here.items()
                            if d["actor"][0] == t_i and d["theme"][0] == t_i}
        cross_history_frames = {(p[1:], d["actor"][1:], d["theme"][1:]) for p, d in events_here.items()
                                if d["actor"][0] < t_i or d["theme"][0] < t_i}
        c["original_predicates_current_turn"] += len(roles)
        c["original_events_current_predicate"] += len(events_here)
        c["original_same_turn_frames"] += len(same_turn_frames)
        c["original_cross_history_frames"] += len(cross_history_frames)
        by_source[src]["events_with_cross_history"] += len(cross_history_frames)

        orig_gp = {p[1:] for p, r, s in gold if p[0] == t_i}
        orig_ga = {s[1:] for p, r, s in gold if p[0] == t_i and r == "actor" and s[0] == t_i}
        orig_gt = {s[1:] for p, r, s in gold if p[0] == t_i and r == "theme" and s[0] == t_i}

        spans = T.spans_from_labels(labels[i, :len(text)])
        n0, n1, n2 = len(spans[0]), len(spans[1]), len(spans[2])
        off = F.u16_offsets(text)
        derived_gp = {(off[a], off[b]) for a, b in spans[0]}
        derived_ga = {(off[a], off[b]) for a, b in spans[1]}
        derived_gt = {(off[a], off[b]) for a, b in spans[2]}
        merged = (derived_gp != orig_gp or derived_ga != orig_ga or derived_gt != orig_gt)
        if merged:
            c["turns_with_label_span_merge"] += 1
            by_source[src]["turns_with_label_span_merge"] += 1

        if n0 > 0 and (n1 == 0 or n2 == 0):
            c["skipped_partial"] += 1
            by_source[src]["skipped_partial"] += 1
            if events_here and (any(d["actor"][0] < t_i for d in events_here.values()) or any(d["theme"][0] < t_i for d in events_here.values())):
                c["skipped_partial_with_cross_history"] += 1
                by_source[src]["skipped_partial_with_cross_history"] += 1
            continue
        if n0 == 0 and (n1 > 0 or n2 > 0):
            c["skipped_other"] += 1
            by_source[src]["skipped_other"] += 1
            continue

        if keys[i] not in prob_cache:
            prob_cache[keys[i]] = T.tag75.predict(tagger, features[keys[i]])
        prob = prob_cache[keys[i]]
        options = [tuple(tuple(int(x) for x in s) for s in opt)
                   for opt in T.propose(text, prob, F.BUDGET)]
        X, kept = F.extract_features(text, prob, features[keys[i]], options, proj)
        kept = [tuple(opt) for opt in kept]
        if X.shape[0] != len(kept):
            raise SystemExit(f"feature row mismatch at {i}")

        product = {(p, a, t) for p in derived_gp for a in derived_ga for t in derived_gt}
        correct_frames = product & same_turn_frames
        extra_frames = product - same_turn_frames
        kept_set = set(kept)
        ideal_pos = kept_set & same_turn_frames
        actual_pos = kept_set & product
        correct_pos = kept_set & product & same_turn_frames
        spurious_pos = actual_pos - same_turn_frames
        suppressed_pos = ideal_pos - product

        # Classify spurious Cartesian positives on kept candidates.
        spurious_merged = 0
        spurious_pairing = 0
        for p, a, t in spurious_pos:
            if p in orig_gp and a in orig_ga and t in orig_gt:
                spurious_pairing += 1
            else:
                spurious_merged += 1
        extra_frames_merged = sum(1 for (p, a, t) in extra_frames
                                  if not (p in orig_gp and a in orig_ga and t in orig_gt))
        extra_frames_pairing = len(extra_frames) - extra_frames_merged

        c["training_turns_used"] += 1
        c["event_turns_used"] += int(bool(product))
        c["no_event_turns_used"] += int(not product)
        c["kept_candidates"] += len(kept)
        c["cartesian_gold_frames_total"] += len(product)
        c["cartesian_correct_frames"] += len(correct_frames)
        c["cartesian_extra_frames"] += len(extra_frames)
        c["cartesian_extra_frames_cross_predicate"] += extra_frames_pairing
        c["cartesian_extra_frames_merged_span"] += extra_frames_merged
        c["actual_positive_candidates"] += len(actual_pos)
        c["ideal_positive_candidates_same_turn"] += len(ideal_pos)
        c["correct_positive_candidates"] += len(correct_pos)
        c["spurious_positive_candidates"] += len(spurious_pos)
        c["spurious_positive_candidates_cross_predicate"] += spurious_pairing
        c["spurious_positive_candidates_merged_span"] += spurious_merged
        c["suppressed_true_positive_candidates"] += len(suppressed_pos)
        c["active_turns_with_cross_history_events"] += int(bool(cross_history_frames))
        c["active_turns_multi_predicate"] += int(len(roles) >= 2)
        c["active_turns_multi_predicate_and_cross_history"] += int(len(roles) >= 2 and bool(cross_history_frames))
        c["active_turns_merged_spans"] += int(merged)
        product_hist[len(product)] += 1
        extra_hist[len(extra_frames)] += 1

        bucket = "multi_pred" if len(roles) >= 2 else ("single_pred" if roles else "none")
        mode = "cross_history" if cross_history_frames else ("merged_span" if merged else "plain")
        for bag in (by_pred_bucket[bucket], by_mode[mode]):
            bag["turns"] += 1
            bag["kept"] += len(kept)
            bag["actual_pos"] += len(actual_pos)
            bag["correct_pos"] += len(correct_pos)
            bag["spurious_pos"] += len(spurious_pos)
            bag["suppressed_true_pos"] += len(suppressed_pos)
            bag["product_frames"] += len(product)
            bag["extra_frames"] += len(extra_frames)

    result = {
        "scope": "permitted training folds only; no dev/blind/predictions/diagnostics read",
        "source_dialogues": dict(source_stats),
        "rebuilt_turns": len(turn_rows),
        "s84_label_rows_replayed_equal": labels_equal,
        "summary": dict(sorted(c.items())),
        "derived": {
            "actual_positive_rate": ratio(c["actual_positive_candidates"], c["kept_candidates"]),
            "spurious_share_of_actual_positives": ratio(c["spurious_positive_candidates"], c["actual_positive_candidates"]),
            "suppressed_share_of_ideal_positives": ratio(c["suppressed_true_positive_candidates"], c["ideal_positive_candidates_same_turn"]),
            "cartesian_extra_share_of_frames": ratio(c["cartesian_extra_frames"], c["cartesian_gold_frames_total"]),
            "cross_history_share_of_original_frames": ratio(c["original_cross_history_frames"], c["original_events_current_predicate"]),
            "multi_predicate_turn_share": ratio(c["active_turns_multi_predicate"], c["training_turns_used"]),
        },
        "by_source": {k: dict(sorted(v.items())) for k, v in sorted(by_source.items())},
        "by_predicate_bucket": {k: dict(sorted(v.items())) for k, v in sorted(by_pred_bucket.items())},
        "by_mode": {k: dict(sorted(v.items())) for k, v in sorted(by_mode.items())},
        "product_size_histogram": {str(k): v for k, v in sorted(product_hist.items())},
        "extra_frame_count_histogram": {str(k): v for k, v in sorted(extra_hist.items())},
        "input_pins": {
            "s84_train_npz": hashlib.sha256((S84_RUN / "data/train.npz").read_bytes()).hexdigest(),
            "s84_texts_npz": hashlib.sha256((S84_RUN / "data/texts.npz").read_bytes()).hexdigest(),
            "s84_features_npz": hashlib.sha256((S84_RUN / "encode/features.npz").read_bytes()).hexdigest(),
            "v73_extra_txt": hashlib.sha256(extra_path.read_bytes()).hexdigest(),
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
