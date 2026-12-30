"""Shared candidate-frame features for the HEAART S86 current-turn joint model.

This module is deterministic and offline. It consumes the frozen S84 BERT
character probabilities/features and proposes complete (predicate, actor,
theme) frames using the V75 proposal geometry. No labels are read here.
"""
from __future__ import annotations

import numpy as np

BUDGET = 128
PROJ_SPAN_DIM = 12
PROJ_TEXT_DIM = 8
PROJ_STD_DIM = 8


def u16_offsets(text: str) -> list[int]:
    out = [0]
    for ch in text:
        out.append(out[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return out


def make_projections() -> dict[str, np.ndarray]:
    """Fixed local random projections; stored in the frozen model archive."""
    rng = np.random.default_rng(8601)
    span = rng.standard_normal((256, PROJ_SPAN_DIM)).astype(np.float32) / np.sqrt(PROJ_SPAN_DIM)
    rng = np.random.default_rng(8602)
    text = rng.standard_normal((256, PROJ_TEXT_DIM)).astype(np.float32) / np.sqrt(PROJ_TEXT_DIM)
    rng = np.random.default_rng(8603)
    std = rng.standard_normal((256, PROJ_STD_DIM)).astype(np.float32) / np.sqrt(PROJ_STD_DIM)
    return {"proj_span": span, "proj_text": text, "proj_std": std}


def _role_stats(prob: np.ndarray, left: int, right: int, role: int):
    base = 3 * role
    start = float(prob[left, base])
    end = float(prob[right - 1, base + 1])
    inside = prob[left:right, base + 2]
    mean_in = float(inside.mean()) if len(inside) else 0.0
    max_in = float(inside.max()) if len(inside) else 0.0
    conf = (start + end + mean_in) / 3.0
    return conf, start, end, mean_in, max_in


def _base_features(text: str, prob: np.ndarray, feat: np.ndarray,
                   option, proj: dict[str, np.ndarray]) -> list[float]:
    u16 = u16_offsets(text)
    index = {u: i for i, u in enumerate(u16)}
    spans = []
    for left, right in option:
        a, b = index.get(left), index.get(right)
        if a is None or b is None or not (0 <= a < b <= len(text)):
            return []
        spans.append((a, b))
    (pl, pr), (al, ar), (tl, tr) = spans
    T = float(len(text))
    p = _role_stats(prob, pl, pr, 0)
    a = _role_stats(prob, al, ar, 1)
    t = _role_stats(prob, tl, tr, 2)
    a_as_t = _role_stats(prob, al, ar, 2)
    t_as_a = _role_stats(prob, tl, tr, 1)
    p_as_a = _role_stats(prob, pl, pr, 1)
    p_as_t = _role_stats(prob, pl, pr, 2)
    confs = [p[0], a[0], t[0]]
    v = []
    v.extend(p)
    v.extend(a)
    v.extend(t)
    v.extend([
        min(confs), sum(confs) / 3.0, confs[0] * confs[1] * confs[2], max(confs),
        min(p[0], a[0]), min(p[0], t[0]), min(a[0], t[0]),
        a[0] - a_as_t[0], t[0] - t_as_a[0], a_as_t[0] - t_as_a[0],
        a_as_t[0] + t_as_a[0], p_as_a[0], p_as_t[0],
        (pr - pl) / T, (ar - al) / T, (tr - tl) / T,
        float(np.log1p(pr - pl)), float(np.log1p(ar - al)), float(np.log1p(tr - tl)),
    ])
    pc = (pl + pr) / 2.0
    ac = (al + ar) / 2.0
    tc = (tl + tr) / 2.0
    v.extend([
        (ac - pc) / T, (tc - pc) / T, (ac - tc) / T,
        float(ac < pc), float(tc < pc), float(ac < tc),
        float(pl == 0), float(al == 0), float(tl == 0),
        float(np.log1p(len(text))),
    ])
    # Span-level pooled encoder representation and whole-turn summary.
    pfeat = feat @ proj["proj_span"]
    for left, right in spans:
        v.extend(pfeat[left:right].mean(axis=0).astype(float).tolist())
    tmean = (feat @ proj["proj_text"]).mean(axis=0)
    tstd = (feat @ proj["proj_std"]).std(axis=0)
    v.extend(tmean.astype(float).tolist())
    v.extend(tstd.astype(float).tolist())
    return v


def extract_features(text: str, prob: np.ndarray, feat: np.ndarray,
                     options: list, proj: dict[str, np.ndarray]):
    """Return (features float32 [N,D], kept_options list)."""
    raw = []
    kept = []
    for option in options:
        v = _base_features(text, prob, feat, option, proj)
        if not v:
            continue
        kept.append(option)
        raw.append(v)
    if not kept:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32), []
    raws = [v[0] + v[5] + v[10] for v in raw]
    mins = [min(v[0], v[5], v[10]) for v in raw]
    max_raw = max(raws)
    mean_raw = float(np.mean(raws))
    std_raw = float(np.std(raws)) + 1e-6
    max_min = max(mins)
    n = max(1, len(kept))
    order_raw = np.argsort(np.argsort([-x for x in raws], kind="stable"))
    order_min = np.argsort(np.argsort([-x for x in mins], kind="stable"))
    count_hi = sum(1 for x in mins if x >= 0.5) / n
    count_mid = sum(1 for x in mins if x >= 0.3) / n
    out = []
    for i, v in enumerate(raw):
        raw_i = raws[i]
        v2 = list(v)
        v2.extend([
            raw_i, raw_i / (max_raw + 1e-6), (raw_i - max_raw) / std_raw,
            float(order_raw[i]) / n, float(order_min[i]) / n,
            mins[i] - max_min, raw_i - mean_raw,
            mean_raw, std_raw, max_min, count_hi, count_mid,
        ])
        out.append(v2)
    return np.asarray(out, dtype=np.float32), kept


FEATURE_DIM = 44 + 3 * PROJ_SPAN_DIM + PROJ_TEXT_DIM + PROJ_STD_DIM + 12
assert FEATURE_DIM == 108, FEATURE_DIM
