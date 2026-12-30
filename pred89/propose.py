"""Runtime predicate proposal for pred89 (offline, stdlib only).

Public entry: propose(turns, ti, base_rows) -> list[dict]
Each item: {"predicate": [ti, start, end], "prob": float in [0, 1]}
All spans use zero-based UTF-16 half-open offsets.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import features as F

HERE = Path(__file__).resolve().parent
_MODEL = None
_MAX_PROPOSALS = 24  # Maximum extra predicates consumed per turn by joint89.


def load_model(path: Path | None = None) -> dict:
    global _MODEL
    if path is None and _MODEL is not None:
        return _MODEL
    target = path or (HERE / "model.json")
    model = json.loads(Path(target).read_text(encoding="utf-8"))
    if model.get("feature_names") != F.FEATURES:
        raise ValueError("pred89 model feature layout mismatch")
    if model.get("gate_feature_names") != F.GATE_FEATURES:
        raise ValueError("pred89 gate feature layout mismatch")
    if path is None:
        _MODEL = model
    return model


def _linear_score(feats: list[float], weights: list[float], mean: list[float],
                  scale: list[float]) -> float:
    z = float(weights[0])
    for i in range(1, len(weights)):
        z += ((float(feats[i]) - float(mean[i - 1])) / float(scale[i - 1])) * float(weights[i])
    return z


def _base_predicates(base_rows, ti: int) -> set[tuple[int, int, int]]:
    skip: set[tuple[int, int, int]] = set()
    if not isinstance(base_rows, (list, tuple)):
        return skip
    for row in base_rows:
        if not isinstance(row, dict):
            continue
        pred = row.get("predicate")
        if not isinstance(pred, (list, tuple)) or len(pred) != 3:
            continue
        # Match the joint decoder before deduplication. Coercion can turn
        # a malformed coordinate (e.g. False or 3.9) into a real predicate.
        if any(type(value) is not int for value in pred):
            continue
        t, a, b = pred
        if t == ti and 0 <= a < b:
            skip.add((t, a, b))
    return skip


def propose(turns: list[dict], ti: int, base_rows: list[dict], *, model=None) -> list[dict]:
    """Return current-turn UTF-16 predicate/prob rows for the joint decoder."""
    if not isinstance(turns, list) or type(ti) is not int or not (0 <= ti < len(turns)):
        return []
    turn = turns[ti]
    if not isinstance(turn, dict):
        return []
    text = turn.get("text", "")
    if not isinstance(text, str) or not text:
        return []
    prefix = turns[:ti + 1]
    if model is None:
        model = load_model()
    max_len = int(model.get("max_span_len", 6))
    max_candidates = min(_MAX_PROPOSALS, int(model.get("max_candidates", _MAX_PROPOSALS)))
    if max_candidates <= 0:
        return []
    pool = F.candidate_pool(text, max_len)
    if not pool:
        return []

    skip = _base_predicates(base_rows, ti)
    prev_text = turns[ti - 1].get("text", "") if ti > 0 else ""
    cps = F.clauses(text)
    offs = F.u16_offsets(text)
    rec = F.recovery_meta(prefix, ti)

    gate_feats = F.gate_features(prefix, ti)
    gate_z = _linear_score(gate_feats, model["gate_weights"], model["gate_mean"], model["gate_scale"])
    gate = F.sigmoid(max(-30.0, min(30.0, gate_z)))

    weights = model["weights"]
    mean = model["mean"]
    scale = model["scale"]
    scored: list[tuple[float, int, int]] = []
    seen: set[tuple[int, int]] = set()
    for a, b in pool:
        span = (int(offs[a]), int(offs[b]))
        if (ti, span[0], span[1]) in skip or span in seen:
            continue
        seen.add(span)
        if F.suppress_local_non_event(text, a, b):
            continue
        feats = F.span_features(text, a, b, cps, ti, prev_text, rec.get((a, b)))
        z = _linear_score(feats, weights, mean, scale)
        span_prob = F.sigmoid(max(-30.0, min(30.0, z)))
        prob = float(max(0.0, min(1.0, span_prob * gate)))
        scored.append((prob, span[0], span[1]))
    # Preserve the established tie break: earlier start, then longer span.
    scored.sort(key=lambda x: (-x[0], x[1], -(x[2] - x[1]), x[2]))
    out: list[dict] = []
    for prob, start, end in scored[:max_candidates]:
        out.append({"predicate": [ti, start, end], "prob": prob})
    return out
