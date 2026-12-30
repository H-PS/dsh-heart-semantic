"""Wide deterministic candidate-frame proposal for event87 (UTF-16 spans)."""
from __future__ import annotations

import numpy as np

BUDGET = 256
BOUNDARY_K = 12
SPAN_K = 24


def _role_spans(scores: np.ndarray, role: int, boundary_k: int, span_k: int):
    base = 3 * role
    starts = np.argsort(-scores[:, base], kind="stable")[:boundary_k]
    ends = np.argsort(-scores[:, base + 1], kind="stable")[:boundary_k]
    inside = np.concatenate(([0.0], np.cumsum(scores[:, base + 2])))
    spans = []
    for left in starts:
        for right in ends:
            if left <= right:
                value = (scores[left, base] + scores[right, base + 1]
                         + (inside[right + 1] - inside[left]) / (right - left + 1))
                spans.append((float(value), int(left), int(right)))
    spans.sort(key=lambda item: (-item[0], item[1], item[2]))
    return spans[:span_k]


def _overlap(a, b, c, d) -> bool:
    return a <= d and c <= b


def propose_wide(text: str, scores, budget: int = BUDGET,
                 boundary_k: int = BOUNDARY_K, span_k: int = SPAN_K):
    """Return complete non-overlapping UTF-16 (predicate, actor, theme) frames."""
    n = len(text)
    array = np.asarray(scores, dtype=float)
    if array.shape != (n, 9):
        raise ValueError("scores must have shape (len(text), 9)")
    budget = int(budget)
    if n < 3 or budget <= 0:
        return []
    if not np.isfinite(array).all():
        array = np.nan_to_num(array, nan=-1e9, posinf=1e9, neginf=-1e9)
    roles = [_role_spans(array, r, min(n, boundary_k), min(span_k, int(budget)))
             for r in range(3)]
    if any(not role for role in roles):
        return []
    frames, seen = [], set()
    for ps, pl, pr in roles[0]:
        for ass, al, ar in roles[1]:
            if _overlap(pl, pr, al, ar):
                continue
            for bs, bl, br in roles[2]:
                if _overlap(pl, pr, bl, br) or _overlap(al, ar, bl, br):
                    continue
                key = ((pl, pr), (al, ar), (bl, br))
                if key not in seen:
                    seen.add(key)
                    frames.append((-(ps + ass + bs), key))
    frames.sort(key=lambda item: (item[0], item[1]))
    quota = max(2, (budget + 5) // 6)
    picked, deferred, used = [], [], {}
    for _score, key in frames:
        count = used.get(key[0], 0)
        if count < quota:
            used[key[0]] = count + 1
            picked.append(key)
        else:
            deferred.append(key)
    chosen = picked[:budget]
    if len(chosen) < budget:
        chosen.extend(deferred[:budget - len(chosen)])
    offsets = [0]
    for ch in text:
        offsets.append(offsets[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return [tuple((int(offsets[l]), int(offsets[r + 1])) for l, r in key)
            for key in chosen]
