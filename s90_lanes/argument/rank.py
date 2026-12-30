"""CPU-only scoring. Only the offline fitter needs scikit-learn."""
from __future__ import annotations

import json
import math
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .spans import CLASSIFIER, PLACE, PUNCT, THIRD, TIME, animate


def features(frame, proposal):
    turn, start, end = proposal.span
    surface = proposal.surface
    role = proposal.role
    history = frame.turn - turn
    left = not history and end <= frame.predicate[1]
    right = not history and start >= frame.predicate[2]
    distance = max(0, frame.predicate[1] - end, start - frame.predicate[2]) if not history else 0
    before = frame.dialogue.texts[turn]
    offsets = frame.dialogue.offsets[turn]
    gap = before[bisect_left(offsets, end):frame.start] if left else before[frame.end:bisect_left(offsets, start)]
    context = frame.text[max(0, frame.start - 40):frame.end + 40]
    human = animate(surface)
    temporal = bool(TIME.fullmatch(surface))
    place = bool(PLACE.search(surface))
    overlap = len(set(context) & set(surface)) / len(set(surface)) if history else 0
    return {
        "prior": proposal.prior * 2 - 1,
        f"role:{role}": 1, f"frame:{proposal.frame}": 1, f"kind:{frame.kind}": 1,
        f"cue:{proposal.cue}": 1, f"kind-role:{frame.kind}:{role}": 1,
        "distance": min(1, distance / 12), "left": int(left), "right": int(right),
        "cross_clause": int(not history and bool(PUNCT.search(gap))),
        "width": min(1, len(surface) / 10), "human": int(human), "place": int(place),
        "temporal": int(temporal), "nominal": int(bool(CLASSIFIER.search(surface)) or "的" in surface),
        "pronoun": int(surface in THIRD), "passive": int(frame.passive),
        "person_role": int(human and role in {"actor", "experiencer", "recipient"}),
        "location_role": int(place and role == "location"), "time_role": int(temporal and role == "time"),
        "turn_gap": history / 4, "history": int(bool(history)), "overlap": overlap,
        "speaker_switch": int(frame.dialogue.turns[turn]["speaker"] != frame.dialogue.turns[frame.turn]["speaker"]),
        "predicate_overlap": len(set(frame.word) & set(surface)) / len(set(surface)),
        "rival": int(any(item.role == role and item.prior > proposal.prior for item in frame.options.values())),
        "question": int(bool(history and before.endswith(("?", "？")))),
    }


@lru_cache(maxsize=1)
def weights():
    return json.loads(Path(__file__).with_name("weights.json").read_text(encoding="utf-8"))


def score(frame, proposal, method):
    if method == "rules":
        return proposal.prior
    model = weights()
    logit = model["bias"] + sum(model.get(name, 0) * value for name, value in features(frame, proposal).items())
    probability = 1 / (1 + math.exp(-logit))
    if method == "lr":
        return probability
    return .6 * probability + .4 * proposal.prior


def rank(frame, method, limit):
    scored = [(score(frame, item, method), item) for item in frame.options.values()]
    scored.sort(key=lambda pair: (-pair[0], pair[1].role, pair[1].span))
    counts = Counter()
    pool = []
    for value, item in scored:
        if counts[item.role] >= limit:
            continue
        counts[item.role] += 1
        evidence = [f"frame:{item.frame}", f"predicate:{frame.kind}", f"score:{method}"]
        if item.cue:
            evidence.append(f"cue:{item.cue}")
        if item.span[0] != frame.turn:
            evidence.append(f"history:{frame.turn - item.span[0]}")
        if item.surface in THIRD:
            evidence.append("pronoun")
        pool.append({"predicate": list(item.predicate), "role": item.role, "span": list(item.span),
                     "confidence": round(value, 6), "evidence": evidence})
    return pool


def select(pool, threshold):
    """Greedy disjoint spans within one predicate, with a shared subject slot."""
    selected = []
    used = set()
    for item in pool:
        role = item["role"]
        slot = "subject" if role in {"actor", "experiencer"} else role
        if slot in used or item["confidence"] < threshold:
            continue
        turn, start, end = item["span"]
        if any(turn == other["span"][0] and start < other["span"][2] and other["span"][1] < end
               for other in selected):
            continue
        used.add(slot)
        selected.append(item)
    return selected
