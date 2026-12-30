"""Rank the bounded fusion pool before assigning active historical boundaries."""
from bisect import bisect_left
import json

from s90_integrated.schema import utf16_offsets
from s90_lanes.ranking import coefficients, fit, probability
from s90_lanes.research.spans import COMPLEMENTS, PARTICLES, PROTECTED, select_intervals


def vectors(turns, candidates):
    offsets = [utf16_offsets(turn["text"]) for turn in turns]
    for item in candidates:
        turn, lower, upper = item["span"]
        text = turns[turn]["text"]
        start = bisect_left(offsets[turn], lower)
        end = bisect_left(offsets[turn], upper)
        word = text[start:end]
        left = text[start - 1] if start else "^"
        right = text[end:end + 1] or "$"
        features = {
            "seed": item["score"], "protected": int(bool(PROTECTED.search(word))),
            "first_turn": int(not turn), "short": int(len(text) <= 5),
            "clause_start": int(left in "^，。！？、；：,:;!?“"),
            "clause_end": int(right in "$，。！？、；：,:;!?”"),
            "aspect": int(right in "着了过"), "modal": int(right in "呢吗吧啊呀"),
            "after_particle": int(left in PARTICLES), "before_particle": int(right in PARTICLES),
            "complement": int(len(word) > 1 and word[-1] in COMPLEMENTS),
            "width:" + str(len(word)): 1, "kind:" + item["kind"]: 1,
            "left:" + left: 1, "right:" + right: 1,
            "initial:" + word[0]: 1, "final:" + word[-1]: 1,
        }
        features.update(("cue:" + cue, 1) for cue in item["evidence"])
        yield features


def rescore(turns, candidates):
    weights = coefficients("predicate_rank")
    scored = []
    for item, features in zip(candidates, vectors(turns, candidates), strict=True):
        score = probability(weights, features)
        scored.append({"predicate": item["span"], "confidence": score})
    active = {tuple(row["predicate"]) for row in select_intervals(scored, .5)}
    for item, prediction in zip(candidates, scored, strict=True):
        evidence = [cue for cue in item["evidence"] if cue != "fusion:alternative"]
        evidence.append("rank:predicate-v3")
        score = prediction["confidence"]
        if tuple(item["span"]) not in active:
            score = min(score, .45)
            evidence.append("fusion:alternative")
        yield dict(item, score=round(score, 6), evidence=evidence)


def train():
    from s90_lanes.eval.dataset import read_rows
    from .api import predict_candidates

    features, labels = [], []
    for row in read_rows("train"):
        gold = {tuple(event["predicate"]) for event in row["gold"]["events"]}
        candidates = predict_candidates(row["turns"], rerank=False)
        features.extend(vectors(row["turns"], candidates))
        labels.extend(int(tuple(item["span"]) in gold) for item in candidates)
    return fit(features, labels, positive_cost=2.)


if __name__ == "__main__":
    print(json.dumps(train(), ensure_ascii=False, sort_keys=True, indent=2))
