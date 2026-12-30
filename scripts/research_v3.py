"""Ablate proposal replacement and nullable antecedents on train/dev only.

Run python -B -m scripts.research_v3 at the research checkpoint.
The experiment changes only process-local predictor references, never files.
"""
from collections import Counter, defaultdict
import hashlib
import json
import resource
from statistics import median
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.argument.api import predict_arguments
from s90_lanes.argument.spans import CLASSIFIER, PLACE, TIME, animate
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.predicate.api import predict_candidates
from s90_lanes.predicate.rescore import vectors
from s90_lanes.ranking import coefficients, fit, probability
from s90_lanes.research.spans import select_intervals


def proposals(turns, mode):
    if mode in {"fusion", "rank"}:
        return predict_candidates(turns, rerank=mode == "rank")
    if mode not in {"mean", "union"}:
        raise ValueError(mode)
    items = predict_candidates(turns, rerank=False)
    scored = []
    for item, features in zip(items, vectors(turns, items), strict=True):
        model = probability(coefficients("predicate_rank"), features)
        score = max(model, item["score"]) if mode == "union" else (model + item["score"]) / 2
        scored.append(dict(predicate=item["span"], confidence=score))
    active = {tuple(c["predicate"]) for c in select_intervals(scored, .5)}
    output = []
    for item, score in zip(items, scored, strict=True):
        cues = [cue for cue in item["evidence"] if cue != "fusion:alternative"]
        value = score["confidence"]
        if tuple(item["span"]) not in active:
            value = min(value, .45)
            cues.append("fusion:alternative")
        output.append(dict(item, evidence=cues, score=round(value, 6)))
    return output


def gold(row):
    return {(tuple(e["predicate"]), role, tuple(span))
            for e in row["gold"]["events"] for role, span in e["roles"].items()}


def key(a):
    return tuple(a["predicate"]), a["role"], tuple(a["span"])


def links(turns, candidates, arguments):
    """Score existing 4-turn proposals, conditioning on locally supported mentions."""
    raw = [turn["text"].encode("utf-16-le") for turn in turns]
    scores = {tuple(c["span"]): c["score"] for c in candidates}
    support = defaultdict(set)
    for item in arguments:
        p, role, s = key(item)
        if p[0] == s[0] and scores[p] >= .5 and item["confidence"] >= .5:
            support[s].add(role)
    for item in arguments:
        p, role, s = key(item)
        if p[0] == s[0]:
            continue
        if not 0 < p[0] - s[0] <= 4:
            raise ValueError("out-of-window antecedent")
        mention = raw[s[0]][2*s[1]:2*s[2]].decode("utf-16-le")
        current = turns[p[0]]["text"]
        previous = turns[s[0]]["text"]
        features = {
            "prior": item["confidence"], "predicate": scores[p], "distance": p[0]-s[0],
            "same_speaker": int(turns[p[0]]["speaker"] == turns[s[0]]["speaker"]),
            "left_edge": int(s[1] == 0), "right_edge": int(s[2]*2 == len(raw[s[0]])),
            "predicate_initial": int(p[1] == 0), "length": min(8, len(mention)),
            "source_question": int(previous.endswith(("?", "？"))),
            "current_question": int(current.endswith(("?", "？"))),
            "human": int(animate(mention)), "place": int(bool(PLACE.search(mention))),
            "number": int(bool(CLASSIFIER.search(mention))), "time": int(bool(TIME.search(mention))),
            "subject": int(role in {"actor", "experiencer"}), "role:" + role: 1,
            "speaker_pronoun": int("我" in mention or "你" in mention),
            "supported": int(bool(support[s])), "role_match": int(role in support[s]),
        }
        features.update((cue, 1) for cue in item["evidence"] if cue.startswith(("predicate:", "frame:")))
        yield item, features


def train_links(variant):
    if variant not in {"nullable", "balanced", "active", "conditional"}:
        raise ValueError(variant)
    features, labels = [], []
    for row in read_rows("train"):
        turns = row["turns"]
        candidates = proposals(turns, "fusion")
        arguments = predict_arguments(turns, candidates)
        expected = gold(row)
        predicates = {tuple(e["predicate"]) for e in row["gold"]["events"]}
        for item, vector in links(turns, candidates, arguments):
            # Only training data are conditioned. Inference receives turns alone.
            if variant == "active" and vector["predicate"] < .5:
                continue
            if variant == "conditional" and tuple(item["predicate"]) not in predicates:
                continue
            features.append(vector)
            labels.append(int(key(item) in expected))
    cost = 2. if variant == "nullable" else (len(labels)-sum(labels))/sum(labels)
    return fit(features, labels, positive_cost=cost), len(features), sum(labels)


def nullable(turns, candidates, weights):
    # Keep every proposal visible. Zero loses to the null option for these
    # history roles in this joint implementation. Verify this after decoding.
    pool = predict_arguments(turns, candidates)
    for item, features in links(turns, candidates, pool):
        score = probability(weights, features)
        item["confidence"] = score if score >= .5 else 0.
    return pool


def history_errors(rows, results):
    fn, fp = Counter(), Counter()
    for row, result in zip(rows, results, strict=True):
        expected = {k for k in gold(row) if k[0][0] > k[2][0]}
        detected = {tuple(e["predicate"]) for e in result["events"]}
        events = {tuple(e["predicate"]) for e in row["gold"]["events"]}
        slots = {k[:2] for k in expected}
        pool = {key(a) for a in result["argument_candidates"]}
        pred = {key(a) for a in result["triples"] if a["predicate"][0] > a["span"][0]}
        for item in expected - pred:
            fn["predicate" if item[0] not in detected else "pool" if item not in pool else "choice"] += 1
        for item in pred - expected:
            fp["predicate" if item[0] not in events else "span" if item[:2] in slots else "extra"] += 1
    return {"fn": fn, "fp": fp}


def trial(rows, mode, weights=None, *, by_family=None):
    results, cpu = [], []
    arg = predict_arguments if weights is None else lambda t, c: nullable(t, c, weights)
    with patch("s90_lanes.predicate.api.predict_engine_candidates", lambda turns: proposals(turns, mode)), \
            patch("s90_lanes.argument.api.predict_arguments", arg):
        for row in rows:
            start = process_time_ns()
            result = analyze_dialogue(row["turns"], {"mode": "candidate"})
            cpu.append((process_time_ns() - start) / 1e6)
            if result["diagnostics"]["errors"] or result["diagnostics"]["selected"] != "candidate":
                raise RuntimeError("degraded experiment")
            if weights is not None:
                vetoed = {key(a) for a in result["argument_candidates"] if not a["confidence"]}
                if vetoed.intersection(map(key, result["triples"])):
                    raise RuntimeError("null link selected")
            results.append(result)
    m = score_all(rows, results)
    if by_family is not None:
        for family in sorted({row["family"] for row in rows}):
            indices = [i for i, row in enumerate(rows) if row["family"] == family]
            by_family[family] = score_all([rows[i] for i in indices], [results[i] for i in indices])
    report = {k: m[k] for k in ("predicate_candidates_hit", "predicate_hit", "predicate_predicted",
              "argument_oracle_hit", "role_hit", "role_predicted", "role_f1", "historical_role_hit",
              "historical_role_predicted", "complete_event_accuracy", "strict_complete_event_accuracy",
              "refusal_rate", "role_misses")}
    return dict(report, history=history_errors(rows, results), daily=m["by_domain"]["daily"]["role_f1"],
                cpu_p50=median(cpu), cpu_p95=sorted(cpu)[(95*len(cpu)-1)//100])


def main():
    rows = read_rows("dev")
    if {r["family"] for r in rows} & {r["family"] for r in read_rows("train")}:
        raise RuntimeError("train/dev family overlap")
    models = {}
    for mode in ("nullable", "balanced", "active", "conditional"):
        start = process_time_ns()
        models[mode], total, hits = train_links(mode)
        payload = json.dumps(models[mode], sort_keys=True, ensure_ascii=False).encode()
        print(json.dumps(dict(mode=mode, training_cpu_ms=(process_time_ns()-start)/1e6, positives=hits,
                              total=total, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())))
    analyze_dialogue(rows[0]["turns"], {"mode": "candidate"})
    baseline, conditional = {}, {}
    for mode in ("fusion", "rank", "union", "mean", *models):
        output = {"fusion": baseline, "conditional": conditional}.get(mode)
        result = trial(rows, "fusion" if mode in models else mode, models.get(mode), by_family=output)
        print(json.dumps(dict(mode=mode, **result)))
    for metric in ("role_f1", "historical_role_hit", "historical_role_predicted", "strict_complete_event_accuracy"):
        differences = [conditional[k][metric]-baseline[k][metric] for k in baseline]
        print(json.dumps(dict(metric=metric, up=sum(x > 0 for x in differences),
                              down=sum(x < 0 for x in differences), equal=differences.count(0))))
    print(json.dumps({"peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))


if __name__ == "__main__":
    main()
