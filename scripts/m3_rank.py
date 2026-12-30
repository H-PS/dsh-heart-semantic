"""Train-only group likelihood over legal antecedents and a zero-logit null."""
from collections import Counter, defaultdict
from math import exp, log

from s90_lanes.argument import link
from s90_lanes.argument.spans import animate, predicate_kind
from s90_lanes.eval.dataset import surface
from scripts.research_slots16 import fit_slots
from scripts.study_link84 import expected_roles, indexed, keys


LEARNED = ("flat", "graph")
PROJECTIONS = ("local", "guard", *LEARNED)


def features(turns, edge, arm):
    if arm not in LEARNED:
        raise ValueError("unknown ranker")
    start, end = edge.origin.source.turn, edge.target.source.turn
    same = edge.origin.source.speaker == edge.target.source.speaker
    word = surface(turns, edge.span)
    kind = predicate_kind(surface(turns, edge.frame.predicate))
    prior = min(.99, max(.01, edge.confidence))
    vector = {
        "prior_log_odds": 0. if edge.introduced else log(prior / (1. - prior)),
        "new": int(edge.introduced), "same": int(same), "distance": end - start,
        "animate": int(animate(word)), "width": min(8, len(word)),
        "question": int(turns[end]["text"].endswith(("？", "?"))),
        "role:" + edge.role: 1, "type:" + kind: 1, "pair:" + kind + ":" + edge.role: 1,
    }
    if arm == "flat":
        return vector
    supports = [frame for frame in edge.origin.frames if any(span == edge.span for _, span in frame.local)]
    roles = {role for frame in supports for role, span in frame.local if span == edge.span}
    relation = "self" if same else "peer"
    vector.update({
        "root": int(bool(supports)), "same_slot": int(edge.role in roles),
        "root_subject": int(any(edge.span in frame.subjects for frame in supports)),
        "target_subject": int(bool(edge.frame.subjects)), "target_local": len(edge.frame.local),
        "source_competition": len(edge.origin.frames), "target_competition": len(edge.target.frames),
        "direction:" + relation + ":" + edge.role: 1,
        "target_fact:" + edge.frame.factuality: 1, "negative_target": int(edge.frame.negated),
    })
    for frame in supports:
        vector["relation:" + relation + ":" + frame.factuality + ":" + edge.frame.factuality] = 1
        vector["source_kind:" + predicate_kind(surface(turns, frame.predicate)) + ":" + kind] = 1
    for role in roles:
        vector["transition:" + role + ":" + edge.role] = 1
    return vector


def fit(rows, scenes, arm):
    samples = []
    for index, (row, scene) in enumerate(zip(rows, scenes, strict=True)):
        scene.verify(row["turns"])
        truth = expected_roles(indexed(row["gold"]["events"]))
        for edge in scene.edges:
            samples.append(((index, edge.slot), features(row["turns"], edge, arm), int(edge.key in truth)))
    weights = fit_slots(samples, "equal")
    return weights, dict(samples=len(samples), groups=len({sample[0] for sample in samples}),
                         positives=sum(sample[2] for sample in samples))


def posterior(logits):
    offset = max([0., *logits])
    null = exp(-offset)
    masses = [exp(score - offset) for score in logits]
    total = null + sum(masses)
    return null / total, [mass / total for mass in masses]


def choices(turns, edges, arm, weights):
    groups = defaultdict(list)
    for edge in edges:
        vector = features(turns, edge, arm)
        score = weights["bias"] + sum(weights.get(name, 0.) * value for name, value in sorted(vector.items()))
        groups[edge.slot].append((edge, score))
    probabilities, counts = {}, Counter()
    for group in groups.values():
        null, real = posterior([score for _, score in group])
        if max(real) <= null:
            counts["null"] += 1
        elif round(max(real), 6) <= .5:
            counts["divided"] += 1
        else:
            counts["majority"] += 1
        for (edge, _), probability in zip(group, real, strict=True):
            probabilities[edge.key] = round(probability, 6)
    return probabilities, counts


def project(turns, scene, arm, weights=None):
    if arm not in PROJECTIONS or (arm in LEARNED) != (weights is not None):
        raise ValueError("wrong projection or model")
    scene.verify(turns)
    parent = scene.parent
    active = indexed(parent["events"])
    original = keys(parent["triples"])
    counters = Counter()
    if arm in LEARNED:
        probabilities, counters = choices(turns, scene.edges, arm, weights)
    elif arm == "guard":
        probabilities = {edge.key: edge.confidence if edge.key in original else 0. for edge in scene.edges}
    else:
        probabilities = {}
    pool = [item for item in parent["argument_candidates"] if item["span"][0] == item["predicate"][0]
            or (arm != "local" and tuple(item["predicate"]) not in active)]
    by_predicate = defaultdict(list)
    for (pred, role, span), confidence in probabilities.items():
        item = dict(predicate=list(pred), role=role, span=list(span), confidence=confidence)
        pool.append(item)
        by_predicate[pred].append(item)
    events, triples = [], []
    for pred, event in active.items():
        retained = [item for item in event["arguments"] if item["span"][0] == pred[0]]
        history, _, _ = link.select_links(event, by_predicate[pred])
        counters["selected"] += len(history)
        after = {(item["role"], tuple(item["span"])) for item in retained + history}
        before = {(item["role"], tuple(item["span"])) for item in event["arguments"]}
        if after != before:
            counters["changed_frames"] += 1
            additions = [dict(role=item["role"], span=item["span"], confidence=item["confidence"], status="unknown")
                         for item in history]
            event = dict(event, arguments=retained + additions, status="unknown", unresolved=True, memory_eligible=False)
        events.append(event)
        triples.extend(dict(predicate=list(pred), role=item["role"], span=item["span"]) for item in event["arguments"])
    if len(keys(pool)) != len(pool) or not keys(triples) <= keys(pool):
        raise ValueError("projection escaped its legal pool")
    if max(Counter(item[:2] for item in keys(pool)).values(), default=0) > link._LIMIT:
        raise ValueError("role cap exceeded")
    return dict(events=events, triples=triples, candidates=parent["candidates"], argument_candidates=pool), counters
