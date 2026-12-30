"""Bounded predicate spans from the frozen typed BIO model, opt-in only."""
from heapq import nlargest
from math import exp

from s90_integrated.schema import SCHEMA, provenance, utf16_offsets, validate_result, validate_turns
from s90_lanes.argument.spans import CLASSIFIER, PERSON, TIME
from s90_lanes.research.spans import BOUNDARY

from . import bio_guard, fusion, window
from .model import _kind_for_surface


_WIDTH = 3
_PER_RUN = 4
_ROUTE = "predicate-endpoints"


def _runs(text):
    for run in BOUNDARY.finditer(text):
        if run[0] not in fusion._BOUNDED and not fusion._INTERJECTION.fullmatch(run[0]):
            yield run.span()


def _anchors(t, text):
    """Local edge evidence only. Do not decode a segmentation or require a known verb."""
    offsets = utf16_offsets(text)
    protected = {i for pattern in (PERSON, TIME, CLASSIFIER)
                 for m in pattern.finditer(text) for i in range(*m.span())}
    cues = {m.end() for pattern in (PERSON, TIME, fusion._CUES) for m in pattern.finditer(text)}
    for lo, hi in _runs(text):
        for i in range(lo, hi):
            for j in range(i + 1, min(i + _WIDTH, hi) + 1):
                if j - 1 in protected:
                    break
                score = fusion._rank(text, i, j, lo, hi, cues, {})
                if score >= .26:
                    yield dict(span=[t, offsets[i], offsets[j]], score=score,
                               evidence=[] if score >= .5 else [bio_guard.ALTERNATIVE])


def _marginals(rows, model):
    """Sum over all legal paths containing exactly BP IP* at each interval.

    Reuse each forward normalizer in the backward pass. A segment ending
    at j must exit to a state other than IP, even at the width limit.
    """
    tags, scale = model["tags"], model["scale"]
    begin, inside = tags.index("BP"), tags.index("IP")
    incoming = bio_guard.incoming(tags, model["transitions"])
    edges = [[(src, exp(w / scale)) for src, w in group] for group in incoming]
    extend = dict(edges[inside])
    starts, emissions = [], []
    for row in rows:
        peak = max(row)
        weights = [exp((w - peak) / scale) for w in row]
        if starts:
            prior = [sum(alpha[src] * w for src, w in group) for group in edges]
        else:
            prior = [not tag.startswith("I") for tag in tags]
        normalizer = sum(p * w for p, w in zip(prior, weights, strict=True))
        scaled = [w / normalizer for w in weights]
        emissions.append(scaled)
        alpha = [p * w for p, w in zip(prior, scaled, strict=True)]
        starts.append(alpha[begin])

    tail = [1.] * len(tags)
    exits = [(1., 1.)] * len(starts)
    for j in range(len(starts) - 1, 0, -1):
        previous = [0.] * len(tags)
        for dest, group in enumerate(edges):
            if dest != inside:
                suffix = emissions[j][dest] * tail[dest]
                for src, w in group:
                    previous[src] += w * suffix
        exits[j - 1] = previous[begin], previous[inside]
        for src, w in extend.items():
            previous[src] += w * emissions[j][inside] * tail[inside]
        tail = previous

    for i, mass in enumerate(starts):
        yield mass * exits[i][0], i, i + 1
        state = begin
        for j in range(i + 1, min(i + _WIDTH, len(starts))):
            mass *= extend[state] * emissions[j][inside]
            yield mass * exits[j][1], i, j + 1
            state = inside


def _pairs(text, offsets, anchors, series, model, *, cue_budget):
    cues = {tuple(a["span"][1:]): a["score"] for a in anchors}
    starts = {a for a, b in cues}
    ends = {b for a, b in cues}
    rows = bio_guard._emissions(series, model["weights"], len(model["tags"]))
    masses = {(i, j): p for p, i, j in _marginals(rows, model)}
    for lo, hi in _runs(text):
        options = []
        for i in range(lo, hi):
            for j in range(i + 1, min(i + _WIDTH, hi) + 1):
                mass = masses[i, j]
                left, right = offsets[i], offsets[j]
                # Strong typed spans need no cues. Weak ones need both boundaries,
                # which can come from different local edges.
                if mass < .5 and (left not in starts or right not in ends):
                    continue
                # Use cue strength only for admission, never to assert an event.
                priority = mass + (cues.get((left, right), 0.) if cue_budget else 0.)
                options.append((mass >= .5, priority, mass, i, j))
        yield from nlargest(_PER_RUN, options)


def predict_candidates(turns, *, cue_budget=True):
    clean = validate_turns(turns)
    first = max(0, len(clean) - window.HORIZON)
    replay = range(first - first % window.HORIZON, len(clean))
    anchors = {t: list(_anchors(t, clean[t]["text"])) for t in replay}
    pool = [item for group in anchors.values() for item in group]
    model = bio_guard.load_model()
    carry = 0
    candidates = []
    for t, series in enumerate(bio_guard.features(clean, pool, selected=replay)):
        if not series:
            continue
        text = clean[t]["text"]
        offsets = utf16_offsets(text)
        pairs = _pairs(text, offsets, anchors[t], series, model, cue_budget=cue_budget)
        best = nlargest(fusion._PER_TURN, pairs)
        count, carry = window.admit(t, len(best), carry)
        if t < first:
            continue
        for _, _, score, i, j in best[:count]:
            evidence = ["endpoints", "typed-bio"]
            if score < .5:
                evidence.append(bio_guard.ALTERNATIVE)
            candidates.append(dict(span=[t, offsets[i], offsets[j]], score=score,
                                   kind=_kind_for_surface(text[i:j]), evidence=evidence))
    return sorted(candidates, key=lambda item: item["span"])


def _decode(turns, *, cue_budget):
    """Explicit eval predictor. Reuse the engine's argument, history and joint stages."""
    from s90_lanes.argument.api import predict_arguments
    from s90_lanes.crossturn.api import resolve
    from s90_lanes.integration.api import _result, _seed_events
    from s90_lanes.joint import api as joint

    clean = validate_turns(turns)
    proposals = predict_candidates(clean, cue_budget=cue_budget)
    if proposals:
        arguments = predict_arguments(clean, proposals)
        context = resolve(clean, _seed_events(proposals, arguments))
        result = _result(joint.decode(clean, proposals, arguments, context, rank_links=True), clean)
    else:
        # The joint stage has its own fallback proposer on empty input.
        result = dict(schema=SCHEMA, events=[], triples=[], entities=[], candidates=[],
                      argument_candidates=[], diagnostics={})
    route = _ROUTE if cue_budget else _ROUTE + "-mass-only"
    origin = provenance(route, commit="endpoints-v1", artifact=bio_guard.MODEL_SHA256, mode="shadow")
    result["provenance"] = origin
    result["diagnostics"].update(route=route, mode="shadow", predicate_proposals=len(proposals))
    for item in result["candidates"]:
        item["provenance"] = origin.copy()
    return validate_result(result, clean)


def decode(turns):
    return _decode(turns, cue_budget=True)


def decode_mass_only(turns):
    """Control for the budget policy with identical features and joint thresholds."""
    return _decode(turns, cue_budget=False)
