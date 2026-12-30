"""Explicit, offline S88 and refitted local S89 controls for the public evaluator.

No dependency loader, global observation hooks or default weight lookup. In
particular these predictors never substitute for the stage-0 snapshot routes.
"""
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

from attribution87 import annotate
from baselines.s89_b.engine import Engine
from joint88 import run as joint88
from joint89 import run as joint89
from link87 import core
from mention88.mentions import augment
from pred89 import propose

from .decoder import LOCAL_COMMIT, RouteUnavailable
from .schema import SCHEMA, ContractError, provenance, validate_result, validate_span, validate_turns

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "baselines/s89_b/models/S88.json"
FIT = "artifacts/baselines_s90/fit88.json"
LINK = "artifacts/baselines_s90/link87.json"
HEAD = "artifacts/baselines_s90/pred89/model.json"
WEIGHTS = {
    ORIGINAL: "a420f57d112374dc26fc0abda52bca0fbe187e56b4ee1994f169d78440592538",
    FIT: "0073a12f9c233b3d284da074a6c19af0ab374926bea5318554795b4bd79bf528",
    LINK: "731da5a0f89ca3e38fe11eb537a9ca8e36ed1dc66386c7c4074d4b9c0755896e",
    HEAD: "7ec80b329ed29d0ad842189a4457973f4c446acc1d5f2af4ae28077c7e155af1",
}
MODELS = {"s88_original": (ORIGINAL,), "local_s89_fit88": (FIT, HEAD),
          "local_s89_link87": (LINK, HEAD)}


def _read(name):
    """Validate exactly the bytes used for this request, even after a previous success."""
    path = ROOT / name
    try:
        if path.resolve(strict=True) != path or not path.is_file():
            raise RouteUnavailable(f"invalid baseline file: {name}")
        data = path.read_bytes()
    except OSError as exc:
        raise RouteUnavailable(f"unavailable baseline file: {name}") from exc
    if sha256(data).hexdigest() != WEIGHTS[name]:
        raise RouteUnavailable(f"changed baseline file: {name}")
    return json.loads(data)


def _coords(span):
    # Before set insertion: False, 0.0 and 0 would otherwise collapse.
    if not isinstance(span, (tuple, list)) or len(span) != 3 or any(type(n) is not int for n in span):
        raise ContractError("invalid baseline coordinates")
    return tuple(span)


class _LinkTrace:
    """Observe only this dialogue's calls from joint88/89, including losing links."""

    def __init__(self, base):
        self.proposed = {_coords(item["predicate"]) for item in base}
        self.pool = set()

    def __getattr__(self, name):
        return getattr(core, name)

    def featurize_link(self, item):
        ctx = item["ctx"]
        self.pool.add((_coords(ctx["pred"]), ctx["role"], _coords(item["cand"]["span"])))
        return core.featurize_link(item)

    def propose_recovery_predicates(self, turns, ti):
        proposals = core.propose_recovery_predicates(turns[:ti+1], ti)
        self.proposed.update(_coords(row["predicate"]) for row in proposals)
        return proposals


def _frame(turns, predicate, origin):
    attr = annotate.analyze_text(turns[predicate[0]]["text"], [predicate])[0]
    negated = attr["polarity"] == "negated"
    status = "not_asserted" if negated else attr["factual_commitment"]
    return dict(predicate=predicate, arguments=[], status=status, factuality=status,
                negated=negated, quoted=attr["source"] in ("reported_other", "quoted_other"),
                hypothetical="hypothetical" in attr["modality"], confidence=0.0,
                provenance=origin.copy())


def _result(turns, route, trace, triples, upstream):
    weights = {name: WEIGHTS[name] for name in MODELS[route]}
    origin = provenance(route, commit=LOCAL_COMMIT, artifact="+".join(weights), mode="baseline")

    def candidate(p, **fields):
        return dict(predicate=list(p), status="candidate", confidence=0.0, provenance=origin.copy(), **fields)

    pool = []
    for p, role, span in sorted(trace.pool):
        if _coords(p) not in trace.proposed or span[0] > p[0] or role not in ("actor", "theme"):
            raise ContractError("invalid observed link")
        pool.append(candidate(p, role=role, span=validate_span(span, turns)))
    events = {}
    links = []
    seen = set()
    for item in triples:
        p = tuple(validate_span(item["predicate"], turns))
        span = validate_span(item["span"], turns)
        role = item["role"]
        if (p, role) in seen or (p, role, tuple(span)) not in trace.pool:
            raise ContractError("duplicate or unobserved baseline output")
        seen.add((p, role))
        if p not in events:
            events[p] = _frame(turns, list(p), origin)
        frame = events[p]
        score = item["confidence"]
        frame["confidence"] = max(frame["confidence"], score)
        frame["arguments"].append(dict(role=role, span=span, confidence=score,
                                        status=frame["status"], provenance=origin.copy()))
        links.append(dict(item, provenance=origin.copy()))
    diagnostics = dict(route=route, mode="baseline", weights=weights,
                       upstream="Engine(raw=True)", base_triples=upstream)
    return validate_result(dict(schema=SCHEMA, provenance=origin, events=list(events.values()),
                                candidates=[candidate(p) for p in sorted(trace.proposed)],
                                argument_candidates=pool, triples=links, entities=[],
                                diagnostics=diagnostics), turns)


def _decode(turns, route):
    turns = validate_turns(turns)
    joint = joint88 if route == "s88_original" else joint89
    model = joint.JointModel(_read(MODELS[route][0]))
    base = Engine(raw=True).run(turns)[0]["triples"]
    trace = _LinkTrace(base)
    deps = SimpleNamespace(core=trace, attribution=annotate, augment=augment)
    if joint is joint89:
        head = _read(HEAD)
        if head["feature_names"] != propose.F.FEATURES or head["gate_feature_names"] != propose.F.GATE_FEATURES:
            raise RouteUnavailable("pred89 feature layout changed")
        deps.propose = partial(propose.propose, model=head)
    triples, audit = joint.process_dialogue(turns, base, deps, model)
    if joint is joint89:
        trace.proposed = set(map(_coords, audit["predicates"]))
    return _result(turns, route, trace, triples, len(base))


def s88_original(turns):
    return _decode(turns, "s88_original")


def local_s89_fit88(turns):
    return _decode(turns, "local_s89_fit88")


def local_s89_link87(turns):
    return _decode(turns, "local_s89_link87")
