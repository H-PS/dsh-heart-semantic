"""Legacy scoring adapters for isolated, single-threaded eval workers only.

Observe real predicate proposals and the exact candidates passed to the linker.
No gold predicate queries, threshold overrides or changes to production routes.
"""
from functools import lru_cache, partial
from unittest.mock import patch

from baselines.s89_b.engine import Engine
from baselines.s89_b.ranker import MODELS as ORIGINAL
from s90_integrated.schema import validate_turns
from scripts.fit_baselines_s90 import MODELS


def _events(turns, triples, attribution):
    """Match the legacy event projection, retaining every predicted role."""
    events = {}
    for item in triples:
        p = tuple(item["predicate"])
        if p not in events:
            a = attribution.analyze_text(turns[p[0]]["text"], [list(p)])[0]
            negative = a["polarity"] == "negated"
            quoted = a["source"] in ("reported_other", "quoted_other")
            events[p] = dict(predicate=list(p), roles={}, negated=negative, quoted=quoted,
                             hypothetical="hypothetical" in a["modality"],
                             factuality="not_asserted" if negative else a["factual_commitment"])
        if item["role"] in events[p]["roles"]:
            raise ValueError("duplicate output slot")
        events[p]["roles"][item["role"]] = item["span"]
    return list(events.values())


class _Trace:
    def __init__(self, backend, base):
        self.proposed = {tuple(tri["predicate"]) for tri in base}
        self.pool = set()
        self.link = backend.featurize_link
        self.recovery = backend.propose_recovery_predicates

    def observe_link(self, item):
        ctx = item["ctx"]
        self.pool.add((tuple(ctx["pred"]), ctx["role"], tuple(item["cand"]["span"])))
        return self.link(item)

    def observe_recovery(self, turns, ti):
        items = self.recovery(turns, ti)
        self.proposed.update(tuple(item["predicate"]) for item in items)
        return items

    def output(self, turns, triples, attribution):
        if any(p not in self.proposed or s[0] > p[0] for p, r, s in self.pool):
            raise ValueError("inconsistent role trace")
        if any((tuple(t["predicate"]), t["role"], tuple(t["span"])) not in self.pool for t in triples):
            raise ValueError("output outside observed pool")
        return dict(events=_events(turns, triples, attribution), triples=triples,
                    candidates=[dict(predicate=list(p)) for p in sorted(self.proposed)],
                    argument_candidates=[dict(predicate=list(p), role=r, span=list(s))
                                         for p, r, s in sorted(self.pool)])


@lru_cache(maxsize=5)
def _load(arm):
    if arm == "local_s89":
        from joint89 import run
        from pred89 import propose
        head = propose.load_model(MODELS / "pred89/model.json")
        deps = run.load_dependencies(propose_override=partial(propose.propose, model=head))
        model = run.JointModel.load(MODELS / "fit88.json")
        return deps.core, deps, partial(run.process_dialogue, deps=deps, model=model)
    from joint88 import run
    deps = run.load_dependencies()
    if arm in ("s87", "s87_fit"):
        from link87 import rerank
        path = ORIGINAL / "S87.json" if arm == "s87" else MODELS / "link87.json"
        return rerank, deps, partial(rerank.predict_dialogue, model=rerank.Model.load(path))
    if arm not in ("s88", "s88_fit"):
        raise ValueError("unknown legacy control")
    path = ORIGINAL / "S88.json" if arm == "s88" else MODELS / "fit88.json"
    model = run.JointModel.load(path)
    return deps.core, deps, partial(run.process_dialogue, deps=deps, model=model)


def _decode(turns, arm):
    turns = validate_turns(turns)
    backend, deps, predict = _load(arm)
    base = Engine(raw=True).run(turns)[0]["triples"]
    trace = _Trace(backend, base)
    # The two old linkers import the same hooks under different namespaces.
    # Restrict observation to one request inside its dedicated eval process.
    with patch.object(backend, "featurize_link", trace.observe_link):
        if arm == "local_s89":
            triples, audit = predict(turns, base)
            trace.proposed = set(map(tuple, audit["predicates"]))
        else:
            with patch.object(backend, "propose_recovery_predicates", trace.observe_recovery):
                triples, _ = predict(turns, base)
    return trace.output(turns, triples, deps.attribution)


s87 = partial(_decode, arm="s87")
s88 = partial(_decode, arm="s88")
s87_fit = partial(_decode, arm="s87_fit")
s88_fit = partial(_decode, arm="s88_fit")
local_s89 = partial(_decode, arm="local_s89")
