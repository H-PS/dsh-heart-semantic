"""Read-only, single-process hooks for the frozen B engine's real branch objects."""
from __future__ import annotations

from unittest.mock import patch

from baselines.s89_b import engine, memory
from s90_integrated.schema import span_key, validate_span


def capture(turns, ranker):
    """Observe pre-option source inputs and actual slots before path selection.

    Engine.run updates its output pools by reference to the winning branch's
    per-predicate maps. Keep these maps alive until after decoding. A losing
    branch can have exactly the same predicate, options and fixed slots.
    """
    decode, options = engine.decode_path, memory.argument_options
    branches = []
    gates = []

    def observe_gate(state, utterance, ref, kind, raw, blocked=False):
        history = state.people if kind == memory.PERSON else state.things
        result = options(state, utterance, ref, kind, raw, blocked)
        gates.append(dict(local=ref.span if ref else None, history=[x.span for x in history],
                          blocked=bool(blocked), ambiguous=bool(state.ambiguous),
                          retained=[x.ref.span for x in result if x.ref]))
        return result

    def traced(state, utterance, path, ranker=None, raw=False, collect=None):
        observations = []
        branch = len(branches)

        def observe(cue, predicate, slots, candidates, branch_state, turn):
            if len(gates) != 2:
                raise ValueError("unexpected B argument option call count")
            slot_inputs = dict(zip((slots.principal, "theme"), gates, strict=True))
            gates.clear()
            offered = []
            for role, values in ((slots.principal, slots.subjects), ("theme", slots.objects)):
                offered.extend(dict(role=role, span=opt.ref.span, origin=opt.origin)
                               for opt in values if opt.ref)
            observations.append(dict(
                branch=branch, predicate=predicate, options=offered,
                fixed={role: ref.span for role, ref in slots.fixed.items()},
                source_filter=slot_inputs, flags=dict(slots.flags), source_span=slots.source_span,
                candidate_count=len(candidates),
            ))
            if collect is not None:
                collect(cue, predicate, slots, candidates, branch_state, turn)

        result = decode(state, utterance, path, ranker, raw, observe)
        branches.append((observations, result[3], result[2]))
        return result

    with patch.object(memory, "argument_options", observe_gate), patch.object(engine, "decode_path", traced):
        raw, pools = engine.Engine(ranker).run(turns)
    captures = []
    for observations, branch_pool, events in branches:
        for item in observations:
            p = item["predicate"]
            item["winner"] = pools.get(p) is branch_pool[p]
            item["selected"] = any(e["predicate"] == p and any(e is x for x in raw["events"]) for e in events)
            if item["selected"] and not item["winner"]:
                raise ValueError("selected event did not belong to winning pool")
            captures.append(item)
    if gates or sum(c["winner"] for c in captures) != len(pools):
        raise ValueError("unmatched B gate or branch")
    return raw, pools, captures


def observe_scene(turns, result, raw, captures):
    """Verify independent proposal, generation, event, projected triple and pool observations."""
    offered = {span_key(x["predicate"]) for x in raw["candidates"]}
    selected = {span_key(x["predicate"]) for x in raw["events"]}
    if offered != {span_key(x["predicate"]) for x in result["candidates"]}:
        raise ValueError("proposal projection changed")
    if selected != {span_key(x["predicate"]) for x in result["events"]}:
        raise ValueError("selected event projection changed")
    if selected != {item["predicate"] for item in captures if item["selected"]}:
        raise ValueError("selected event missing its winning capture")
    observed = {}
    all_branches = set()
    pre = set()
    for item in captures:
        p = item["predicate"]
        validate_span(p, turns)
        if p not in offered:
            raise ValueError("branch has no predicate proposal")
        if item["source_span"] is not None:
            validate_span(item["source_span"], turns)
        for role, gate in item["source_filter"].items():
            for span in gate["history"] + ([gate["local"]] if gate["local"] else []):
                validate_span(span, turns)
                pre.add((p, role, span))
            if gate["blocked"] and gate["retained"]:
                raise ValueError("blocked source retained an option")
            if gate["retained"] != [x["span"] for x in item["options"] if x["role"] == role]:
                raise ValueError("source filter and options disagree")
        generated = [(x["role"], x["span"], x["origin"]) for x in item["options"]]
        generated.extend((role, span, "fixed") for role, span in item["fixed"].items())
        for role, span, origin in generated:
            validate_span(span, turns)
            triple = p, role, span
            all_branches.add(triple)
            if item["winner"]:
                observed[triple] = dict(branch=item["branch"], origin=origin, selected=item["selected"])
    pool = {(span_key(x["predicate"]), x["role"], span_key(x["span"])) for x in result["argument_candidates"]}
    if pool != {t for t, v in observed.items() if v["origin"] != "fixed"}:
        raise ValueError("winning option pool differs from reported pool")
    events = {(span_key(e["predicate"]), role, span_key(span))
              for e in raw["events"] for role, span in e["roles"].items()}
    arguments = {(span_key(e["predicate"]), a["role"], span_key(a["span"]))
                 for e in result["events"] for a in e["arguments"]}
    final = {(span_key(x["predicate"]), x["role"], span_key(x["span"])) for x in result["triples"]}
    if events != final or arguments != final:
        raise ValueError("projected roles differ from winning event")
    untraced = {t for t in final if t not in observed or not observed[t]["selected"]}
    if untraced:
        raise ValueError("final triple lacks exact winning generation record")
    return dict(offered=offered, selected=selected, pre=pre, all_branches=all_branches,
                observed=observed, pool=pool, final=final)
