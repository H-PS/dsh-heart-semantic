"""S90 role-pool adapter and exact predicate/role/span coverage diagnostics."""
from __future__ import annotations

from collections import Counter

from s90_integrated.schema import ContractError, ROLES, validate_span, validate_turns

from .rank import rank, select
from .spans import Dialogue, Frame


def _infer(turns, candidates, *, method="hybrid", mode="pool", max_per_role=4,
           history_window=4, threshold=.5, **kw):
    if method not in {"rules", "lr", "hybrid"} or mode not in {"pool", "selected"}:
        raise ValueError("unknown method or mode")
    if type(max_per_role) is not int or not 1 <= max_per_role <= 8:
        raise ValueError("max_per_role must be in [1, 8]")
    if type(history_window) is not int or not 0 <= history_window <= 8:
        raise ValueError("history_window must be in [0, 8]")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    dialogue = Dialogue(turns, candidates)
    output = []
    raw = set()
    for predicate in dialogue.predicates:
        frame = Frame(dialogue, predicate)
        raw.update((item.predicate, item.role, item.span) for item in frame.generate(history_window))
        pool = rank(frame, method, max_per_role)
        output.extend(pool if mode == "pool" else select(pool, threshold))
    return output, raw, set(dialogue.predicates)


def predict_arguments(turns: list[dict], candidates: list[dict], *, bind_slots=True,
                      max_per_role=4, **kw) -> list[dict]:
    """Count grammatical offers toward each predicate's role limit in pool mode."""
    arguments = _infer(turns, candidates, max_per_role=max_per_role, **kw)[0]
    if (bind_slots and kw.get("mode", "pool") == "pool"
            and any("rank:competition" in c.get("evidence", ()) for c in candidates)):
        from s90_lanes.integration.bindings import _offer_roles

        return _offer_roles(turns, candidates, arguments, max_per_role=max_per_role)
    return arguments


def _triple(item, turns):
    if item["role"] not in ROLES:
        raise ContractError("unknown argument role")
    return (tuple(validate_span(item["predicate"], turns)), item["role"], tuple(validate_span(item["span"], turns)))


def _gold(row, turns):
    gold = row.get("gold", row)
    if isinstance(gold, list):
        is_events = gold and ("arguments" in gold[0] or "roles" in gold[0])
        gold = {"events" if is_events else "triples": gold}
    if "events" not in gold and "triples" not in gold:
        raise ValueError("expected gold events or triples")
    triples = {_triple(item, turns) for item in gold.get("triples", [])}
    for event in gold.get("events", []):
        roles = event.get("roles", {})
        if not isinstance(roles, dict):
            raise ContractError("expected a role-to-span mapping")
        for role, span in roles.items():
            triples.add(_triple(dict(predicate=event["predicate"], role=role, span=span), turns))
        for argument in event.get("arguments", []):
            triples.add(_triple({**argument, "predicate": event["predicate"]}, turns))
    return triples


def _summary(counts):
    total = sum(counts.values())
    ratio = counts["hit"] / total if total else 0.0
    return {"gold": total, "hit": counts["hit"], "coverage": round(ratio, 6),
            **{name: counts[name] for name in ("missing_predicate", "missing_span", "wrong_role", "pruned")}}


def oracle_coverage(rows: list[dict]) -> dict:
    """Score supplied pools or regenerate; absent predicate lists condition on gold predicates only."""
    totals = Counter()
    history = Counter()
    roles = {role: Counter() for role in sorted(ROLES)}
    conditioned = 0
    for row in rows:
        turns = validate_turns(row["turns"])
        expected = _gold(row, turns)
        if "candidates" in row:
            candidates = row["candidates"]
        else:
            conditioned += 1
            candidates = [{"span": predicate} for predicate in sorted({item[0] for item in expected})]
        if "argument_candidates" in row:
            offered = set(Dialogue(turns, candidates).predicates)
            pool = {_triple(item, turns) for item in row["argument_candidates"]}
            raw = pool
        else:
            output, raw, offered = _infer(turns, candidates)
            pool = {_triple(item, turns) for item in output}
        spans = {(predicate, span) for predicate, role, span in raw}
        for triple in expected:
            predicate, role, span = triple
            if predicate not in offered:
                bucket = "missing_predicate"
            elif triple in pool:
                bucket = "hit"
            elif triple in raw:
                bucket = "pruned"
            elif (predicate, span) in spans:
                bucket = "wrong_role"
            else:
                bucket = "missing_span"
            totals[bucket] += 1
            roles[role][bucket] += 1
            if span[0] < predicate[0]:
                history[bucket] += 1
    return {**_summary(totals), "rows": len(rows), "conditioned_rows": conditioned,
            "history": _summary(history), "by_role": {role: _summary(counts) for role, counts in roles.items()}}
