"""One-pass projection of the local joint88 decoder into the S90 contract."""
from __future__ import annotations


def _event(turns, pred, index, attr, origin):
    """Lift attribution87's turn-local evidence into dialogue coordinates."""
    from link87 import surface
    from s90_integrated.schema import validate_span

    polarity = attr["polarity"]
    negated = polarity == "negated"
    status = attr["factual_commitment"]
    if negated and status == "asserted":
        status = "not_asserted"
    evidence = {}
    for item in attr["evidence"]:
        kind = {"negation": "negated", "quotation": "quoted"}.get(item["kind"], item["kind"])
        span = validate_span([pred[0], *item["span"]], turns)
        evidence.setdefault(kind, []).append(span)
    return dict(
        id=f"joint88:e{index}", predicate=list(pred), lemma=surface(turns, pred),
        arguments=[], status=status, factuality=status, confidence=0.0,
        source=attr["source"], negated=negated,
        quoted=attr["source"] in ("reported_other", "quoted_other"),
        hypothetical="hypothetical" in attr["modality"], unresolved=status == "unknown",
        memory_eligible=False, provenance=origin.copy(),
        attribution=dict(polarity=polarity, modality=attr["modality"],
                         factual_commitment=attr["factual_commitment"], evidence=evidence),
    )


def _link_key(row):
    return tuple(row["predicate"]), row["role"], tuple(row["span"])


def decode(turns: list[dict], base_rows: list[dict] | dict | None = None, *,
           enable_recovery: bool = True, model=None) -> dict:
    """Return a JSON-safe heart.semantic.v1 result for local actor/theme links.

    Supply triples or an upstream result. Without them only predicate recovery
    can create events. All spans are [turn, start, end], zero-based UTF-16
    code units in the unmodified turn, start inclusive and end exclusive.
    Both triples and event arguments carry the selected span, is_history
    and, for third-person queries, the original role's mention_span.
    The packaged S88 fit is used unless the caller supplies a reusable
    joint88.run.JointModel.
    """
    from link87 import prepare_links
    from s90_integrated.schema import SCHEMA, ContractError, provenance, validate_result
    from . import run

    clean, rows = prepare_links(turns, base_rows)
    if not isinstance(enable_recovery, bool):
        raise ContractError("enable_recovery must be boolean")
    if model is not None and not isinstance(model, run.JointModel):
        raise ContractError("model must be a joint88.run.JointModel")

    # Leave default loading to process_dialogue, as in run_file and the CLI.
    artifact = run.DEFAULT_MODEL_ARTIFACT if model is None else "injected"
    triples, audit = run.process_dialogue(
        clean, rows, model=model, enable_recovery=enable_recovery, collect_candidates=True)
    origin = provenance("joint88", commit="joint88-api-v1", artifact=artifact, mode="candidate")
    candidates = audit.pop("candidates")
    pool = audit.pop("argument_candidates")
    for collection in (candidates, pool):
        for item in collection:
            item.update(status="candidate", provenance=origin.copy())

    # Join on the full link, since the joint choice can differ from the
    # top-ranked single role. Avoid rerunning the scorer or the mention pool.
    by_link = {_link_key(row): row for row in pool}
    attributes = audit.pop("attribution_by_predicate")
    antecedents = audit.pop("antecedent_events")
    events = {}
    for row in triples:
        pred, role, span = _link_key(row)
        if pred not in events:
            event = _event(clean, pred, len(events), attributes[pred], origin)
            if pred in antecedents:
                event["antecedent_predicate"] = list(antecedents[pred])
            events[pred] = event
        event = events[pred]
        row["provenance"] = origin.copy()
        event["confidence"] = max(event["confidence"], row["confidence"])
        argument = dict(role=role, span=list(span), confidence=row["confidence"],
                        status=event["status"], provenance=origin.copy())
        selected = by_link[pred, role, span]
        row["is_history"] = argument["is_history"] = selected["is_history"]
        if "mention_span" in selected:
            argument["mention_span"] = list(selected["mention_span"])
            row["mention_span"] = list(selected["mention_span"])
        event["arguments"].append(argument)

    diagnostics = dict(
        route="joint88", mode="candidate", enable_recovery=enable_recovery,
        antecedent_events=[dict(predicate=list(pred), antecedent=list(antecedents[pred]))
                           for pred in sorted(antecedents)],
        **audit,
    )
    return validate_result(dict(
        schema=SCHEMA, provenance=origin, events=list(events.values()), triples=triples,
        candidates=candidates, argument_candidates=pool, entities=[], diagnostics=diagnostics,
    ), clean)
