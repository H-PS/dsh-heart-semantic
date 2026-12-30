"""Mention and event coordinates in unchanged, zero-based UTF-16 turns."""

from .core import build_slot_candidates, surface, u16_offsets, valid_span

__all__ = ["prepare_links", "link_candidates", "build_slot_candidates",
           "surface", "u16_offsets", "valid_span"]


def prepare_links(turns: list[dict], base_rows: list[dict] | dict | None = None
                  ) -> tuple[list[dict], list[dict]]:
    """Validate and copy an integration request for link87 and joint88.

    Pass triples directly or an upstream result containing them. Both predicate
    and span are [turn, start, end] with nonempty half-open UTF-16 offsets in
    that turn. Optional mention_span locates the role's pronoun, even when
    span already points to its antecedent. Only actor/theme are modeled here.
    Other known roles stay with the upstream caller. A missing confidence
    defaults to 0.5 only if neither score nor prob was supplied. Conflicting
    aliases and invalid links raise ContractError.
    """
    # Standalone link87 users can still import the core without a route loader.
    from s90_integrated.schema import ContractError, ROLES, validate_span, validate_turns
    from .core import argument_geometry, role_pronouns

    clean = validate_turns(turns)
    if base_rows is None:
        return clean, []
    rows = base_rows.get("triples") if isinstance(base_rows, dict) else base_rows
    if not isinstance(rows, list):
        raise ContractError("base_rows must be a list or an object containing triples")
    links = []
    mentions = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ContractError(f"triple {index} must be an object")
        role = row.get("role")
        if not isinstance(role, str) or role not in ROLES:
            raise ContractError(f"triple {index} has invalid role")
        if role not in ("actor", "theme"):
            continue
        pred = validate_span(row.get("predicate"), clean)
        span = validate_span(row.get("span"), clean)
        if not argument_geometry(pred, span):
            raise ContractError(f"triple {index} links to a future or overlapping span")
        if "score" in row or "prob" in row:
            # Keep ordinary link87 replay independent of the S90 proposal lane.
            from s90_lanes.argument.spans import _proposal_score

            confidence = _proposal_score(row)
        else:
            confidence = row.get("confidence", 0.5)
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not 0 <= confidence <= 1):
            raise ContractError(f"triple {index} confidence must be in [0, 1]")
        link = dict(predicate=pred, role=role, span=span, confidence=float(confidence))
        if "is_history" in row:
            history = span[0] < pred[0]
            if row["is_history"] is not history:
                raise ContractError(f"triple {index} has inconsistent is_history")
            link["is_history"] = history
        if "mention_span" in row:
            mention = validate_span(row["mention_span"], clean)
            key = tuple(pred)
            if key not in mentions:
                text = clean[pred[0]]["text"]
                off = u16_offsets(text)
                queries = role_pronouns(text, off.index(pred[1]), off.index(pred[2]))
                mentions[key] = {r: [pred[0], off[q["a"]], off[q["b"]]] for r, q in queries.items()}
            if mention != mentions[key].get(role):
                raise ContractError(f"triple {index} mention does not match the predicate and role")
            link["mention_span"] = mention
        links.append(link)
    return clean, links


def link_candidates(turns: list[dict], predicate: list[int] | tuple[int, int, int],
                    role: str, *, base_rows: list[dict] | dict | None = None) -> list[dict]:
    """Return the unscored link87 pool as S90 argument_candidates.

    For a third-person query, mention_span locates its pronoun in the
    predicate turn. span always locates the proposed filler in its own turn.
    Use build_slot_candidates for the internal feature contexts.
    """
    return _candidate_links(turns, predicate, role, base_rows)


def _candidate_links(turns, predicate, role, base_rows, *, augment=None):
    """Project both proposal sources without exposing feature sets or turns."""
    from s90_integrated.schema import ContractError, provenance, validate_span

    clean, rows = prepare_links(turns, base_rows)
    pred = validate_span(predicate, clean)
    if role not in ("actor", "theme"):
        raise ContractError("mention role must be actor or theme")
    initial = build_slot_candidates(clean, rows, pred, role)
    pool = initial if augment is None else augment(clean, rows, pred, role, initial)
    result = []
    for i, item in enumerate(pool):
        cand = item["cand"]
        span = list(cand["span"])
        provider = "link87" if i < len(initial) else "mention88"
        link = {
            "predicate": pred.copy(), "role": role, "span": span,
            "status": "candidate", "confidence": 0.0,
            "is_history": span[0] < pred[0], "evidence": sorted(cand["kinds"]),
            "provenance": provenance(provider, commit="mention-links-v1",
                                     artifact="rules", mode="candidate"),
        }
        mention = item["ctx"]["mention_span"]
        if mention is not None:
            link["mention_span"] = list(mention)
        result.append(link)
    return result
