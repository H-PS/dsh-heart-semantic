"""Review personal claims after projection to host coordinates.

Rebuild from the latest journal before use. Later deliveries can invalidate
a claim without changing its own version. Nothing here grants write access.
"""
from s90_integrated.schema import ContractError, ROLES, validate_span

from . import attribution38, report_scope
from .views import _SUBJECTS, _claim_veto, _personal, _unquoted_text


def review(views, rows, sources, links, speaker):
    """Bind a predicate, every argument and their reply dependencies separately."""
    if len(rows) != len(sources):
        raise ContractError("source window mismatch")
    local, parents, indices = {}, {}, {}
    ids = set()
    for i, ref in enumerate(sources):
        if ref is None:
            continue  # Do not inspect unavailable bodies.
        row = rows[i]
        key = row["id"], row["version"]
        if (row["id"] in ids or type(row["version"]) is not int or row["version"] < 1
                or not isinstance(ref, dict) or type(ref.get("version")) is not int
                or ref != dict(id=row["id"], version=row["version"], speaker=speaker)
                or row["speaker"] != speaker):
            raise ContractError("unbound personal evidence source")
        if "reply_to" in row:
            parent = indices.get(tuple(row["reply_to"]))
            if parent is None or type(row["reply_to"][1]) is not int:
                raise ContractError("missing personal evidence dependency")
            parents[i] = parent
        ids.add(row["id"])
        indices[key] = i
        local[i] = attribution38.report_ranges(row["text"])

    def checked(span):
        # Check visibility before validate_span can touch the source body.
        if (not isinstance(span, (list, tuple)) or len(span) != 3
                or type(span[0]) is not int or span[0] not in local):
            raise ContractError("unavailable personal evidence")
        return tuple(validate_span(span, rows))

    for link in links:
        checked(link.get("content"))
        if link.get("origin") is not None:
            checked(link["origin"])
    ranges = report_scope._ranges(links)
    dependent = report_scope.dependents_of(rows, ranges, visible=local)
    personal = {checked(e.get("predicate")): e for e in views["life"]["events"]}
    if len(personal) != len(views["life"]["events"]):
        raise ContractError("ambiguous personal claim")
    reviewed = set()
    decisions, accepted = [], []
    for event in views["core"]["events"]:
        predicate = checked(event.get("predicate"))
        if predicate in reviewed:
            raise ContractError("ambiguous personal evidence key")
        reviewed.add(predicate)
        arguments = event["arguments"]
        spans = [predicate, *(checked(a.get("span")) for a in arguments)]
        turns = {s[0] for s in spans}
        if max(turns) > predicate[0] or any(a.get("role") not in ROLES for a in arguments):
            raise ContractError("invalid personal argument")
        if predicate in personal and personal[predicate] != event:
            raise ContractError("inconsistent personal claim")
        ancestors = set()
        for i in turns:
            while i in parents and parents[i] not in ancestors:
                i = parents[i]
                ancestors.add(i)

        reasons = []
        if not all(rows[i].get("allow_context") is True for i in turns | ancestors):
            reasons.append("context_denied")
        if (event.get("memory_eligible") is not True or event.get("unresolved") is not False
                or event.get("status") != "asserted" or event.get("factuality") != "asserted"
                or _claim_veto(event)):
            reasons.append("unconfirmed_claim")
        if predicate not in personal:
            reasons.append("outside_life")
        if any(s[0] in ranges and attribution38.in_report(s, ranges) for s in spans):
            reasons.append("restricted_span")
        if turns & dependent:
            reasons.append("restricted_reply")
        if any(attribution38.in_report(s, local) or _unquoted_text(rows, s) is None for s in spans):
            reasons.append("local_report")
        if (any(a.get("status") != "asserted" or a.get("unresolved", False) is not False for a in arguments)
                or not any(a["role"] in _SUBJECTS for a in arguments)):
            reasons.append("unconfirmed_roles")
        # A Life index match alone cannot attest to the identity or polarity
        # of a projected role. Recheck against the actual host coordinates.
        if not reasons and not _personal(event, rows, speaker, local):
            reasons.append("unverified_personal_claim")
        decisions.append(dict(predicate=predicate, reasons=reasons))
        if not reasons:
            accepted.append(dict(
                predicate=predicate, source=sources[predicate[0]],
                arguments=[dict(role=a["role"], span=a["span"], source=sources[a["span"][0]])
                           for a in arguments],
                dependencies=[sources[i] for i in sorted(ancestors)]))
    if not personal.keys() <= reviewed:
        raise ContractError("orphaned personal claim")
    return dict(review=decisions, personal_evidence=accepted)


def guard_lineage(views, admission):
    """Narrow the reviewed claims using version-bound whole-message witnesses.

    A reply can contain a valid local clause even if the rest of that message
    cannot support another reply. Its *parents* must be verified. A historical
    role also needs a witnessed source on the named branch, never just an
    acknowledgement. Ranking and the PAS budget play no part here.
    """
    core = views["core"]
    accepted, decisions = [], []
    veto = {}
    for claim in core["personal_evidence"]:
        predicate = tuple(claim["predicate"])
        turn = predicate[0]
        origins = {a["span"][0] for a in claim["arguments"]} - {turn}
        if turn in admission.blocked:
            veto[predicate] = "unverified_ancestor"
        elif not origins <= admission.witnessed:
            veto[predicate] = "unverified_argument_source"
        elif origins and turn in admission.parents:
            while turn in admission.parents:
                turn = admission.parents[turn]
                origins.discard(turn)
            if origins:
                veto[predicate] = "unrelated_argument_source"
        if predicate not in veto:
            accepted.append(claim)

    permitted = {tuple(claim["predicate"]) for claim in accepted}
    for decision in core["review"]:
        key = tuple(decision["predicate"])
        reasons = list(decision["reasons"])
        if key in veto:
            reasons.append(veto[key])
        if key not in permitted and "outside_life" not in reasons:
            reasons.append("outside_life")
        decisions.append(dict(decision, reasons=reasons))

    def retain(events):
        return [event for event in events if tuple(event["predicate"]) in permitted]

    return dict(views, core=dict(core, review=decisions, personal_evidence=accepted),
                life=dict(events=retain(views["life"]["events"])),
                emotion=dict(views["emotion"], self_reports=retain(views["emotion"]["self_reports"])))
