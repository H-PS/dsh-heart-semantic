"""Opt-in, read-only report continuity checks for a host-verified journal.

A pending report can veto personal use. It cannot identify the actual speaker,
promote a frame to evidence, or authorize a new source. No state is persisted.
"""
from dataclasses import replace

from s90_integrated.schema import ContractError, utf16_offsets, validate_turns

from . import association, report_scope, shadow
from .views import _freeze
from .report_journal import POLICY_VERSIONS, ReportBook, ReportSession, _policy, _version


def _order(messages):
    """Retain original delivery order across revisions, withdrawals and gaps."""
    return tuple(dict.fromkeys((m["id"], m["version"], m["speaker"])
                               for m in messages if not m.get("withdrawn")))


def _continuations(rows, order):
    """The original forward-only control, in active decoder coordinates."""
    ordinals = {key: i for i, key in enumerate(order)}
    previous = -1
    forward = report_scope.Forward()
    for i, row in enumerate(rows):
        speaker = row["speaker"]
        ordinal = ordinals[row["id"], row["version"], speaker]
        adjacent = previous == ordinal - 1
        inaccessible = (ordinal > 0 and not adjacent and order[ordinal - 1][2] == speaker
                        and order[ordinal - 1][0] != row["id"])
        edge = forward.advance(i, row["text"], utf16_offsets(row["text"]),
                               adjacent=adjacent, inaccessible=inaccessible)
        if edge:
            yield edge
        previous = ordinal


def _restrict(views, edges):
    """Withhold a frame if its predicate or any argument uses a suspended span."""
    stops = {edge["content"][0]: edge["content"][2] for edge in edges}

    def keep(event):
        spans = [event["predicate"], *(arg["span"] for arg in event["arguments"])]
        return all(start >= stops.get(turn, 0) for turn, start, _ in spans)

    life = [e for e in views["life"]["events"] if keep(e)]
    reports = [e for e in views["emotion"]["self_reports"] if keep(e)]
    return dict(views, life=dict(events=life), emotion=dict(views["emotion"], self_reports=reports))


def build_shadow(messages, *, scope, self_speaker, budget_utf16=256):
    """Decode once, return an experimental consumer snapshot in host coordinates.

    The caller must provide a complete ordered journal with stable ownership.
    Scope, versions and deadlines follow shadow.build_shadow. The current text
    always survives denial. Core is a read-only diagnostic, never a write grant.
    """
    return _assemble(messages, scope, self_speaker, budget_utf16, backward=False, compare=False)


def build_journal(messages, *, scope, self_speaker, budget_utf16=256, compare=False, modal_policy="off"):
    """Opt in to backward evidence on a complete ordered journal.

    With compare=True the three association controls share the same inference
    and vetoes as the personal PAS. Gaps can hide a caption or opening quote.
    With no prior observations, suspend affected versions. For live updates
    use ReportSession.begin from the first delivery, including controls.

    modal_policy="off" retains 1.12. "local" uses the scoped 1.16 route.
    "journal" additionally restricts personal use across messages without
    changing the diagnostic Core claims or the original text.
    "passage" also checks layout and attribution around the linked clauses.
    "evidence" adds a per-claim Core review and versioned personal references.
    "qualified" also resolves time modifiers, conditions and retrospective comments.
    "clausal" extends those operators and withholds ambiguous reported introductions.
    All modes are read-only. No view confers write or execution permission.
    """
    if type(compare) is not bool:
        raise ContractError("expected a boolean comparison flag")
    return _assemble(messages, scope, self_speaker, budget_utf16, backward=True, compare=compare,
                     modal_policy=_policy(modal_policy))


def _assemble(messages, scope, self_speaker, budget_utf16, *, backward, compare, book=None, modal_policy="off",
              clock=None, ancestor_policy="off", pool=False, on_deadline=None):
    # Freeze inputs before inferring, including ordinals outside the active
    # projection. The final check also rejects changes to the original order.
    if not isinstance(messages, list) or not 1 <= len(messages) <= 256:
        raise ContractError("expected 1..256 ordered message records")
    journal = []
    for item in messages.copy():
        if not isinstance(item, dict):
            raise ContractError("expected a message record")
        record = dict(item)
        if isinstance(record.get("reply_to"), list):
            record["reply_to"] = record["reply_to"].copy()
        journal.append(record)
    rows, window = association._prepare(journal, scope=scope, self_speaker=self_speaker,
                                        mode="candidate", budget_utf16=budget_utf16, scoped=modal_policy != "off",
                                        clock=clock)
    order = _order(journal)
    edges = []
    personal = window.views
    if window.healthy and window.authorized:
        if backward:
            ledger = book if book is not None else ReportBook.for_policy(modal_policy)
            revisions = window.views["core"]["events"] if ancestor_policy in ("revision", "provenance") else ()
            edges = list(ledger.project(journal, window.active, self_speaker,
                                        now=clock() if clock is not None else None, revisions=revisions))
            personal, materials = report_scope.restrict(window.views, window.active, edges)
        else:
            edges = list(_continuations(window.active, order))
            personal = materials = _restrict(window.views, edges)
        window = replace(window, views=materials)
    positions = window.positions

    def project(span):
        if span is not None:
            return [positions[span[0]], *span[1:]]

    links = [dict(reason=e["reason"], origin=project(e["origin"]), content=project(e["content"]))
             for e in edges]
    views = shadow._host_coordinates(personal, positions)
    current = validate_turns(rows[-1:])[0]
    sources = [None] * len(rows)
    for i in positions:
        sources[i] = association._source(rows[i])
    if modal_policy in ("evidence", "qualified", "clausal"):
        from .personal_evidence import review

        audit = (review(views, rows, sources, links, self_speaker) if window.healthy and window.authorized
                 else dict(review=[], personal_evidence=[]))
        views["core"].update(audit)
    if ancestor_policy != "off" and window.healthy and window.authorized:
        # Every position in this projection is bound to one verified version.
        # Neither these predicates nor their positions survive the window.
        claims = frozenset(tuple(item["predicate"]) for item in views["core"]["personal_evidence"])
        guarded = ancestor_policy in ("guarded", "revision", "provenance")
        restricted = frozenset(link["content"][0] for link in links) if guarded else None
        window = replace(window, reviewed=claims, restricted=restricted)
        if guarded:
            from .personal_evidence import guard_lineage

            views = guard_lineage(views, window.admission)
    material = association._consume(window, "pool" if pool else "personal")
    controls = ({"arms": {arm: association._consume(window, arm) for arm in association.ARMS}}
                if compare else {})
    version = _version(modal_policy, ancestor_policy) if backward else 1
    result = _freeze(dict(
        scope=scope, selected=window.selected, engine_version=window.engine,
        consumer_version=f"report-continuity/{version}",
        healthy=window.healthy, **controls,
        authorized=window.authorized, errors=window.errors,
        sources=sources, report_links=links, consumer_views=views,
        pas=dict(current=current, context=material["context"], used_utf16=material["used_utf16"],
                 budget_utf16=budget_utf16), association=material["association"]))
    fresh = association._current(messages, rows, window, clock=clock, on_deadline=on_deadline,
                                 valid_until=book.valid_until if book is not None else None)
    if messages != journal or _order(messages) != order:
        raise ContractError("journal order changed during assembly")
    if fresh and window.healthy and window.authorized:
        return result
    errors = window.errors if fresh else dict(window.errors, context="expired")
    if compare:
        controls = {"arms": {arm: dict(association=[], context=[], used_utf16=0, sources=[])
                             for arm in association.ARMS}}
    return _freeze(dict(result, authorized=False, healthy=window.healthy and fresh, **controls,
                        errors=errors, sources=[None] * len(rows), report_links=[],
                        consumer_views=shadow._empty_views(views),
                        pas=dict(result["pas"], context=[], used_utf16=0), association=[]))
