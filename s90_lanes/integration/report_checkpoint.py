"""Host-pinned report restrictions in original delivery coordinates, without prose."""
from hashlib import sha256
import json

from s90_integrated.schema import ContractError

from . import attribution38
from .focus_checkpoint import _digest, _encode, _prefix
from .report_journal import PROVENANCE_VERSION, REVISION_VERSION


SCHEMA = "heart.report.restrictions.v1"
MAX_BYTES = 128 * 1024
_FORWARD = {"modal_forward", "modal_owner_unknown"}
_HIDDEN = {"caption_unavailable", "prior_restriction"}
_REVISIONS = {"semantic_cancel", "semantic_correction"}
_REASONS = _FORWARD | _HIDDEN | {
    "open_quote", "pending_report", "caption_all", "caption_many", "caption_last",
    "modal_backward", "modal_owner_clause",
}


def _require(condition):
    if not condition:
        raise ContractError("invalid report checkpoint")


def dump(book, history, context, watermark):
    forward = book._forward
    pending = book._pending_modal
    payload = _encode(dict(
        schema=SCHEMA, context=_digest(context), prefix=_prefix(history), watermark=watermark,
        gap=book._gap, closures=list(book._closures.values()),
        closing=forward.closing, quote=forward.quote_origin if forward.closing else None,
        heading=forward.heading, pending=pending[1:] if pending else None,
        tails=[[index, *values] for index, values in book._tails.items()], edges=book._edges,
    ))
    _require(len(payload) <= MAX_BYTES)
    return payload


def _bind(book, state, rows, speaker, *, revisions=False):
    """Reattach opaque version keys without reclassifying old or withdrawn text."""
    deliveries = [row for row in rows if not row.get("withdrawn")]
    book._size = len(deliveries)
    offsets = {}

    def owner(index):
        _require(type(index) is int and 0 <= index < book._size)
        row = deliveries[index]
        _require(row["speaker"] == speaker)
        return row["id"], row["version"]

    def span(value):
        _require(type(value) is list and len(value) == 3 and all(type(part) is int for part in value))
        index, start, end = value
        _require(index in offsets and 0 <= start < end <= book._tails[index][2])
        offsets[index].update((start, end))
        return index

    gap = book._gap = state["gap"]
    if gap is not None:
        owner(gap)
    previous = -1
    for index, sentence, passage, end, extend in state["tails"]:
        key = owner(index)
        row = deliveries[index]
        _require(index > previous and row.get("allow_context") and row.get("world", "conversation") == "conversation")
        _require(type(extend) is bool and not (extend and "reply_to" in row))
        _require(type(end) is int and end > 0)
        offsets[index] = set()
        book._tails[index] = sentence, passage, end, extend
        for start in (sentence, passage):
            if start is not None:
                span([index, start, end])
        book._targets[key] = index
        previous = index
    _require(all(index in offsets or row["speaker"] != speaker
                 for index, row in enumerate(deliveries[:gap])))
    last_tail = previous

    previous = -1
    for index in state["closures"]:
        key = owner(index)
        _require(index > previous and index in offsets)
        book._closures[key] = index
        previous = index
    forward = book._forward
    closing = state["closing"]
    _require(type(closing) is list and len(closing) <= 64
             and all(mark in attribution38._PAIRS.values() for mark in closing))
    if closing:
        span(state["quote"])
        forward.closing, forward.quote_origin = closing, state["quote"]
    if state["heading"] is not None:
        _require(not closing and span(state["heading"]) == last_tail)
        forward.heading = state["heading"]
    if state["pending"] is not None:
        origin, reason = state["pending"]
        index = span(origin)
        _require(book._cross_modal and index == last_tail and reason in _FORWARD)
        book._pending_modal = owner(index), origin, reason

    for edge in state["edges"]:
        _require(type(edge) is dict and set(edge) == {"reason", "content", "origin"})
        reason, origin = edge["reason"], edge["origin"]
        _require((reason in _REASONS or revisions and reason in _REVISIONS
                  or book._provenance and reason == "discourse_local")
                 and (origin is None) == (reason in _HIDDEN))
        target = span(edge["content"])
        if origin is not None:
            control = span(origin)
            if reason == "discourse_local":
                _require(control == target)
            if reason in _REVISIONS:
                _require(control > target)
                row = deliveries[control]
                _require("reply_to" not in row or tuple(row["reply_to"]) == owner(target))
        book._edges.append(edge)

    # Retain only referenced endpoints. A validated UTF-16 string has a
    # boundary at every code unit except the low half of a surrogate pair.
    for index, points in offsets.items():
        raw = deliveries[index]["text"].encode("utf-16-le")
        end = book._tails[index][2]
        _require(2 * end == len(raw))
        _require(all(p == end or not 0xDC <= raw[2 * p + 1] <= 0xDF for p in points))


def load(book, rows, history, context, now, payload, expected):
    """Only populate a fresh book. Require a separate latest pin and an exact prefix."""
    _require(type(payload) is bytes and 0 < len(payload) <= MAX_BYTES and type(expected) is str
             and sha256(payload).hexdigest() == expected)
    try:
        state = json.loads(payload)
        watermark = state["watermark"]
        _require(type(watermark) in (int, float) and 0 <= watermark <= now)
        _require(state["schema"] == SCHEMA and state["context"] == _digest(context)
                 and state["prefix"] == _prefix(history))
        _bind(book, state, rows, context[1], revisions=context[-1] in (REVISION_VERSION, PROVENANCE_VERSION))
        _require(dump(book, history, context, watermark) == payload)
    except (KeyError, ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ContractError("invalid report checkpoint or delivery prefix") from exc
