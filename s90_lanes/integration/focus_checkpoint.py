"""Versioned, host-pinned restrictions for a bounded, append-only focus journal.

The host supplies the latest digest independently and retains the journal. No
checkpoint grants a callback or contains a transcript, message ID or identity.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import inf

from s90_integrated.schema import ContractError


_SCHEMA = "heart.focus.restrictions.v1"
# v1 did not distinguish disposable, skipped-prefix and ordered writers.
# A missing restriction in an old snapshot cannot be inferred on recovery.
_PUBLISHED = "heart.focus.published.v2"
_MAX_BYTES = 512 * 1024


def _encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()


def _digest(value):
    return sha256(_encode(value)).hexdigest()


def _prefix(history):
    # Canonicalize equivalent integer/float deadlines and the absent deadline.
    return _digest([[*row[:-3], None if row[-3] == inf else row[-3].as_integer_ratio(),
                     row[-2], row[-1].hex()] for row in history])


def dump(scope, speaker, now, history, cancelled, unresolved, revisions, *, published=False):
    position = {record[0]: index for index, record in enumerate(history)}
    return _encode(dict(
        schema=_PUBLISHED if published else _SCHEMA, owner=_digest([scope, speaker]),
        count=len(history), prefix=_prefix(history),
        watermark=now, cancelled=sorted(position[key] for key in cancelled),
        unresolved=sorted(position[key] for key in unresolved),
        revisions=sorted([position[a], position[b]] for a, b in revisions),
    ))


@dataclass(frozen=True)
class Restrictions:
    count: int
    prefix: str
    watermark: float
    cancelled: tuple
    unresolved: tuple
    revisions: tuple

    def bind(self, history, speaker):
        if len(history) < self.count or _prefix(history[:self.count]) != self.prefix:
            raise ContractError("checkpoint journal mismatch")

        def key(index):
            record = history[index]
            if record[1] != speaker or record[2]:
                raise ContractError("invalid checkpoint source")
            return record[0]

        return ({key(i) for i in self.cancelled}, {key(i) for i in self.unresolved},
                {(key(a), key(b)) for a, b in self.revisions})


def load(payload, expected, scope, speaker, *, published=False):
    """Validate an independently pinned checkpoint. Never fall back to empty state."""
    if (type(payload) is not bytes or not 0 < len(payload) <= _MAX_BYTES
            or type(expected) is not str or sha256(payload).hexdigest() != expected):
        raise ContractError("missing or stale focus checkpoint")
    try:
        data = json.loads(payload)
        if (type(data) is not dict or set(data) != {
                "schema", "owner", "count", "prefix", "watermark", "cancelled", "unresolved", "revisions"}
                or data["schema"] != (_PUBLISHED if published else _SCHEMA) or data["owner"] != _digest([scope, speaker])
                or type(data["count"]) is not int or not 1 <= data["count"] <= 256
                or type(data["watermark"]) not in (int, float) or not 0 <= data["watermark"] <= 1e15
                or type(data["prefix"]) is not str or len(data["prefix"]) != 64
                or _encode(data) != payload):
            raise ContractError("invalid checkpoint header")
        count = data["count"]

        def ordinal(i):
            return type(i) is int and 0 <= i < count

        for field in ("cancelled", "unresolved"):
            indexes = data[field]
            if (type(indexes) is not list or not all(ordinal(i) for i in indexes)
                    or indexes != sorted(set(indexes))):
                raise ContractError("invalid checkpoint restriction")
        edges = data["revisions"]
        if (type(edges) is not list or len(edges) > count * (count - 1) // 2
                or not all(type(pair) is list and len(pair) == 2 and all(map(ordinal, pair))
                           and pair[0] < pair[1] for pair in edges)
                or any(a >= b for a, b in zip(edges, edges[1:]))):
            raise ContractError("invalid checkpoint revision")
        return Restrictions(count, data["prefix"], data["watermark"], tuple(data["cancelled"]),
                            tuple(data["unresolved"]), tuple(map(tuple, edges)))
    except (ValueError, RecursionError, TypeError, OverflowError) as exc:
        raise ContractError("malformed focus checkpoint") from exc
