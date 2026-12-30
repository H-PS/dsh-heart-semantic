"""Stateless single-writer recovery for the read-only reflection projection.

The trusted host authenticates the actor and all rows, stores the newest pin
independently, and advances it atomically before consuming a returned view.
"""
from __future__ import annotations

from hashlib import sha256
import json

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _timestamp
from s90_lanes.reflection import ReflectionSession, _require


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def _checkpoint(prefix, count, now):
    return _encode(dict(schema="heart.reflection.checkpoint.v1", through=count,
                        as_of_utc=now, prefix_sha256=sha256(prefix).hexdigest()))


def initial(*, stream, scope, agent, audience, now_utc):
    """Use once, only for a new empty stream. Never recover by reinitializing."""
    binding = dict(stream=stream, scope=scope, agent=agent, audience=audience)
    ReflectionSession(**binding)
    return _checkpoint(_encode([binding, []]), 0, _timestamp(now_utc))


def advance(raw, records, *, expected_sha256, through, now_utc, stream, scope, agent, audience):
    """Return (new checkpoint, current view) only after full prefix verification."""
    _require(type(raw) is bytes and 0 < len(raw) <= 512 and type(expected_sha256) is str
             and sha256(raw).hexdigest() == expected_sha256, "wrong reflection checkpoint")
    try:
        saved = json.loads(raw)
        count = saved["through"]
        cutoff = _timestamp(saved["as_of_utc"])
    except (ValueError, TypeError, KeyError, RecursionError) as exc:
        raise ContractError("invalid reflection checkpoint") from exc
    _require(type(through) is int and type(count) is int and 0 <= count <= through <= 256
             and cutoff <= _timestamp(now_utc), "reflection watermark regression")
    _require(type(records) is list and len(records) == through, "incomplete reflection stream")
    rows = []
    for item in records.copy():
        _require(type(item) is dict and all(type(k) is str for k in item),
                 "invalid reflection row")
        rows.append(item.copy())
    binding = dict(stream=stream, scope=scope, agent=agent, audience=audience)
    view = ReflectionSession(**binding).project(rows, through=through, now_utc=now_utc)
    _require(not count or rows[count-1]["at_utc"] <= cutoff, "future saved record")
    prefix = _encode([binding, rows[:count]])
    _require(_checkpoint(prefix, count, cutoff) == raw, "changed reflection history")
    if count < through:
        # Compact JSON of [binding, rows] always ends in two array terminators.
        # Append only the elements of the new array, leaving all strings encoded.
        prefix = prefix[:-2] + (b"," if count else b"") + _encode(rows[count:])[1:] + b"]"
    elif cutoff == now_utc:
        return raw, view
    return _checkpoint(prefix, through, now_utc), view
