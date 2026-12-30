"""Read-only feedback for a fixed roster in one host-issued evidence namespace.

The trusted host orders complete per-audience histories, authenticates the requested
reader, and issues exclusive evidence and operation IDs across the entire group.
This API never grants access, combines replies, or persists a returned view.
"""
from __future__ import annotations

from hashlib import sha256
import json
from threading import Lock

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.feedback import FeedbackSession, _BINDING, _encode, _require


def _roster(members):
    _require(type(members) is list and 2 <= len(members) <= 16, "expected 2 to 16 audiences")
    roster = {}
    streams = set()
    scope = None
    for item in members.copy():
        _require(type(item) is dict and all(type(k) is str for k in item)
                 and item.keys() in (_BINDING, _BINDING | {"effect_binding"}),
                 "invalid feedback member")
        binding = item.copy()
        effect = binding.get("effect_binding")
        if effect is not None:
            _require(type(effect) is dict and all(type(k) is str for k in effect),
                     "invalid effect binding")
            binding["effect_binding"] = effect.copy()
        session = FeedbackSession(**binding)
        name = binding["audience"]
        identity = binding["scope"], binding["agent"]
        _require(name not in roster and scope in (None, identity), "duplicate or unrelated member")
        scope = identity
        for source in (binding, binding.get("effect_binding")):
            if source is not None:
                _require(source["stream"] not in streams, "reused group stream")
                streams.add(source["stream"])
        roster[name] = session
    return dict(sorted(roster.items()))


def _reserve(owners, name, rows):
    # IDs come from the host, including IDs on hidden and invalidated rows.
    # Message IDs, sequence numbers and UTF-16 positions remain stream-local.
    for row in rows:
        for field in ("operation", "evidence", "proof_evidence", "unknown_evidence"):
            if field in row:
                key = ("operation" if field == "operation" else "evidence", row[field])
                _require(owners.setdefault(key, name) == name, "conflicting group ownership")


class FeedbackGroup:
    """A single writer must recover the whole group after any rejected batch."""

    def __init__(self, *, group, members):
        self._group = _text(group)
        self._members = _roster(members)
        self._lock = Lock()
        self._failed = False
        self._cutoff = None

    def project(self, records, *, through, audience, now_utc):
        """Validate every member at the same cutoff, then return only the chosen view."""
        with self._lock:
            _require(not self._failed, "group recovery required")
            self._failed = True
            _require(_text(audience) in self._members, "unknown feedback reader")
            for vector in (records, through):
                _require(type(vector) is dict and all(type(k) is str for k in vector)
                         and vector.keys() == self._members.keys(), "incomplete group")
            owners = {}
            for name, session in self._members.items():
                view = session.project(records[name], through=through[name], now_utc=now_utc)
                # These private child sessions never escape. Inspect their validated
                # scalar copies, not a second read of caller-owned dictionaries.
                rows, _ = session._committed
                _reserve(owners, name, rows)
                if name == audience:
                    selected = view
            self._cutoff = now_utc
            self._failed = False
            return selected

    def _checkpoint(self, lengths, cutoff):
        # Each child checkpoint commits to its binding (including empty streams)
        # and full scalar prefix. Sort by audience once at roster creation.
        parts = []
        for session, n in zip(self._members.values(), lengths, strict=True):
            rows, _ = session._committed
            _require(type(n) is int and 0 <= n <= len(rows)
                     and (not n or rows[n-1]["at_utc"] <= cutoff), "invalid group prefix")
            parts.append(session._checkpoint(rows[:n], cutoff).decode("ascii"))
        digest = sha256(_encode([self._group, parts])).hexdigest()
        return _encode(dict(schema="heart.feedback.group.v1", lengths=lengths,
                            as_of_utc=cutoff, prefix_sha256=digest))

    def checkpoint(self):
        """Pin the returned bytes independently before consuming a projection."""
        with self._lock:
            _require(not self._failed and self._cutoff is not None, "no complete group read")
            lengths = [len(child._committed[0]) for child in self._members.values()]
            return self._checkpoint(lengths, self._cutoff)

    @classmethod
    def restore_and_project(cls, raw, *, expected_sha256, group, members, records,
                            through, audience, now_utc):
        """Require the latest group pin and include all newer controls in the first view."""
        _require(type(raw) is bytes and 0 < len(raw) <= 512 and type(expected_sha256) is str
                 and sha256(raw).hexdigest() == expected_sha256, "wrong group checkpoint")
        try:
            saved = json.loads(raw)
            lengths = saved["lengths"]
            cutoff = _timestamp(saved["as_of_utc"])
        except (KeyError, TypeError, ValueError, RecursionError) as exc:
            raise ContractError("invalid group checkpoint") from exc
        live = cls(group=group, members=members)
        _require(type(lengths) is list and len(lengths) == len(live._members)
                 and cutoff <= _timestamp(now_utc), "group watermark regression")
        # No view escapes until *every* saved prefix has been matched against
        # the validated current rows. Replaying the earlier time could revive data.
        view = live.project(records, through=through, audience=audience, now_utc=now_utc)
        _require(live._checkpoint(lengths, cutoff) == raw, "changed group or history")
        return live, view
