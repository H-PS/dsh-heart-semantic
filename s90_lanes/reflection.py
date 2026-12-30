"""Read-only error reflection from an attested evidence stream.

The host supplies explicit evidence and candidate error labels. This module
does not infer responsibility from text, create an experience, retry an
operation, or write personality state. Withdrawals invalidate dependent
evidence before a candidate is exposed.
"""
from __future__ import annotations

from threading import Lock

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.attested_prefix import AttestedPrefix
from s90_lanes.integration.views import _freeze


_BINDING = {"stream", "scope", "agent", "audience"}
_HEADER = _BINDING | {"seq", "at_utc", "action"}
_ERROR_TYPES = ("listening", "memory", "understanding", "expression", "timing", "execution")
_EVIDENCE_STATES = ("confirmed", "unknown", "missing")
_EVIDENCE_KINDS = ("message", "receipt", "display", "effect", "feedback", "schedule")
_POLARITIES = ("supports", "contradicts")
_FIELDS = {
    "evidence": {"kind", "state", "digest"},
    "candidate": {"candidate", "error_type", "subject", "evidence", "polarity"},
    "withdraw": {"source"},
}
_OPTIONAL = {"evidence": {"parent", "expires_utc"}}
_REFS = {"parent", "evidence", "source"}


def _require(test, reason):
    if not test:
        raise ContractError(reason)


def _positive(value):
    _require(type(value) is int and value > 0, "expected positive reference")
    return value


def _validate(row, binding, index, previous, now):
    _require(type(row) is dict and row.keys() >= _HEADER, "expected reflection record")
    action = _text(row.get("action"))
    _require(all(type(row[k]) is str and row[k] == v for k, v in binding.items()),
             "wrong reflection binding")
    _require(_positive(row["seq"]) == index and previous <= _timestamp(row["at_utc"]) <= now,
             "invalid reflection position or time")
    _require(action in _FIELDS, "unknown reflection action")
    required = _HEADER | _FIELDS[action]
    _require(required <= row.keys() <= required | _OPTIONAL.get(action, set()),
             "unexpected reflection fields")
    for key, value in row.items():
        if key in _REFS:
            _positive(value)
            _require(value < index, "future reflection reference")
        elif key in ("seq",):
            _positive(value)
        elif key == "at_utc":
            _timestamp(value)
        elif key == "expires_utc":
            _require(_timestamp(value) > row["at_utc"], "empty evidence interval")
        else:
            _text(value)
    if action == "evidence":
        _require(row["kind"] in _EVIDENCE_KINDS, "unknown evidence kind")
        _require(row["state"] in _EVIDENCE_STATES, "unknown evidence state")
        _require(row["digest"] != "", "empty evidence digest")
        if "parent" in row:
            _require(row["parent"] < index, "future evidence parent")
    elif action == "candidate":
        _require(row["error_type"] in _ERROR_TYPES, "unknown reflection error type")
        _require(row["polarity"] in _POLARITIES, "unknown reflection polarity")
        _require(row["candidate"] != "" and row["subject"] != "", "empty reflection candidate")


class _Replay:
    def __init__(self, binding):
        self.binding = binding
        self.evidence = {}
        self.provenance = {}
        self.children = {}
        self.candidates = {}
        self.withdrawn_claims = set()
        self.withdrawn_digests = set()
        self.used = set()
        self.supporters = {}
        self.ambiguous_roots = set()

    def _claim(self, row):
        return (row["candidate"], row["error_type"], row["subject"],
                self.evidence[row["evidence"]]["digest"], row["polarity"])

    def _retire(self, digest):
        pending = [digest]
        while pending:
            current = pending.pop()
            if current not in self.withdrawn_digests:
                self.withdrawn_digests.add(current)
                pending.extend(self.children.get(current, ()))

    def _add_evidence(self, row):
        parent = self.evidence.get(row.get("parent"))
        _require("parent" not in row or parent is not None, "missing evidence parent")
        source = parent["digest"] if parent else None
        digest = row["digest"]
        # One immutable evidence version per digest, even for alias sequences.
        deadline = row.get("expires_utc")
        signature = (row["kind"], row["state"], source, deadline)
        _require(self.provenance.setdefault(digest, signature) == signature,
                 "changed evidence provenance")
        state = row["state"]
        if parent:
            self.children.setdefault(source, set()).add(digest)
            if source in self.withdrawn_digests:
                self._retire(digest)
            if parent["state"] == "missing" or state == "confirmed":
                state = parent["state"]
            if parent["deadline"] is not None:
                deadline = min(parent["deadline"], deadline) if deadline is not None else parent["deadline"]
        self.evidence[row["seq"]] = dict(row, state=state, root=parent["root"] if parent else digest,
                                         deadline=deadline)

    def _available(self, row, now):
        ref = self.evidence.get(row["evidence"])
        return (ref is not None and ref["digest"] not in self.withdrawn_digests
                and (ref["deadline"] is None or now < ref["deadline"])
                and self._claim(row) not in self.withdrawn_claims)

    def _observe_support(self, row):
        ref = self.evidence[row["evidence"]]
        if ref["state"] != "confirmed" or row["polarity"] != "supports":
            return
        key = row["subject"], ref["root"]
        if key in self.ambiguous_roots:
            return
        others = self.supporters.setdefault(key, [])
        if others and others[0]["error_type"] != row["error_type"]:
            # Only overlapping live explanations compete. Withdrawing one
            # afterwards cannot turn a shared receipt into independent proof.
            if any(self._available(old, row["at_utc"]) for old in others):
                self.ambiguous_roots.add(key)
                return
            others.clear()
        others.append(row)

    def apply(self, row):
        action = row["action"]
        if action == "evidence":
            self._add_evidence(row)
        elif action == "candidate":
            _require(self._available(row, row["at_utc"]), "candidate evidence unavailable")
            key = (row["candidate"], row["error_type"], row["subject"], row["evidence"])
            _require(key not in self.used, "duplicate reflection candidate")
            self.used.add(key)
            self._observe_support(row)
            self.candidates[row["seq"]] = row
        else:
            source = row["source"]
            _require(source in self.evidence or source in self.candidates,
                     "unknown withdrawal source")
            if source in self.evidence:
                self._retire(self.evidence[source]["digest"])
            else:
                self.withdrawn_claims.add(self._claim(self.candidates[source]))

    def view(self, now, through):
        grouped = {}
        for seq, row in self.candidates.items():
            evidence = self.evidence[row["evidence"]]
            if not self._available(row, now):
                continue
            key = row["candidate"], row["error_type"], row["subject"]
            grouped.setdefault(key, []).append((seq, row, evidence))

        candidates = []
        for (candidate, error_type, subject), entries in grouped.items():
            supports = {ref["root"] for _, row, ref in entries
                        if ref["state"] == "confirmed" and row["polarity"] == "supports"}
            contradictions = any(e[2]["state"] == "confirmed" and e[1]["polarity"] == "contradicts"
                                 for e in entries)
            unknown = any(e[2]["state"] == "unknown" for e in entries)
            missing = any(e[2]["state"] == "missing" for e in entries)
            if supports and contradictions:
                status = "disputed"
            elif supports:
                distinct = any((subject, root) not in self.ambiguous_roots for root in supports)
                status = "supported" if distinct else "ambiguous"
            elif contradictions:
                status = "rejected"
            elif unknown:
                status = "unknown"
            else:
                status = "missing" if missing else "unknown"
            digests = tuple(dict.fromkeys(e[2]["digest"] for e in entries))
            candidates.append(dict(candidate=candidate, error_type=error_type, subject=subject,
                                   status=status, evidence=digests,
                                   roots=tuple(dict.fromkeys(e[2]["root"] for e in entries)),
                                   source_sequences=tuple(e[0] for e in entries)))
        candidates.sort(key=lambda item: (item["candidate"], item["error_type"], item["subject"]))
        return _freeze(dict(schema="heart.reflection.shadow.v1", binding=self.binding,
                            as_of_utc=now, through=through, candidates=candidates,
                            ambiguous=tuple(item["candidate"] for item in candidates
                                            if item["status"] == "ambiguous"),
                            disputed=tuple(item["candidate"] for item in candidates
                                           if item["status"] == "disputed")))


class ReflectionSession:
    """Project a complete, bounded evidence prefix without side effects."""

    def __init__(self, *, stream, scope, agent, audience):
        self._binding = dict(stream=_text(stream), scope=_text(scope), agent=_text(agent),
                             audience=_text(audience))
        _require(self._binding["agent"] != self._binding["audience"],
                 "self reflection audience is not allowed")
        self._prefix = AttestedPrefix()
        self._lock = Lock()

    def project(self, records, *, through, now_utc):
        def replay(rows):
            state = _Replay(self._binding)
            previous = 0
            for index, row in enumerate(rows, 1):
                _validate(row, self._binding, index, previous, now_utc)
                state.apply(row)
                previous = row["at_utc"]
            return state.view(now_utc, len(rows))

        with self._lock:
            return self._prefix.read(records, through=through, now_utc=now_utc, replay=replay)
