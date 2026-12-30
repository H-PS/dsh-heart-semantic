"""Read-only counterfactual and event-recombination candidates.

The host supplies asserted reality events and explicit branch requests. This
module derives bounded candidates without writing a reality, memory, Life, or
personality store. A candidate is always hypothetical even when its sources
are asserted.
"""
from __future__ import annotations

from hashlib import sha256
import json
import re

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _timestamp, _text
from s90_lanes.integration.views import _freeze


_ID = re.compile(r"[A-Za-z0-9_.:-]{1,96}\Z")
_EVENT_FIELDS = {
    "id", "version", "actor", "subject", "predicate", "at_utc", "polarity",
    "factuality", "state",
}
_REQUEST_FIELDS = {"id", "kind", "sources", "subject", "at_utc", "polarity"}
_KINDS = ("reflection", "association", "recombination", "counterfactual",
          "alternate_subject", "alternate_time")
_POLARITIES = ("positive", "negated")


def _require(condition, reason):
    if not condition:
        raise ContractError(reason)


def _identifier(value, reason="invalid identifier"):
    _require(type(value) is str and _ID.fullmatch(value) is not None, reason)
    return value


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _digest(value):
    return sha256(_canonical(value).encode("utf-8")).hexdigest()


def _event(row, now):
    _require(type(row) is dict and set(row) == _EVENT_FIELDS, "invalid reality event")
    _identifier(row["id"])
    _require(type(row["version"]) is int and row["version"] > 0, "invalid reality version")
    for key in ("actor", "subject", "predicate"):
        _text(row[key])
    _timestamp(row["at_utc"])
    _require(row["at_utc"] <= now, "future reality event")
    _require(row["polarity"] in _POLARITIES, "invalid reality polarity")
    _require(row["factuality"] == "asserted", "dream source is not asserted")
    _require(row["state"] in ("active", "withdrawn"), "invalid reality state")
    return row


def _request(row):
    _require(type(row) is dict and set(row) == _REQUEST_FIELDS, "invalid dream request")
    _identifier(row["id"])
    _require(row["kind"] in _KINDS, "unknown dream branch")
    _require(type(row["sources"]) in (tuple, list) and 1 <= len(row["sources"]) <= 3,
             "invalid dream sources")
    for source in row["sources"]:
        _identifier(source)
    _require(len(set(row["sources"])) == len(row["sources"]), "duplicate dream source")
    _text(row["subject"])
    _timestamp(row["at_utc"])
    _require(row["polarity"] in _POLARITIES, "invalid dream polarity")
    return row


def _candidate(request, sources, binding, known_subjects, known_times):
    kind = request["kind"]
    _require(all(row["state"] == "active" for row in sources), "withdrawn source unavailable")
    _require(all(row["actor"] == sources[0]["actor"] for row in sources),
             "cross-actor recombination denied")
    subjects = {row["subject"] for row in sources}
    times = {row["at_utc"] for row in sources}
    supports = ()
    if kind == "counterfactual":
        _require(len(sources) == 1 and request["subject"] == sources[0]["subject"]
                 and request["at_utc"] == sources[0]["at_utc"]
                 and request["polarity"] != sources[0]["polarity"],
                 "counterfactual must invert one source")
    elif kind == "reflection":
        _require(len(sources) == 1 and request["subject"] == sources[0]["subject"]
                 and request["at_utc"] == sources[0]["at_utc"]
                 and request["polarity"] == sources[0]["polarity"],
                 "reflection must stay bound to one source")
    elif kind == "alternate_subject":
        _require(len(sources) == 1 and request["subject"] in known_subjects
                 and request["subject"] != sources[0]["subject"]
                 and request["at_utc"] == sources[0]["at_utc"]
                 and request["polarity"] == sources[0]["polarity"],
                 "alternate subject lacks an observed person or changes time/polarity")
        supports = known_subjects[request["subject"]]
    elif kind == "alternate_time":
        _require(len(sources) == 1 and request["subject"] == sources[0]["subject"]
                 and request["at_utc"] in known_times and request["at_utc"] != sources[0]["at_utc"]
                 and request["polarity"] == sources[0]["polarity"],
                 "alternate time lacks an observed time or changes subject/polarity")
        supports = known_times[request["at_utc"]]
    elif kind == "association":
        _require(len(sources) == 2 and request["subject"] in subjects
                 and request["at_utc"] in times
                 and all(row["polarity"] == request["polarity"] for row in sources),
                 "association must use two same-actor asserted branches")
    else:
        _require(len(sources) >= 2 and request["subject"] in subjects
                 and request["at_utc"] in times
                 and all(row["polarity"] == request["polarity"] for row in sources),
                 "recombination must use same-actor asserted branches")
    # Only explicit sources contribute predicates. Other observations justify
    # the changed person or time without becoming part of the imagined action.
    payload = dict(
        kind=kind,
        sources=tuple((row["id"], row["version"]) for row in sources),
        supports=supports,
        actor=sources[0]["actor"],
        subject=request["subject"],
        predicate=tuple(row["predicate"] for row in sources),
        at_utc=request["at_utc"],
        polarity=request["polarity"],
    )
    return dict(
        id="dream:" + _digest((binding["scope"], payload))[:32],
        **payload,
        factuality="hypothetical",
        origin="dreaming.candidate",
        memory_eligible=False,
        reality_write=False,
    )


class DreamSession:
    """Project explicit branches into an ephemeral, reality-separated view."""

    def __init__(self, *, scope, actor, max_candidates=32):
        self._binding = dict(scope=_text(scope), actor=_text(actor))
        _require(type(max_candidates) is int and 1 <= max_candidates <= 64,
                 "invalid dream budget")
        self._max_candidates = max_candidates

    def project(self, events, requests, *, now_utc):
        """Return candidates only. This method has no persistence or side effect."""
        _timestamp(now_utc)
        _require(type(events) is list and len(events) <= 128, "invalid reality event list")
        _require(type(requests) is list and len(requests) <= self._max_candidates,
                 "invalid dream request list")
        reality = {}
        for row in events:
            event = _event(row, now_utc)
            _require(event["actor"] == self._binding["actor"], "reality actor mismatch")
            _require(event["id"] not in reality, "duplicate reality event")
            reality[event["id"]] = event
        # Support identity is independent of input order. The packet digest
        # below still records the exact replay prefix in its original order.
        known_subjects, known_times = {}, {}
        for key in sorted(reality):
            row = reality[key]
            if row["state"] == "active":
                ref = (key, row["version"])
                known_subjects.setdefault(row["subject"], []).append(ref)
                known_times.setdefault(row["at_utc"], []).append(ref)
        candidates = []
        request_ids = set()
        candidate_ids = set()
        for raw in requests:
            request = _request(raw)
            _require(request["id"] not in request_ids, "duplicate dream request")
            request_ids.add(request["id"])
            sources = []
            for source_id in request["sources"]:
                _require(source_id in reality, "unknown dream source")
                sources.append(reality[source_id])
            candidate = _candidate(request, sources, self._binding, known_subjects, known_times)
            _require(candidate["id"] not in candidate_ids, "duplicate dream candidate")
            candidate_ids.add(candidate["id"])
            candidates.append(candidate)
        source_digest = _digest(tuple(
            {key: row[key] for key in sorted(_EVENT_FIELDS)} for row in reality.values()))
        return _freeze(dict(
            schema="heart.dream.shadow.v1",
            binding=self._binding,
            as_of_utc=now_utc,
            reality=dict(source_count=len(reality), digest=source_digest, write_count=0),
            candidates=candidates,
            memory_eligible=False,
            persistent=False,
        ))
