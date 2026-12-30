"""Single-writer projection of a host-authenticated relationship review stream.

The host owns identity, source classification, claim and episode identity, and
the completeness of the stream. Chat messages cannot issue review receipts.
Only the latest explicit review occupies the shared relationship slot.
Within a book, the first receipt for a claim and episode bounds all aliases.
Reclassifying a temporary address as durable requires independent evidence.
"""
from __future__ import annotations

from dataclasses import dataclass
import json

from s90_integrated.schema import ContractError, validate_span
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.integration.views import _freeze
from s90_lanes.relationship_relevance import REVIEW_ID

_BASE = {"scope", "agent", "audience", "seq", "at_utc", "action"}
_FIELDS = {
    "source": {"id", "version", "speaker", "basis", "claim", "episode", "text",
               "start", "end", "share", "expires_utc"},
    "withdraw": {"id", "version"},
    "confirm": {"supports", "expires_utc"},
    "revoke": {"review"},
}
_BASES = ("direct_relation", "habit_observation", "temporary_address", "inference", "reported")


def _positive(value):
    if type(value) is not int or value < 1:
        raise ContractError("expected a positive integer reference")
    return value


def _episode(source):
    return source["claim"], source["episode"]


@dataclass
class _Grant:
    """One claim in one host episode, shared by all of its source IDs."""

    basis: str
    expires_utc: int
    correction: int | None = None
    retired: bool = False


class RelationshipBook:
    """Bounded audit stream. Replay from position one into a new book on restart."""

    def __init__(self, *, channel, room, visibility, agent, audience):
        if visibility not in ("private", "group") or agent == audience:
            raise ContractError("invalid relationship boundary")
        self._visibility = visibility
        self._scope = _text(json.dumps([_text(channel), visibility, _text(room)],
                                       ensure_ascii=False, separators=(",", ":")))
        self._binding = dict(scope=self._scope, agent=_text(agent), audience=_text(audience))
        self._log = []
        self._heads = {}
        self._profiles = []
        self._review = None
        self._grants = {}
        self._blocked = False
        self._now = 0

    @property
    def scope(self):
        return self._scope

    def _clock(self, now):
        if _timestamp(now) < self._now:
            raise ContractError("relationship clock moved backwards")
        self._now = now

    def _validate(self, event):
        if not isinstance(event, dict):
            raise ContractError("expected a relationship receipt")
        row = dict(event)
        action = _text(row.get("action"))
        if action not in _FIELDS or row.keys() != _BASE | _FIELDS[action]:
            raise ContractError("unexpected relationship fields")
        if any(_text(row[key]) != value for key, value in self._binding.items()):
            raise ContractError("relationship identity mismatch")
        _positive(row["seq"])
        if _timestamp(row["at_utc"]) > self._now:
            raise ContractError("future relationship receipt")
        if "expires_utc" in row and _timestamp(row["expires_utc"]) <= row["at_utc"]:
            raise ContractError("invalid grant interval")
        if action in ("source", "withdraw"):
            _text(row["id"])
            _positive(row["version"])
        if action == "source":
            if (_text(row["speaker"]) != self._binding["audience"]
                    or _text(row["basis"]) not in _BASES
                    or _text(row["share"]) not in ("none", self._visibility)):
                raise ContractError("invalid source or audience grant")
            _text(row["claim"])
            _text(row["episode"])
            _text(row["text"])
            validate_span([0, row["start"], row["end"]], [row])
            _text(self._excerpt(row))
        elif action == "confirm":
            refs = row["supports"]
            if type(refs) is not list or not 1 <= len(refs) <= 8:
                raise ContractError("expected one to eight supporting positions")
            row["supports"] = [_positive(ref) for ref in refs]
        elif action == "revoke":
            _positive(row["review"])
        return row

    @staticmethod
    def _excerpt(row):
        material = row["text"].encode("utf-16-le")
        return material[2 * row["start"]:2 * row["end"]].decode("utf-16-le")

    def _live_source(self, source, at):
        if (source["action"] != "source" or self._heads[source["id"]] is not source
                or source["share"] == "none" or at >= source["expires_utc"]):
            return False
        grant = self._grants[_episode(source)]
        return (not grant.retired and source["basis"] == grant.basis and at < grant.expires_utc
                and grant.correction in (None, source["seq"]))

    def _supports(self):
        if not self._review:
            return set()
        return {_episode(self._log[ref - 1]) for ref in self._review["supports"]}

    def _confirm(self, row):
        refs = row["supports"]
        if refs != sorted(set(refs)) or refs[-1] >= row["seq"]:
            raise ContractError("expected distinct prior sources in stream order")
        sources = [self._log[ref - 1] for ref in refs]
        # Replay at receipt time. Only view and PAS use the read clock.
        if any(not self._live_source(source, row["at_utc"]) for source in sources):
            raise ContractError("support is stale, unshared or retired")
        last = sources[-1]
        if any((source["claim"], source["basis"]) != (last["claim"], last["basis"]) for source in sources):
            raise ContractError("support must address one proposition")
        episodes = {_episode(source) for source in sources}
        if len(episodes) != len(sources):
            raise ContractError("duplicate episode")
        if episodes & self._supports():
            raise ContractError("replacement requires fresh sources")
        if last["basis"] == "habit_observation":
            if len(episodes) < 2:
                raise ContractError("a habit requires independent episodes")
            kind = "stable_habit"
        elif last["basis"] == "direct_relation":
            kind = "confirmed_relation"
        else:
            raise ContractError("not a durable source")
        expiry = min(row["expires_utc"], *(source["expires_utc"] for source in sources),
                     *(self._grants[key].expires_utc for key in episodes))
        self._retire()
        for key in episodes:
            self._grants[key].expires_utc = expiry
        self._review = dict(kind=kind, claim=last["claim"], seq=row["seq"], supports=refs,
                            expires_utc=expiry, text=self._excerpt(last))
        self._emit(row, text=self._review["text"], expires_utc=expiry, allow_context=True,
                   evidence_id=REVIEW_ID, evidence_version=row["seq"])

    def _emit(self, row, **fields):
        self._profiles.append(dict(self._binding, origin="relationship.confirmed", id="relationship",
                                   version=len(self._profiles) + 1, at_utc=row["at_utc"], **fields))

    def _retire(self, *, keep=None):
        for key in self._supports():
            if key != keep:
                self._grants[key].retired = True
        self._review = None

    def _update_source(self, row, previous):
        # Preserve an explicit withdrawal of an exact support even when its
        # deadline has passed. An expired, unused alias has no such authority.
        if previous and (self._live_source(previous, row["at_utc"])
                         or self._review and previous["seq"] in self._review["supports"]):
            key = _episode(previous)
            grant = self._grants[key]
            correction = (row["action"] == "source" and _episode(row) == key
                          and row["basis"] == grant.basis and row["share"] != "none")
            if key in self._supports():
                self._retire(keep=key if correction else None)
                self._emit(row, withdrawn=True)
            if correction:
                # Require a fresh review of this exact version. A correction
                # cannot extend the original grant.
                grant.correction = row["seq"]
                grant.expires_utc = min(grant.expires_utc, previous["expires_utc"], row["expires_utc"])
            else:
                grant.retired = True
        if row["action"] == "source":
            # New IDs cannot change the original classification, reopen a
            # withdrawn episode or extend its deadline.
            self._grants.setdefault(_episode(row), _Grant(row["basis"], row["expires_utc"],
                                                         retired=row["share"] == "none"))
        self._heads[row["id"]] = row

    def append(self, event, *, now_utc):
        """Accept one exact next receipt or an identical redelivery. Never backfill gaps."""
        self._clock(now_utc)
        if self._blocked:
            raise ContractError("relationship stream exhausted")
        row = self._validate(event)
        position = row["seq"]
        if position <= len(self._log):
            if self._log[position - 1] != row:
                raise ContractError("conflicting relationship redelivery")
            return False
        if len(self._log) == 256:
            self._blocked = True
            if self._review:
                self._retire()
                self._emit(dict(at_utc=self._now), withdrawn=True)
            raise ContractError("relationship stream exhausted")
        if (position != len(self._log) + 1
                or self._log and row["at_utc"] < self._log[-1]["at_utc"]):
            raise ContractError("invalid stream position or time")
        if row["action"] == "confirm":
            self._confirm(row)
        elif row["action"] == "revoke":
            if not self._review or row["review"] != self._review["seq"]:
                raise ContractError("revoke must name the current review")
            self._retire()
            self._emit(row, withdrawn=True)
        else:
            previous = self._heads.get(row["id"])
            if (row["version"] != (previous["version"] + 1 if previous else 1)
                    or not previous and row["action"] == "withdraw"
                    or previous and previous["action"] == "withdraw"):
                raise ContractError("invalid source transition")
            self._update_source(row, previous)
        self._log.append(row)
        return True

    def view(self, *, now_utc):
        """Redact all unreviewed text and expose only live, exact source coordinates."""
        self._clock(now_utc)
        review = self._review
        if review and review["expires_utc"] <= self._now:
            review = None
        sources = [dict(id=row["id"], version=row["version"], seq=row["seq"], basis=row["basis"],
                        span_utf16=[row["start"], row["end"]]) for row in self._heads.values()
                   if self._live_source(row, self._now)]
        return _freeze(dict(self._binding, position=len(self._log), status="blocked" if self._blocked else "current",
                            sources=[] if self._blocked else sources, confirmed=review))

    def host_profiles(self, *, now_utc):
        """Private PAS input, including tombstones. Never show the journal to the audience."""
        self._clock(now_utc)
        return _freeze(self._profiles)
