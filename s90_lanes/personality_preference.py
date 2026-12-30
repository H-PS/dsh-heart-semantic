"""Opt-in offline projection for editions whose reviews are user preferences.

The host supplies complete ordered journals and an independent, current approval
for the exact source, publication and review. A fingerprint alone grants nothing.
One writer and one monotonic clock domain per session. See preference_recovery.
"""
from hashlib import sha256
from threading import Lock
from time import monotonic
from typing import NamedTuple

from s90_integrated.schema import ContractError
from s90_lanes.integration.association import _authorized
from s90_lanes.integration.focus import _expiry
from s90_lanes.personality import PersonalitySession, _encode, _require
from s90_lanes.personality_delivery import _snapshot


class Approval(NamedTuple):
    revision: int
    turn: int
    digest: bytes


def binding(publication, source, turn, review):
    """Stable identity of the independently reviewed records, including their scopes."""
    return sha256(_encode(["preference.v1", publication, source, turn, review])).digest()


def _read(live, seq):
    try:
        stamp = live.latest(seq)
    finally:
        # A callback may append a revocation even when it then raises. Do
        # not let a retry or a checkpoint omit that unverified extension.
        try:
            _require(_snapshot(live.journals) == live.saved, "preference inputs changed")
        except ContractError:
            live._prefix.invalidate()
            live._committed = None
            raise
    # None is an authoritative denial. Transient host errors must raise.
    if stamp is None:
        live.observed[seq] = None
    _require(type(stamp) is Approval and type(stamp.revision) is int and stamp.revision > 0
             and type(stamp.turn) is int and 0 < stamp.turn < seq
             and type(stamp.digest) is bytes and len(stamp.digest) == 32,
             "missing or invalid preference approval")
    if seq in live.observed:
        prior = live.observed[seq]
        _require(prior is not None and (stamp == prior or stamp.revision > prior.revision),
                 "stale preference approval")
    # Observe a newer head even when its arrival prevents packet release.
    live.observed[seq] = stamp
    return stamp


class _Session(PersonalitySession):
    journals = None  # Recovery validates a private copy without live grant reads.

    def _resolve(self, messages, rows, selected):
        # Snapshot all three inputs after AttestedPrefix has seen the decisions.
        # Otherwise a malformed suffix can mask a valid revoke.
        if self.journals is not None:
            self.saved = _snapshot(self.journals)
        return super()._resolve(messages, rows, selected)

    def _current(self, journal, selected):
        current = super()._current(journal, selected)
        used = {v for v in selected["sources"].values() if type(v) is int}
        if not used:
            return current
        latest = {row["id"]: row for row in journal}
        for seq in sorted(used):
            self._authorize(seq, latest)
        return current

    def _authorize(self, seq, latest):
        stamp = _read(self, seq)
        decisions = self.journals[2]
        turn, review = decisions[stamp.turn - 1], decisions[seq - 1]
        _require(turn["action"] == "turn" and turn["occasion"] == review["occasion"],
                 "preference needs a source turn on the same occasion")
        if review["action"] == "correct":
            _require(stamp.turn > review["review"], "correction needs fresh preference evidence")
        for control in decisions[stamp.turn:seq-1]:
            if control["action"] == "revoke":
                revoked = decisions[control["review"] - 1]
                _require(revoked["occasion"] != review["occasion"],
                         "preference source predates revocation")
        # The full journal includes retired versions and duplicate deliveries.
        # A later edit, even with identical wording, requires a fresh review.
        source = latest.get(turn["id"])
        _require(source and source["version"] == turn["version"] and not source.get("withdrawn")
                 and source["speaker"] == self._identity["audience"]
                 and source.get("world", "conversation") == "conversation" and "reply_to" not in source
                 and source.get("allow_context") and source.get("long_term_intent"),
                 "expected current explicit long-term preference")
        _require(binding(self._publication, source, turn, review) == stamp.digest,
                 "wrong preference binding")
        deadline = _expiry(source)
        now = monotonic()
        _require(now < deadline, "expired preference source")
        # A direct source must pass the same speaker and quotation exclusions
        # as PAS, even when it is older than the active decoder window.
        _require(next(_authorized([source], self._identity["audience"], now=now), None) == 0,
                 "unauthorized preference source")
        self.pending.append((seq, stamp, deadline))


class PreferenceSession:
    """Check only review axes contributing to this turn, before PAS and on release."""

    def __init__(self, *, latest, **settings):
        _require(callable(latest), "missing preference reader")
        self._lock = Lock()
        self._live = _Session(**settings)
        self._live.latest = latest
        self._live.observed = {}

    def begin(self, messages, *, decisions, through, now_utc, activities):
        _require(self._lock.acquire(blocking=False), "serialize preference reads")
        live = self._live
        try:
            live.pending = []
            live.journals = messages, activities, decisions
            packet = live.begin(messages, decisions=decisions, through=through,
                                now_utc=now_utc, activities=activities)
            for seq, stamp, _ in live.pending:
                _require(_read(live, seq) == stamp, "preference approval changed")
            if live.pending:
                _require(monotonic() < min(end for _, _, end in live.pending),
                         "expired preference source")
            return packet
        finally:
            live.pending = live.journals = live.saved = None
            self._lock.release()
