"""Offline, single-publication PAS input. The host owns both current pins."""
from hashlib import sha256
from threading import Lock

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.personality import PersonalitySession, _encode, _require
from s90_lanes.personality_delivery import _snapshot
from s90_lanes.personality_evolution import PersonalityEvolution
from s90_lanes.personality_preference import PreferenceSession

_HOST_REVIEWS = object()


def approval_digest(checkpoint, publication, *, occasion):
    """Digest for a host's independent review. Computing it grants no permission."""
    _require(type(checkpoint) is bytes and type(publication) is dict, "invalid voice inputs")
    envelope = dict(schema="heart.reviewed.voice.v1", occasion=_text(occasion),
                    log=sha256(checkpoint).hexdigest(), publication=publication)
    try:
        return sha256(_encode(envelope)).hexdigest()
    except (ValueError, TypeError, RecursionError) as exc:
        raise ContractError("invalid voice catalog") from exc


class ReviewedVoice:
    """Accept exactly one reviewed pair of immutable log and expression catalog.

    latest() returns the current (log digest, joint approval digest) from
    trusted storage. The host must serialize updates with actual consumption.
    The local session only returns shadow packets and never publishes traits.
    For editions with user preferences, supply latest_preference(review_seq)
    to check the source grants inside the two edition checks. Omission retains
    the host-only review policy.
    """

    def __init__(self, *, checkpoint, publication, latest, scope, actor, audience, reviewer,
                 occasion, basis, now_utc, zone, tokenizer, count_tokens, budget_tokens, budget_utf16=256,
                 latest_preference=_HOST_REVIEWS):
        _require(callable(latest), "missing voice watermarks")
        self._lock = Lock()
        self._latest = latest
        self._closed = False
        # Validate the original types and pin the exact snapshot used by PAS
        # before any host callback can replace the supplied catalog.
        settings = dict(scope=scope, agent=actor, audience=audience, publication=publication,
                        zone=zone, tokenizer=tokenizer, count_tokens=count_tokens,
                        budget_tokens=budget_tokens, budget_utf16=budget_utf16)
        if latest_preference is _HOST_REVIEWS:
            catalog = self._session = PersonalitySession(**settings)
        else:
            self._session = PreferenceSession(latest=latest_preference, **settings)
            catalog = self._session._live
        p = catalog._publication
        approval = approval_digest(checkpoint, p, occasion=occasion)
        self._pins = sha256(checkpoint).hexdigest(), approval
        self._check()
        book = PersonalityEvolution._restore_pinned(checkpoint, scope=scope, actor=actor, audience=audience,
                                                    reviewer=reviewer, expected_sha256=self._pins[0])
        current = book.snapshot()["current"]
        # A rollback derived here on expiry is not in the jointly approved
        # log. The host must first commit it and approve the new edition.
        self._now = _timestamp(now_utc)
        _require(book.snapshot(now_utc=self._now)["current"] == current,
                 "unpublished expiry rollback")
        _require(current["edition"] == p["edition"] and current["revision"] == p["revision"]
                 and p["basis"] == _text(basis), "wrong personality edition or basis")
        traits = current["traits"]
        _require(catalog._defaults.get(occasion) == (traits["tone"], traits["length"]),
                 "unmatched personality default")
        self._end = p["expires_utc"]
        _require(current.get("at_utc", 0) <= p["at_utc"] <= self._now < self._end,
                 "invalid voice lifetime")
        # Advance only this private replay. A profile cannot promise a longer
        # lifetime than a known expiry on any ancestor of the edition.
        _require(book.snapshot(now_utc=self._end - 1)["current"] == current, "support expires before voice")
        self._check()

    def _check(self, journals=None, saved=None):
        _require(not self._closed, "closed voice")
        self._closed = True
        if journals is not None and saved is None:
            saved = _snapshot(journals)
        pins = self._latest()
        _require(type(pins) is tuple and len(pins) == 2 and all(type(p) is str for p in pins)
                 and pins == self._pins, "stale voice")
        if journals is not None:
            _require(_snapshot(journals) == saved, "voice journals changed")
        self._closed = False
        return saved

    def begin(self, messages, *, decisions, through, now_utc, activities):
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize voice reads")
        try:
            journals = messages, activities, decisions
            saved = self._check(journals)
            now = _timestamp(now_utc)
            _require(now >= self._now, "voice clock regression")
            self._now = now
            _require(now < self._end, "expired voice")
            try:
                return self._session.begin(messages, decisions=decisions, through=through,
                                           now_utc=now, activities=activities)
            finally:
                self._check(journals, saved)
        finally:
            self._lock.release()
