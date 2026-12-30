"""Opt-in private review with a separate progress database for an annotated group.

The host provisions the file once with feedback_watermark.provision and
authenticates every complete delivery, clock, reader and review command.
Give one writer the review session for an audience. Only the observation
watermarks survive reopening. No edition is written to a personality store.
"""
from threading import Lock
from uuid import uuid4

from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.evolution_batches import BatchedFeedbackEvolution
from s90_lanes.evolution_feedback import _supports
from s90_lanes.feedback import _require
from s90_lanes.feedback_group import _reserve
from s90_lanes.feedback_watermark import PinnedFeedbackGroup, _advance, _snapshot, _state
from s90_lanes.integration.views import _freeze


class GroupFeedbackEvolution:
    """One fixed reader. Peers can veto a cut, never supply personal support."""

    def __init__(self, path, creation, *, group, members, audience, reviewer, initial_traits):
        self._pin = PinnedFeedbackGroup(path, creation, group=group, members=members)
        self._members = {m["audience"]: m for m in self._pin._binding["members"]}
        self._audience = _text(audience)
        _require(self._audience in self._members, "unknown review reader")
        binding = self._members[audience].copy()
        _require(binding.pop("effect_binding") is None, "review requires a private message stream")
        self._book = BatchedFeedbackEvolution(**binding, reviewer=reviewer, initial_traits=initial_traits)
        # Public correlation ID, never an authorization grant. A fresh session
        # can independently produce the same proposal and edition identifiers.
        self._session = uuid4().hex
        self._lock = Lock()
        self._uncertain = False

    def _observe(self, records, through, now):
        pin = self._pin
        _timestamp(now)
        # Bind the original annotations too. Stripping them before hashing
        # would permit a new occasion on an already observed display.
        rows, counts, present = _snapshot(pin._names, records, through)
        with pin._transaction() as (db, cutoff, previous):
            marks, complete = _advance(pin._names, previous, rows, counts)
            when = max(cutoff, now)
            if marks != previous or when != cutoff:
                db.execute("UPDATE progress SET state=?, checksum=?",
                           _state(pin._identity, when, marks))
        _require(present and complete and when == now, "incomplete or stale review group")
        return rows, marks

    def _validate(self, rows, now):
        owners = {}
        for name, binding in self._members.items():
            # Full typed replay before reserving even invalidated receipts.
            # Do not retain a peer's supports, objections or annotations.
            _supports(rows[name], binding, now)
            _reserve(owners, name, rows[name])

    def project(self, records, *, through, now_utc, command=None):
        """Observe partial batches too. Apply a command only to a still-current cut."""
        with self._lock:
            _require(not self._uncertain, "review session recovery required")
            rows, marks = self._observe(records, through, now_utc)
            if command is not None:
                _require(type(command) is dict and all(type(k) is str for k in command),
                         "invalid group review command")
                command = command.copy()
                _require(_text(command.pop("review_session", None)) == self._session,
                         "wrong review session")
            self._validate(rows, now_utc)
            selected = rows[self._audience]
            # A check after applying a command would allow a stale publication
            # to mutate the next view even if the current result was withheld.
            with self._pin._transaction() as (_, cutoff, latest):
                _require((cutoff, latest) == (now_utc, marks), "superseded review group")
                view = self._book.project(selected, through=len(selected), now_utc=now_utc,
                                          command=command)
                # If the final transaction exit fails, quarantine this book.
                self._uncertain = True
            self._uncertain = False
            return _freeze(dict(view, schema="heart.evolution.group.v1", review_session=self._session))
