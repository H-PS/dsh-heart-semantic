"""Explicit in-process background proposals from a trusted actor's current snapshot.

One worker belongs to one host stream. Submit the complete authorized snapshot
on every revision or withdraw it. The host must check its current revision and
permission at consumption. Nothing here writes memory or runs external actions.
"""
from concurrent.futures import ThreadPoolExecutor
from threading import Condition

from s90_lanes.dreaming import DreamSession, _event, _require, _text, _timestamp


def _capture(events):
    _require(type(events) is list and len(events) <= 128, "invalid event list")
    rows = []
    for event in events.copy():
        _require(type(event) is dict, "invalid event")
        value = event.copy()
        _require(all(type(k) is str for k in value)
                 and all(type(v) in (str, int) for v in value.values()), "invalid event fields")
        rows.append(value)
    return rows


def _validate(rows, actor, now):
    seen = set()
    for row in rows:
        _event(row, now)
        _require(row["actor"] == actor and row["id"] not in seen, "foreign or duplicate event")
        seen.add(row["id"])


def propose(events, *, actor, now_utc, limit=6):
    """Offer one proposal per feasible family in a deterministic priority order."""
    _require(type(limit) is int and 1 <= limit <= 6, "expected one to six branches")
    rows = _capture(events)
    _validate(rows, _text(actor), _timestamp(now_utc))
    active = sorted((r for r in rows if r["state"] == "active"),
                    key=lambda r: (-r["at_utc"], r["id"]))
    if not active:
        return []
    anchor = active[0]
    requests = []

    def offer(kind, source=anchor, other=None, **changes):
        if len(requests) >= limit:
            return
        request = dict(id=kind, kind=kind, sources=[source["id"]], subject=source["subject"],
                       at_utc=source["at_utc"], polarity=source["polarity"])
        if other is not None:
            request["sources"].append(other["id"])
        requests.append(request | changes)

    offer("reflection")
    offer("counterfactual", polarity="negated" if anchor["polarity"] == "positive" else "positive")
    # The newest observation may be the only one of its polarity. Find the
    # newest compatible pair elsewhere without comparing all ordered pairs.
    groups = {}
    for row in active:
        groups.setdefault(row["polarity"], []).append(row)
    pair = next((group for group in groups.values() if len(group) > 1), None)
    if pair:
        left, right = pair[:2]
        offer("association", left, right)
        offer("recombination", left, right, subject=right["subject"], at_utc=left["at_utc"])
    for field, kind in (("subject", "alternate_subject"), ("at_utc", "alternate_time")):
        alternative = next((row[field] for row in active if row[field] != anchor[field]), None)
        if alternative is not None:
            offer(kind, **{field: alternative})
    return requests


class DreamWorker:
    """One running projection, one replaceable pending snapshot, one consumption."""

    def __init__(self, *, scope, actor, clock, limit=6):
        _require(type(limit) is int and 1 <= limit <= 6 and callable(clock), "invalid dream controls")
        self._session = DreamSession(scope=scope, actor=actor, max_candidates=limit)
        self._actor, self._clock, self._limit = actor, clock, limit
        self._gate = Condition()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dream")
        self._revision = self._announced = self._observed = 0
        self._ready = self._pending = self._expires = None
        self._running = self._closed = False

    def _advance(self, revision):
        _require(not self._closed and type(revision) is int and revision > self._revision
                 and revision >= self._announced,
                 "closed or stale dream stream")
        self._revision = revision
        self._ready = self._pending = self._expires = None

    def _observe(self, revision, stamp):
        _require(not self._closed and revision == self._revision and revision >= self._announced,
                 "dream superseded")
        if stamp < self._observed:
            self._ready = self._pending = self._expires = None
            _require(False, "dream clock regression")
        self._observed = stamp

    def submit(self, events, *, revision, expires_utc):
        """A newer host revision supersedes old work even if its payload is invalid."""
        with self._gate:
            self._advance(revision)
        rows = _capture(events)
        now = _timestamp(self._clock())
        with self._gate:
            self._observe(revision, now)
            _require(now < _timestamp(expires_utc), "dream permission expired")
            _validate(rows, self._actor, now)
            self._pending = (revision, rows, now)
            self._expires = expires_utc
            if not self._running:
                self._pool.submit(self._drain)
                self._running = True

    def withdraw(self, *, revision):
        with self._gate:
            self._advance(revision)

    def _drain(self):
        while True:
            with self._gate:
                if self._pending is None:
                    self._running = False
                    self._gate.notify_all()
                    return
                revision, events, now = self._pending
                self._pending = None
            try:
                requests = propose(events, actor=self._actor, now_utc=now, limit=self._limit)
                packet = self._session.project(events, requests, now_utc=now)
            except Exception:
                # No fallback to a previous snapshot or retention of a traceback
                # containing private event text. The host sees a failed result.
                packet = None
            with self._gate:
                if revision == self._revision and self._expires is not None:
                    self._ready = packet
                    if packet is None:
                        self._expires = None

    def wait(self, timeout=None):
        with self._gate:
            return self._gate.wait_for(lambda: not self._running, timeout)

    def take(self, *, revision):
        """Pass the latest verified host revision. Never returns old work."""
        with self._gate:
            _require(not self._closed and type(revision) is int and revision > 0, "invalid dream revision")
            if revision > self._revision:
                self._announced = max(self._announced, revision)
                self._pending = self._ready = self._expires = None
            _require(revision == self._revision and self._expires is not None, "dream unavailable")
        try:
            now = _timestamp(self._clock())
        except Exception:
            # A failed clock read voids this grant, never a newer host grant.
            with self._gate:
                if revision == self._revision:
                    self._pending = self._ready = self._expires = None
            raise
        with self._gate:
            self._observe(revision, now)
            _require(self._expires is not None, "dream unavailable")
            if now >= self._expires:
                self._pending = self._ready = self._expires = None
                _require(False, "dream permission expired")
            _require(self._ready is not None, "dream unavailable")
            packet = self._ready
            self._ready = self._expires = None
            return packet

    def close(self):
        with self._gate:
            self._closed = True
            self._pending = self._ready = self._expires = None
        self._pool.shutdown(wait=True)
