"""Opt-in personality delivery under one host's non-reentrant delivery lock."""
from contextlib import contextmanager
from threading import Lock

from s90_integrated.schema import ContractError
from s90_lanes import personality_epoch as epoch
from s90_lanes.personality import _encode, _require

_LOCK = type(Lock())


def resume(raw, *, source_epoch, read_epoch, read_pin, delivery_lock, publish,
           messages, activities, decisions, through, now_utc, **settings):
    """Resume privately, repinning the checkpoint before admitting the next turn.

    All host writers must share delivery_lock. read_epoch identifies the actual
    monotonic clock domain and read_pin supplies the independently held latest
    pin. publish(expected_pin, epoch, raw) must atomically compare and commit
    both bytes and pin, returning True only after confirmation. After a failed
    publication the host must reconcile its own records before retrying.
    """
    _require(type(delivery_lock) is _LOCK and all(map(callable, (read_epoch, read_pin, publish))),
             "invalid personality host")
    host = _Delivery(delivery_lock, read_epoch, read_pin, publish)
    with _locked(delivery_lock):
        journals = (messages, activities, decisions)
        saved = _snapshot(journals)
        host._pin = epoch.pin(raw, epoch=source_epoch)
        live = epoch.restore(raw, source_epoch=source_epoch, read_head=host._head,
                             messages=messages, activities=activities, decisions=decisions,
                             through=through, now_utc=now_utc, **settings)
        host._commit(live, journals, saved)
    return host


@contextmanager
def _locked(lock):
    _require(lock.acquire(blocking=False), "serialize personality delivery")
    try:
        yield
    finally:
        lock.release()


def _snapshot(journals):
    _require(all(type(rows) is list and len(rows) <= 256 and all(type(r) is dict for r in rows)
                 for rows in journals), "expected bounded host journals")
    try:
        return _encode(journals)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ContractError("invalid personality journals") from exc


class _Delivery:
    def __init__(self, lock, read_epoch, read_pin, publish):
        self._lock = lock
        self._read_epoch = read_epoch
        self._read_pin = read_pin
        self._publish = publish
        self._live = None
        self._domain = None

    def _head(self):
        domain = epoch._epoch(self._read_epoch())
        if self._domain is None:
            self._domain = domain
        _require(domain == self._domain, "changed host epoch")
        return domain, self._read_pin()

    def _check(self, expected, journals, saved):
        epoch._current(self._head, expected)
        _require(_snapshot(journals) == saved, "changed personality journals")

    def _commit(self, live, journals, saved):
        raw = live.checkpoint()
        next_pin = epoch.pin(raw, epoch=self._domain)
        self._check(self._pin, journals, saved)
        if next_pin != self._pin:
            _require(self._publish(self._pin, self._domain, raw) is True,
                     "unconfirmed personality publication")
            self._check(next_pin, journals, saved)
        self._pin = next_pin
        self._live = live

    def begin(self, messages, *, activities, decisions, through, now_utc):
        """On failure discard the local cursor, even if publication may have succeeded."""
        with _locked(self._lock):
            live, self._live = self._live, None
            _require(live is not None, "reload personality delivery")
            journals = (messages, activities, decisions)
            saved = _snapshot(journals)
            self._check(self._pin, journals, saved)
            result = live.begin(messages, activities=activities, decisions=decisions,
                                through=through, now_utc=now_utc)
            self._commit(live, journals, saved)
            return result
