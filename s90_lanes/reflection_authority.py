"""Independent local progress for one host-attested private reflection stream.

The trusted host authenticates both parties and the clock. Only its writer
calls announce, before releasing replicas. Keep this file and creation ID
separate from them. Retry any uncommitted announcement before serving reads.
"""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from uuid import uuid4

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.capability.local_draft import _database
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.reflection import _require
from s90_lanes.reflection_index import IndexedReflection
from s90_lanes.reflection_recovery import _encode

_LIMIT = 256
_STOP = _LIMIT + 1
_SCHEMA = """CREATE TABLE authority(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    clock INTEGER NOT NULL, announced INTEGER NOT NULL, seen INTEGER NOT NULL,
    prefix BLOB NOT NULL, checksum BLOB NOT NULL)"""


def _snapshot(records):
    # A valid row contains only immutable scalars and immutable parent links.
    if type(records) is not list or len(records) > _LIMIT:
        return None
    return [r.copy() if type(r) is dict else None for r in records.copy()]


def _digest(rows):
    # Called only after IndexedReflection has validated every value, including
    # exact tuple links, strict integers and well-formed Unicode.
    return sha256(_encode(rows)).digest()


def _state(identity, clock, high, seen, prefix):
    check = sha256(identity + _encode([clock, high, seen]) + prefix).digest()
    return clock, high, seen, prefix, check


def provision(path, *, stream, agent, audience, scope):
    """Create once in a private directory. Losing the authority blocks replay."""
    creation = uuid4().hex
    host = LineageAuthority(path, creation, stream=stream, agent=agent,
                            audience=audience, scope=scope)
    os.close(os.open(host._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _database(host._path) as db:
        db.execute(_SCHEMA)
        db.execute("INSERT INTO authority VALUES (1,?,?,?,?,?)",
                   _state(host._identity, 0, 0, 0, _digest([])))
    return creation


class LineageAuthority:
    """Persist a validated prefix and any higher announcement without its payload."""

    def __init__(self, path, creation, *, stream, agent, audience, scope):
        self._path = Path(path).absolute()
        self._binding = dict(stream=stream, agent=agent, audience=audience, scope=scope)
        IndexedReflection(**self._binding)
        identity = ["heart.reflection.authority.v1", _text(creation), self._binding]
        self._identity = sha256(_encode(identity)).digest()

    @contextmanager
    def _progress(self):
        try:
            with _database(self._path) as db:
                _require([r[0] for r in db.execute("SELECT sql FROM sqlite_master")] == [_SCHEMA],
                         "unexpected lineage schema")
                row = db.execute("SELECT * FROM authority WHERE singleton=1").fetchone()
                _require(row is not None, "missing lineage progress")
                clock, high, seen, prefix, _ = row[1:]
                _require(type(high) is int and type(seen) is int
                         and 0 <= seen <= min(high, _LIMIT) and high <= _STOP
                         and type(prefix) is bytes and len(prefix) == 32
                         and row[1:] == _state(self._identity, _timestamp(clock), high, seen, prefix),
                         "invalid lineage progress or binding")
                yield db, row[1:5]
        except RecoveryError as error:
            raise ContractError("lineage store unavailable") from error

    def _save(self, db, old, new):
        if old != new:
            db.execute("UPDATE authority SET clock=?, announced=?, seen=?, prefix=?, checksum=?",
                       _state(self._identity, *new))

    def _validate(self, rows, now):
        return IndexedReflection(**self._binding).project(rows, through=len(rows), now_utc=now)

    def announce(self, records, *, through, now_utc):
        """Writer only. Even an incomplete delivery may fence older replicas."""
        rows = _snapshot(records)
        with self._progress() as (db, old):
            clock, high, seen, prefix = old
            declared = min(through, _STOP) if type(through) is int and through >= 0 else -1
            size = len(rows) if rows is not None else _STOP
            high = min(_STOP, max(high, declared, size))
            valid = False
            try:
                now = _timestamp(now_utc)
            except ContractError:
                now = -1
            cutoff = max(clock, now)
            if seen <= size and high <= _LIMIT:
                try:
                    self._validate(rows, cutoff)
                    _require(_digest(rows[:seen]) == prefix, "changed writer history")
                except ContractError:
                    # Never reattach a new control or derivation to another prefix.
                    if size > seen:
                        high = _STOP
                else:
                    seen, prefix = size, _digest(rows)
                    valid = declared == high == seen and now >= clock
            self._save(db, old, (cutoff, high, seen, prefix))
        _require(valid, "incomplete or conflicting lineage announcement")

    def project(self, records, *, audience, now_utc):
        """Reader only. A replica can advance the trusted clock but never the log."""
        _require(_text(audience) == self._binding["audience"], "wrong lineage reader")
        now = _timestamp(now_utc)
        rows = _snapshot(records)
        with self._progress() as (db, old):
            clock, high, seen, prefix = old
            stamp = (max(clock, now), high, seen, prefix)
            self._save(db, old, stamp)
        _require(now >= clock and high == seen and rows is not None and len(rows) == seen,
                 "stale or incomplete lineage replica")
        packet = self._validate(rows, now)
        _require(_digest(rows) == prefix, "changed lineage replica")
        with self._progress() as (_, current):
            _require(current == stamp, "superseded lineage read")
        return packet
