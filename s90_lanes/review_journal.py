"""Local, opt-in restart of a fixed reader's reviewed editions.

Provision an independent file once, outside the feedback replica and progress
store. The host protects all three, authenticates the writer, clock and every
command, and keeps the latest returned receipt separately. Never create an
empty journal to repair a missing one. Opening fences the preceding writer.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from uuid import uuid4

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _text
from s90_lanes.capability.local_draft import _database
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.evolution_batches import BatchedFeedbackEvolution
from s90_lanes.evolution_group import GroupFeedbackEvolution
from s90_lanes.feedback import _encode, _require
from s90_lanes.feedback_watermark import _digest
from s90_lanes.integration.views import _freeze


_SCHEMA = """CREATE TABLE editions(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    owner TEXT NOT NULL, data BLOB NOT NULL, checksum TEXT NOT NULL)"""
_MAX_EVENTS = 512
_MAX_BYTES = 1024 * 1024


def _identity(key, reader):
    return _digest(["review.v1", _text(key), reader._pin._identity, reader._book._book._seed])


def _receipt(identity, events):
    return str(len(events)) + ":" + _digest([identity, events])


def _state(identity, owner, events):
    data = _encode(events)
    _require(len(events) <= _MAX_EVENTS and len(data) <= _MAX_BYTES, "review journal full")
    return owner, data, _digest([identity, owner, events])


def provision_journal(path, progress, creation, **binding):
    """Return a creation ID and initial receipt for independent host custody."""
    reader = GroupFeedbackEvolution(progress, creation, **binding)
    with reader._pin._transaction():
        pass  # Verify the existing roster, database and creation before creating a file.
    key = uuid4().hex
    identity = _identity(key, reader)
    path = Path(path).absolute()
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _database(path) as db:
        db.execute(_SCHEMA)
        db.execute("INSERT INTO editions VALUES (1,?,?,?)", _state(identity, "", []))
    return key, _receipt(identity, [])


def _check_floor(identity, events, floor):
    try:
        n = int(_text(floor).partition(":")[0])
    except ValueError as exc:
        raise ContractError("invalid edition receipt") from exc
    _require(0 <= n <= len(events) and floor == _receipt(identity, events[:n]),
             "edition receipt mismatch")


@contextmanager
def _store(path, identity, floor):
    """A lost response can leave a longer valid journal, never a shorter one."""
    try:
        with _database(path) as db:
            _require([r[0] for r in db.execute("SELECT sql FROM sqlite_master")] == [_SCHEMA],
                     "unexpected edition storage")
            row = db.execute("SELECT * FROM editions WHERE singleton=1").fetchone()
            _require(row and type(row["data"]) is bytes and 0 < len(row["data"]) <= _MAX_BYTES,
                     "missing edition history")
            try:
                events = json.loads(row["data"])
            except (TypeError, ValueError, RecursionError) as exc:
                raise ContractError("invalid edition history or receipt") from exc
            _require(type(events) is list and type(row["owner"]) is str
                     and row[1:] == _state(identity, row["owner"], events),
                     "wrong edition journal or reader")
            _check_floor(identity, events, floor)
            yield db, row["owner"], events
    except RecoveryError as exc:
        raise ContractError("edition journal unavailable") from exc


def _save(db, identity, owner, events):
    db.execute("UPDATE editions SET owner=?, data=?, checksum=? WHERE singleton=1",
               _state(identity, owner, events))


def _cut(names, rows, lengths):
    # Aggregate the peer prefix bindings. Never copy their text into this log.
    return _digest([_digest(rows[name][:n]) for name, n in zip(names, lengths, strict=True)])


def _replay(reader, rows, events):
    seed = reader._book._book._seed
    book = BatchedFeedbackEvolution(**reader._book._binding, reviewer=seed["reviewer"],
                                    initial_traits=seed["initial_traits"])
    names = reader._pin._names
    index = names.index(reader._audience)
    # Only replay an earlier session's approval if its publication committed.
    # Rejected reviews, re-submissions, rolls and every observation remain.
    spent = {(e["writer"], e["command"]["proposal"]) for e in events
             if e["command"] and e["command"]["action"] == "publish"}
    for event in events:
        lengths = event["lengths"]
        _require(all(n <= len(rows[k]) for k, n in zip(names, lengths, strict=True))
                 and _cut(names, rows, lengths) == event["cut"], "edition prefix changed")
        command = event["command"]
        if command and command.get("decision") == "approve" and event["writer"] != reader._session:
            if (event["writer"], command["proposal"]) not in spent:
                command = None
        n = lengths[index]
        view = book.project(rows[reader._audience][:n], through=n,
                            now_utc=event["at"], command=command)
        _require(_digest(view["current"]) == event["edition"], "review replay drift")
    return book


class JournaledReview:
    """A single local reviewer. A receipt is a history bound, never a grant."""

    def __init__(self, path, key, progress, creation, *, floor, **binding):
        self._pid = os.getpid()
        self._resident = None
        self._reader = reader = GroupFeedbackEvolution(progress, creation, **binding)
        self._identity = _identity(key, reader)
        self._path = Path(path).absolute()
        with reader._pin._transaction(), _store(self._path, self._identity, floor) as state:
            db, _, events = state
            _save(db, self._identity, reader._session, events)
            self._floor = _receipt(self._identity, events)

    def __copy__(self):
        # An alias could retain an in-flight projection after a failed write.
        raise TypeError("reopen a review writer instead of copying it")

    def __deepcopy__(self, memo):
        raise TypeError("reopen a review writer instead of copying it")

    _reuse = False

    def _resume(self, book, rows, events, lengths, cut):
        # _store verified the entire receipt prefix and this writer. A lost
        # response could leave a longer journal. Never skip those events.
        # An intact progress database is not enough either. Recheck the
        # original annotated prefixes, including every other group member.
        if (book is not None and events and len(events) == int(self._floor.partition(":")[0])
                and events[-1]["lengths"] == lengths and events[-1]["cut"] == cut):
            return book
        return _replay(self._reader, rows, events)

    def project(self, records, *, through, now_utc, command=None):
        """Replay privately. Return only after durable commit at a current cut."""
        # A fork can inherit both a live approval and a held lock.
        _require(os.getpid() == self._pid, "reopen review in this process")
        reader = self._reader
        pin = reader._pin
        with reader._lock:
            # Consume the saved projection before any operation that may fail.
            previous, self._resident = self._resident, None
            with _store(self._path, self._identity, self._floor) as (_, owner, events):
                _require(owner == reader._session, "superseded review writer")
            rows, marks = reader._observe(records, through, now_utc)
            if command is not None:
                _require(type(command) is dict and all(type(k) is str and type(v) is str
                                                       for k, v in command.items()),
                         "invalid journal command")
                command = command.copy()
                _require(command.pop("review_session", None) == owner, "wrong review session")
            reader._validate(rows, now_utc)
            lengths = [len(rows[name]) for name in pin._names]
            cut = _cut(pin._names, rows, lengths)
            book = self._resume(previous, rows, events, lengths, cut)
            selected = rows[reader._audience]
            view = book.project(selected, through=len(selected), now_utc=now_utc, command=command)
            event = dict(lengths=lengths, cut=cut,
                         at=now_utc, command=command, writer=owner, edition=_digest(view["current"]))
            changed = (command is not None or not events or
                       any(events[-1][k] != event[k] for k in ("at", "cut", "edition")))
            # The original progress writer stays locked until edition commit.
            # Neither a failed command nor an uncertain commit leaks a live book.
            with pin._transaction() as (_, cutoff, latest):
                _require((cutoff, latest) == (now_utc, marks), "superseded review group")
                with _store(self._path, self._identity, self._floor) as (db, current, history):
                    _require(current == owner and history == events, "superseded review writer")
                    if changed:
                        events.append(event)
                        _save(db, self._identity, owner, events)
            self._floor = _receipt(self._identity, events)
            if self._reuse:
                self._resident = book
            return _freeze(dict(view, schema="heart.evolution.journal.v1",
                                review_session=owner, receipt=self._floor))


class ResidentReview(JournaledReview):
    """Opt in to one private projection per writer, never across reopens.

    Same journal, receipt and redelivery contract. A failed transition drops
    the projection. A different cut or writer requires full replay.
    """

    _reuse = True
