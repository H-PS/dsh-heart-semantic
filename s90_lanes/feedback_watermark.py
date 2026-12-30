"""Opt-in, local observation of a trusted host's fixed feedback group.

Keep the progress file and its creation ID independently of the log replica.
The host authenticates both the reader and all scalar deliveries, supplies a
trusted clock and retries any delivery not known to have committed. A bad new
row can stop the group. Never recreate the file as a fallback on read failure.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.capability.local_draft import _database
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.feedback import _encode, _require
from s90_lanes.feedback_group import FeedbackGroup, _roster

_SCHEMA = """CREATE TABLE progress(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    identity TEXT NOT NULL, state BLOB NOT NULL, checksum TEXT NOT NULL)"""
_LIMIT = 256
# An impossible announced length persists loss of an unrepresentable suffix.
_STOPPED = _LIMIT + 1


def _digest(item):
    return sha256(_encode(item)).hexdigest()


def _binding(group, members):
    # Reuse group validation and canonical ordering. No caller-owned binding
    # or unvalidated effect dictionary is retained.
    roster = _roster(members)
    bindings = [dict(s._binding, effect_binding=s._effects) for s in roster.values()]
    return dict(group=_text(group), members=bindings), tuple(roster)


def _state(identity, cutoff, marks):
    data = _encode([cutoff, marks])
    return data, _digest([identity, cutoff, marks])


def provision(path, *, group, members):
    """Create once in a private host directory, before the first observation."""
    binding, names = _binding(group, members)
    creation = uuid4().hex
    identity = _digest([creation, binding])
    initial = _state(identity, 0, [[0, 0, _digest([])] for _ in names])
    path = Path(path).absolute()
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _database(path) as db:
        db.execute(_SCHEMA)
        db.execute("INSERT INTO progress VALUES (1,?,?,?)", (identity, *initial))
    return creation


def _representable(row):
    # JSON escapes can alias a surrogate pair and a valid single code point.
    # Check decimal conversion here too, before any progress transaction.
    try:
        for key, value in row.items():
            if type(key) is not str or type(value) not in (str, int, bool):
                return False
            key.encode("utf-8")
            if type(value) is str:
                value.encode("utf-8")
            elif type(value) is int:
                str(value)
    except ValueError:
        return False
    return True


def _snapshot(names, records, through):
    # Missing vectors never authorize delivery. Retain the other observations
    # even when the host cannot yet supply all the records or counts.
    copies, watermarks = {}, {}
    records = records.copy() if type(records) is dict else {}
    through = through.copy() if type(through) is dict else {}
    complete = all(all(type(k) is str for k in v) and v.keys() == set(names)
                   for v in (records, through))
    for name in names:
        items = records.get(name, [])
        mark = through.get(name)
        watermarks[name] = min(mark, _STOPPED) if type(mark) is int and mark >= 0 else -1
        rows = []
        if type(items) is not list or len(items) > _LIMIT:
            watermarks[name] = _STOPPED
        else:
            for item in items.copy():
                row = item.copy() if type(item) is dict else None
                if row is None or not _representable(row):
                    watermarks[name] = _STOPPED
                    break
                rows.append(row)
        copies[name] = rows
    return copies, watermarks, complete


def _advance(names, previous, records, through):
    """Merge independently. A late peer cannot erase another peer's new undo."""
    marks = []
    complete = True
    for name, (announced, seen, digest) in zip(names, previous, strict=True):
        rows = records[name]
        n = len(rows)
        high = max(announced, through[name], n)
        if n < seen or _digest(rows[:seen]) != digest:
            complete = False
            if n > seen:
                # Two incompatible histories and a new tail. Neither can
                # safely supersede the other without host reconciliation.
                high = _STOPPED
        elif n > seen:
            seen, digest = n, _digest(rows)
        marks.append([high, seen, digest])
        complete &= n == through[name] == high
    return marks, complete


class PinnedFeedbackGroup:
    """Serialize observations across readers. Only the chosen view may escape."""

    def __init__(self, path, creation, *, group, members):
        self._path = Path(path).absolute()
        self._binding, self._names = _binding(group, members)
        self._identity = _digest([_text(creation), self._binding])

    @contextmanager
    def _transaction(self):
        try:
            with _database(self._path) as db:
                _require([r[0] for r in db.execute("SELECT sql FROM sqlite_master")] == [_SCHEMA],
                         "unexpected feedback storage")
                row = db.execute("SELECT * FROM progress WHERE singleton=1").fetchone()
                _require(row is not None and row["identity"] == self._identity
                         and type(row["state"]) is bytes and 0 < len(row["state"]) <= 2048,
                         "wrong feedback store or roster")
                try:
                    cutoff, marks = json.loads(row["state"])
                    valid = (type(marks) is list and len(marks) == len(self._names)
                             and all(type(mark) is list and len(mark) == 3
                                     and type(mark[0]) is type(mark[1]) is int
                                     and 0 <= mark[1] <= min(mark[0], _LIMIT) and mark[0] <= _STOPPED
                                     and type(mark[2]) is str and len(mark[2]) == 64 for mark in marks))
                    _require(valid and _state(self._identity, _timestamp(cutoff), marks) == row[2:],
                             "invalid feedback progress")
                except (ValueError, TypeError, RecursionError) as exc:
                    raise ContractError("invalid feedback progress") from exc
                yield db, cutoff, marks
        except RecoveryError as exc:
            raise ContractError("feedback progress unavailable") from exc

    def project(self, records, *, through, audience, now_utc):
        """Durably observe even partial batches, then replay a complete cut."""
        _require(_text(audience) in self._names, "unknown feedback reader")
        _timestamp(now_utc)
        rows, watermarks, present = _snapshot(self._names, records, through)
        with self._transaction() as (db, cutoff, previous):
            marks, complete = _advance(self._names, previous, rows, watermarks)
            when = max(cutoff, now_utc)
            if marks != previous or when != cutoff:
                db.execute("UPDATE progress SET state=?, checksum=?",
                           _state(self._identity, when, marks))
        # The commit is before replay so rejection or process loss after it
        # cannot make a shorter history or a lower clock acceptable again.
        _require(present and complete and when == now_utc, "incomplete or stale feedback")
        view = FeedbackGroup(**self._binding).project(
            rows, through=watermarks, audience=audience, now_utc=now_utc)
        with self._transaction() as (_, current, latest):
            _require((current, latest) == (when, marks), "superseded feedback read")
        return view
