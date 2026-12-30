"""Explicit local reminders with a separately retained private inbox.

Only the pending file can be restored, with all connections closed. Keep
settled.db authoritative and private, including the original approved bodies.
Both files require a local filesystem with SQLite rollback journals.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from s90_lanes.deadline_agenda import DeadlineAgenda
from s90_lanes.proactive import Principal, _identifier, _require, _store, _timestamp, _utc


_INTENT = """task TEXT PRIMARY KEY NOT NULL, body TEXT NOT NULL, condition_id TEXT,
             triggers TEXT NOT NULL, due INTEGER NOT NULL, expires INTEGER NOT NULL"""
_BOOK = (
    """CREATE TABLE binding(singleton INTEGER PRIMARY KEY CHECK(singleton=1), generation TEXT NOT NULL,
       actor TEXT NOT NULL, space TEXT NOT NULL, location BLOB NOT NULL,
       watermark INTEGER NOT NULL, digest TEXT NOT NULL)""",
    f"""CREATE TABLE archive({_INTENT}, state TEXT NOT NULL
        CHECK(state IN ('delivered_local','completed','revoked','expired')), settled INTEGER NOT NULL)""",
    """CREATE TABLE stopped(task TEXT PRIMARY KEY NOT NULL, reason TEXT NOT NULL, settled INTEGER NOT NULL)""",
    """CREATE TABLE inbox(task TEXT PRIMARY KEY NOT NULL REFERENCES archive(task) DEFERRABLE INITIALLY DEFERRED,
       body TEXT NOT NULL, delivered INTEGER NOT NULL, coalesced INTEGER NOT NULL)""",
)
_QUEUE = (
    "CREATE TABLE identity(singleton INTEGER PRIMARY KEY CHECK(singleton=1), generation TEXT NOT NULL)",
    f"CREATE TABLE pending({_INTENT})",
)
# The scheduling and receipt code works against this connection-local relation.
# An inbox insert precedes the state transition in _deliver, hence the deferred FK.
_VIEW = (
    """CREATE TEMP VIEW jobs AS
       SELECT *, 'pending' AS state, NULL AS settled FROM queue.pending
       UNION ALL SELECT * FROM main.archive""",
    """CREATE TEMP TRIGGER register_job INSTEAD OF INSERT ON jobs BEGIN
       INSERT INTO pending VALUES(NEW.task,NEW.body,NEW.condition_id,NEW.triggers,NEW.due,NEW.expires);
       END""",
    """CREATE TEMP TRIGGER close_job INSTEAD OF UPDATE OF state,settled ON jobs BEGIN
       INSERT INTO archive VALUES(OLD.task,OLD.body,OLD.condition_id,OLD.triggers,
                                  OLD.due,OLD.expires,NEW.state,NEW.settled);
       DELETE FROM pending WHERE task=OLD.task;
       END""",
)


def _paths(data, host):
    data, host = Path(data).resolve(), Path(host).resolve()
    _require(host.is_dir() and not host.is_relative_to(data)
             and not data.is_relative_to(host), "separate private directories required")
    return data / "pending.db", host / "settled.db"


def _location(pending, book):
    # Bind both configured destinations without storing directory names.
    return sha256(os.fsencode(pending) + b"\0" + os.fsencode(book)).digest()


def _schema(db, alias, definitions, create):
    if create:
        for sql in definitions:
            db.execute(sql.replace("CREATE TABLE ", f"CREATE TABLE {alias}.", 1))
    schema = [row[0] for row in db.execute(
        f"SELECT sql FROM {alias}.sqlite_master WHERE sql IS NOT NULL ORDER BY rowid")]
    _require(schema == list(definitions), "unexpected settlement schema")


def _attach(db, path, *, create=False):
    _require(path.is_file() and not path.is_symlink(), "missing pending store")
    db.execute("ATTACH DATABASE ? AS queue", (path.as_uri() + "?mode=rw",))
    _require(db.execute("PRAGMA queue.journal_mode").fetchone()[0] == "delete"
             and db.execute("PRAGMA queue.synchronous").fetchone()[0] >= 2, "pending durability")
    _schema(db, "queue", _QUEUE, create)


def _pending_digest(db):
    digest = sha256(b"agenda.pending.v1")
    for i, row in enumerate(db.execute("SELECT * FROM queue.pending ORDER BY task")):
        _require(i < 256 and all(type(v) in (str, int, type(None)) for v in row), "invalid pending row")
        digest.update(json.dumps(tuple(row), separators=(",", ":")).encode())
    return digest.hexdigest()


def provision_settled(data, host, owner):
    """Start a new pair. Never infer consent or settlement from an old file."""
    _require(type(owner) is Principal, "expected verified principal")
    pending, book = _paths(data, host)
    _require(pending.parent.is_dir(), "missing pending directory")
    if any(os.path.lexists(p) for p in (pending, book)):
        raise FileExistsError("new stores required")
    generation = uuid4().hex
    for path in (book, pending):
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _store(book) as db:
        _schema(db, "main", _BOOK, True)
        _attach(db, pending, create=True)
        db.execute("INSERT INTO queue.identity VALUES(1,?)", (generation,))
        db.execute("INSERT INTO binding VALUES(1,?,?,?,?,0,?)",
                   (generation, owner.actor, owner.space, _location(pending, book), _pending_digest(db)))
    return generation


def _recover(db, digest):
    # Never replace a specific approval with a different version of the same ID.
    db.execute("""DELETE FROM queue.pending AS p WHERE EXISTS (
                  SELECT 1 FROM main.archive AS a WHERE a.task=p.task AND a.body=p.body
                  AND a.condition_id IS p.condition_id AND a.triggers=p.triggers
                  AND a.due=p.due AND a.expires=p.expires)""")
    _require(_pending_digest(db) == digest, "pending mismatch")


class SettledAgenda(DeadlineAgenda):
    """The host serializes settlements. All inherited entry points use this gate."""

    def __init__(self, data, host, generation, *, clock=_utc):
        self._pending, book = _paths(data, host)
        super().__init__(book, generation, clock=clock)

    def _head(self, db, owner):
        _schema(db, "main", _BOOK, False)
        row = db.execute("SELECT * FROM binding WHERE singleton=1").fetchone()
        _require(type(owner) is Principal and row
                 and row["location"] == _location(self._pending, self._path)
                 and tuple(row[1:4]) == (self._generation, owner.actor, owner.space), "wrong owner or store")
        now = _timestamp(self._clock())
        _require(now >= row["watermark"], "reminder clock regression")
        return row, now

    def stop(self, owner, task, *, reason):
        """Record a verified stop before relying on any recoverable queue.

        An unavailable queue can prevent returning a receipt. Reconcile by
        inspecting the original task, never by issuing a replacement approval.
        """
        _identifier(task)
        _require(type(reason) is str and reason in ("completed", "revoked"), "invalid stop reason")
        with _store(self._path) as db:
            _, now = self._head(db, owner)
            db.execute("""INSERT OR IGNORE INTO stopped SELECT ?,?,?
                          WHERE NOT EXISTS (SELECT 1 FROM archive WHERE task=?)""",
                       (task, reason, now, task))
            db.execute("UPDATE binding SET watermark=?", (now,))
        return self.inspect(owner, task)

    @contextmanager
    def _transaction(self, owner):
        rejection = None
        with _store(self._path) as db:
            row, now = self._head(db, owner)
            db.execute("SAVEPOINT load_queue")
            try:
                _attach(db, self._pending)
                identity = db.execute("SELECT generation FROM queue.identity WHERE singleton=1").fetchone()
                _require(identity and identity[0] == self._generation, "wrong owner or store")
                _recover(db, row["digest"])
            except (ValueError, sqlite3.DatabaseError):
                # Do not commit a partial cleanup, or forget the trusted time
                # of a request merely because its replica could not be read.
                if db.in_transaction:
                    db.execute("ROLLBACK TO load_queue")
                    db.execute("UPDATE binding SET watermark=?", (now,))
                    db.commit()
                raise
            db.execute("RELEASE load_queue")
            for sql in _VIEW:
                db.execute(sql)
            before = db.total_changes
            # Use the first observed stop, even if recovery is after expiry.
            stops = db.execute("""SELECT p.task,s.settled,
                                  CASE WHEN p.expires<=s.settled THEN 'expired' ELSE s.reason END
                                  FROM queue.pending p JOIN main.stopped s USING(task)""").fetchall()
            for task, stamp, reason in stops:
                db.execute("UPDATE jobs SET state=?,settled=? WHERE task=?", (reason, stamp, task))
                db.execute("DELETE FROM stopped WHERE task=?", (task,))
            db.execute("UPDATE jobs SET state='expired',settled=? WHERE state='pending' AND expires<=?", (now, now))
            db.execute("SAVEPOINT operation")
            try:
                yield db, now
            except ValueError as exc:
                # A rejected request cannot undo expiry or move the clock back.
                db.execute("ROLLBACK TO operation")
                rejection = exc
            if before != db.total_changes or now != row["watermark"]:
                db.execute("UPDATE binding SET watermark=?,digest=?", (now, _pending_digest(db)))
        if rejection is not None:
            raise rejection
