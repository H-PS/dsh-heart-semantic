"""Host-approved one-shot reminders. The only effect is a row in a private local inbox."""
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from threading import Event, TIMEOUT_MAX
import time
from uuid import uuid4

from s90_lanes.affect.api import _timestamp
from s90_lanes.capability.api import _identifier
from s90_lanes.capability.runtime import Principal


_SCHEMA = (
    """CREATE TABLE binding(singleton INTEGER PRIMARY KEY CHECK(singleton=1),
       generation TEXT NOT NULL, actor TEXT NOT NULL, space TEXT NOT NULL, watermark INTEGER NOT NULL)""",
    """CREATE TABLE jobs(task TEXT PRIMARY KEY, body TEXT NOT NULL, condition_id TEXT,
       triggers TEXT NOT NULL, due INTEGER NOT NULL, expires INTEGER NOT NULL,
       state TEXT NOT NULL, settled INTEGER)""",
    "CREATE INDEX active_due ON jobs(due,task) WHERE state='pending'",
    "CREATE TABLE stopped(task TEXT PRIMARY KEY, reason TEXT NOT NULL, settled INTEGER NOT NULL)",
    """CREATE TABLE inbox(task TEXT PRIMARY KEY REFERENCES jobs(task), body TEXT NOT NULL,
       delivered INTEGER NOT NULL, coalesced INTEGER NOT NULL)""",
)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _utc():
    return int(time.time())


@contextmanager
def _store(path):
    _require(not path.is_symlink() and path.is_file(), "missing reminder store")
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, isolation_level=None, timeout=3)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA synchronous=EXTRA")
        db.execute("BEGIN IMMEDIATE")
        _require(db.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
                 and db.execute("PRAGMA synchronous").fetchone()[0] == 3, "unexpected reminder durability")
        yield db
        db.commit()


def provision(path, owner):
    _require(type(owner) is Principal, "expected verified principal")
    path = Path(path).absolute()
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    generation = uuid4().hex
    with _store(path) as db:
        for definition in _SCHEMA:
            db.execute(definition)
        db.execute("INSERT INTO binding VALUES(1,?,?,?,0)", (generation, owner.actor, owner.space))
    return generation


@dataclass(frozen=True, slots=True)
class Receipt:
    generation: str
    task: str
    state: str
    settled_utc: int | None
    body_digest: str | None
    coalesced: int


@dataclass(frozen=True, slots=True)
class Notice:
    receipt: Receipt
    body: str = field(repr=False)


@dataclass(frozen=True, slots=True, eq=False)
class ConditionBatch:
    """One observation request, with only due task IDs and their condition IDs."""
    owner: Principal
    generation: str
    observed_utc: int
    tasks: tuple[tuple[str, str], ...]

    def result(self, satisfied_tasks, *, expires_utc):
        return ConditionResult(self, satisfied_tasks, expires_utc)


@dataclass(frozen=True, slots=True)
class ConditionResult:
    batch: ConditionBatch
    satisfied_tasks: tuple[str, ...]
    expires_utc: int

    def eligible(self, batch, now):
        _require(self.batch is batch and _timestamp(self.expires_utc) > batch.observed_utc,
                 "wrong condition request or lifetime")
        tasks = self.satisfied_tasks
        _require(type(tasks) is tuple and len(tasks) <= len(batch.tasks), "invalid condition response")
        for name in tasks:
            _identifier(name)
        allowed = dict(batch.tasks)
        _require(len(set(tasks)) == len(tasks) and all(name in allowed for name in tasks),
                 "unexpected condition task")
        if now >= self.expires_utc:
            return set()
        return {(name, allowed[name]) for name in tasks}


class LocalAgenda:
    """The trusted host supplies identity, consent, current conditions and UTC, never a sender."""

    def __init__(self, path, generation, *, clock=_utc):
        _require(type(generation) is str and len(generation) == 32 and callable(clock), "invalid host binding")
        self._path = Path(path).absolute()
        self._generation = generation
        self._clock = clock

    @contextmanager
    def _transaction(self, owner):
        _require(type(owner) is Principal, "expected verified principal")
        with _store(self._path) as db:
            schema = {row[0] for row in db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")}
            _require(schema == set(_SCHEMA), "unexpected reminder schema")
            binding = db.execute("SELECT generation,actor,space,watermark FROM binding WHERE singleton=1").fetchone()
            _require(binding and tuple(binding[:3]) == (self._generation, owner.actor, owner.space), "wrong owner or store")
            now = _timestamp(self._clock())
            _require(now >= binding["watermark"], "reminder clock regression")
            db.execute("UPDATE binding SET watermark=?", (now,))
            db.execute("UPDATE jobs SET state='expired',settled=? WHERE state='pending' AND expires<=?", (now, now))
            db.execute("SAVEPOINT operation")
            try:
                yield db, now
            except ValueError:
                db.execute("ROLLBACK TO operation")
                db.commit()
                raise

    def _receipt(self, db, task):
        row = db.execute("""SELECT jobs.*, inbox.task AS received, inbox.body AS copy,
                            inbox.delivered, inbox.coalesced FROM jobs LEFT JOIN inbox USING(task)
                            WHERE jobs.task=?""", (task,)).fetchone()
        if row is None:
            stopped = db.execute("SELECT reason,settled FROM stopped WHERE task=?", (task,)).fetchone()
            _require(stopped is not None, "unknown task")
            return Receipt(self._generation, task, stopped[0], stopped[1], None, 0)
        if row["state"] == "delivered_local":
            triggers = json.loads(row["triggers"])
            _require(row["received"] == task and row["body"] == row["copy"]
                     and row["settled"] == row["delivered"] and row["due"] <= row["delivered"] < row["expires"]
                     and row["coalesced"] == sum(stamp <= row["delivered"] for stamp in triggers),
                     "unverified local receipt")
        else:
            _require(row["received"] is None and row["state"] in {"pending", "expired", "completed", "revoked"},
                     "inconsistent reminder store")
        return Receipt(self._generation, task, row["state"], row["settled"],
                       sha256(row["body"].encode()).hexdigest(), row["coalesced"] or 0)

    def approve(self, owner, task, *, body, triggers, expires_utc, condition_id=None):
        """Register exactly the host-confirmed intent. Redelivery never renews a terminal task."""
        _identifier(task)
        if condition_id is not None:
            _identifier(condition_id)
        _require(type(body) is str and body.strip() and len(body) <= 2048 and "\x00" not in body, "invalid reminder")
        body.encode("utf8")
        _require(type(triggers) is tuple and 1 <= len(triggers) <= 32, "invalid triggers")
        stamps = sorted({_timestamp(stamp) for stamp in triggers})
        _require(stamps[-1] < _timestamp(expires_utc), "invalid reminder window")
        intent = body, condition_id, json.dumps(stamps), stamps[0], expires_utc
        with self._transaction(owner) as (db, now):
            old = db.execute("SELECT body,condition_id,triggers,due,expires FROM jobs WHERE task=?", (task,)).fetchone()
            if old is not None:
                _require(tuple(old) == intent, "conflicting reminder identity")
            else:
                _require(not db.execute("SELECT 1 FROM stopped WHERE task=?", (task,)).fetchone(), "task stopped")
                _require(now <= stamps[0], "past first trigger")
                _require(db.execute("SELECT count(*) FROM jobs WHERE state='pending'").fetchone()[0] < 256,
                         "reminder budget exhausted")
                db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,'pending',NULL)", (task, *intent))
            return self._receipt(db, task)

    def stop(self, owner, task, *, reason):
        _identifier(task)
        _require(type(reason) is str and reason in ("completed", "revoked"), "invalid stop reason")
        with self._transaction(owner) as (db, now):
            db.execute("""INSERT OR IGNORE INTO stopped SELECT ?,?,?
                          WHERE NOT EXISTS(SELECT 1 FROM jobs WHERE task=?)""", (task, reason, now, task))
            db.execute("UPDATE jobs SET state=?,settled=? WHERE task=? AND state='pending'", (reason, now, task))
            return self._receipt(db, task)

    def tick(self, owner, *, satisfied=(), limit=8):
        _require(type(satisfied) is tuple and len(satisfied) <= 256, "invalid condition evidence")
        for condition in satisfied:
            _identifier(condition)
        _require(type(limit) is int and 1 <= limit <= 32, "invalid delivery budget")
        ready = set(satisfied)
        with self._transaction(owner) as (db, now):
            return self._deliver(db, now, limit, lambda task, condition: condition in ready)

    def _deliver(self, db, now, limit, eligible):
        due = db.execute("SELECT * FROM jobs WHERE state='pending' AND due<=? ORDER BY due,task", (now,)).fetchall()
        delivered = []
        for job in due:
            task, condition = job["task"], job["condition_id"]
            if condition is not None and not eligible(task, condition):
                continue
            count = sum(stamp <= now for stamp in json.loads(job["triggers"]))
            db.execute("INSERT INTO inbox VALUES(?,?,?,?)", (task, job["body"], now, count))
            db.execute("UPDATE jobs SET state='delivered_local',settled=? WHERE task=?", (now, task))
            delivered.append(self._receipt(db, task))
            if len(delivered) == limit:
                break
        return tuple(delivered)

    def run_pending(self, owner, *, stop, sample=None, limit=8, poll_seconds=1):
        """Run on the caller's thread until drained or stopped. No sender or hidden workers.

        A trusted sample(batch) returns batch.result(task_ids, expires_utc=...).
        No sample means only unconditional jobs are eligible. Each poll admits
        one bounded delivery transaction. A full batch with due work left
        shortens the idle wait to at most one second. Stop between batches.
        """
        _require(type(stop) is Event and (sample is None or callable(sample)), "invalid scheduler controls")
        _require(type(limit) is int and 1 <= limit <= 32, "invalid delivery budget")
        _require(type(poll_seconds) in (int, float) and 0 < poll_seconds <= TIMEOUT_MAX,
                 "invalid polling interval")
        count = 0
        while not stop.is_set():
            with self._transaction(owner) as (db, now):
                jobs = db.execute("""SELECT task,condition_id,due FROM jobs WHERE state='pending'
                                     ORDER BY due,task""").fetchall()
                if not jobs or stop.is_set():
                    break
                tasks = tuple((task, cond) for task, cond, due in jobs if due <= now and cond is not None)
                batch = ConditionBatch(owner, self._generation, now, tasks)

            # Call the host outside the transaction. Completion, revocation and
            # even other schedulers can win while we wait for the observation.
            sampling = bool(tasks) and sample is not None
            result = sample(batch) if sampling else None
            if stop.is_set():
                break
            with self._transaction(owner) as (db, now):
                if stop.is_set():
                    break
                if sampling:
                    _require(type(result) is ConditionResult, "expected condition result")
                ready = result.eligible(batch, now) if sampling else set()
                sent = self._deliver(db, now, limit, lambda task, cond: (task, cond) in ready)
                count += len(sent)
                next_time = db.execute("""SELECT min(CASE WHEN due>? THEN due
                                          WHEN ? THEN ? ELSE expires END)
                                          FROM jobs WHERE state='pending'""",
                                       (now, len(sent) == limit, now + 1)).fetchone()[0]
            if next_time is None or stop.wait(min(poll_seconds, next_time - now)):
                break
        return count

    def pending(self, owner):
        with self._transaction(owner) as (db, _):
            return tuple(row[0] for row in db.execute("SELECT task FROM jobs WHERE state='pending' ORDER BY due,task"))

    def inspect(self, owner, task):
        _identifier(task)
        with self._transaction(owner) as (db, _):
            return self._receipt(db, task)

    def read(self, owner, task):
        _identifier(task)
        with self._transaction(owner) as (db, _):
            receipt = self._receipt(db, task)
            _require(receipt.state == "delivered_local", "not in local inbox")
            return Notice(receipt, db.execute("SELECT body FROM inbox WHERE task=?", (task,)).fetchone()[0])
