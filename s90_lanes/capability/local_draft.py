"""Opt-in, reversible tool for one local draft per host-provisioned database.

The trusted host owns provisioning, verified principals, grants, clock and
explicit user confirmation. No simulator ticket, message or plugin can run a
draft edit. Only the local document and its own revisions contain draft text.
"""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from s90_lanes.affect.api import _timestamp
from .api import Capability, CapabilityManager, Handle, Manifest, _identifier
from .quarantine import RecoveryError
from .runtime import Principal, Target

DRAFT = Manifest("local_draft", 1, (
    Capability("replace_text", "draft", ("body",), ("revision",), input_types=("text",)),
))
_LIMIT = 4096
_SCHEMA = (
    """CREATE TABLE document(
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), generation TEXT, actor TEXT, space TEXT,
        name TEXT, version INTEGER, epoch INTEGER, expires INTEGER, watermark INTEGER)""",
    """CREATE TABLE revisions(
        version INTEGER PRIMARY KEY, operation TEXT UNIQUE, body TEXT NOT NULL, digest TEXT NOT NULL)""",
    """CREATE TABLE calls(
        operation TEXT PRIMARY KEY, version INTEGER, digest TEXT, undo_of TEXT, epoch INTEGER,
        expires INTEGER, deadline INTEGER, previewed INTEGER, confirmed INTEGER, claimed INTEGER,
        settled INTEGER, status TEXT NOT NULL)""",
    "CREATE UNIQUE INDEX pending ON calls(status) WHERE status='unknown'",
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(body):
    _require(type(body) is str and len(body) <= _LIMIT, "invalid draft body")
    try:
        return sha256(body.encode()).hexdigest()
    except UnicodeError:
        raise ValueError("invalid draft text") from None


def _utc():
    return int(time.time())


@dataclass(frozen=True, slots=True, eq=False)
class DraftGrant:
    handle: Handle
    target: Target
    epoch: int
    expires_utc: int


@dataclass(frozen=True, slots=True, eq=False)
class DraftPreview:
    grant: DraftGrant
    operation: str
    deadline_utc: int
    undo_of: str | None
    body: str = field(repr=False)


@dataclass(frozen=True, slots=True, eq=False)
class DraftConfirmation:
    preview: DraftPreview


@dataclass(frozen=True, slots=True)
class DraftReceipt:
    generation: str
    owner: Principal
    target: Target
    operation: str
    digest: str
    undo_of: str | None
    epoch: int
    expires_utc: int
    deadline_utc: int
    previewed_utc: int
    confirmed_utc: int | None
    claimed_utc: int | None
    settled_utc: int | None
    status: str
    provider: str = field(default=DRAFT.provider, init=False)
    provider_version: int = field(default=DRAFT.version, init=False)
    capability: str = field(default=DRAFT.capabilities[0].name, init=False)

    @property
    def verified_version(self):
        return self.target.version + 1 if self.status == "verified_local" else None


@contextmanager
def _database(path):
    if path.is_symlink() or not path.is_file():
        raise RecoveryError("draft store unavailable")
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=3,
                                     isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA synchronous=EXTRA")
            db.execute("BEGIN IMMEDIATE")
            if (db.execute("PRAGMA journal_mode").fetchone()[0] != "delete"
                    or db.execute("PRAGMA synchronous").fetchone()[0] != 3):
                raise RecoveryError("unexpected durability mode")
            yield db
            db.commit()
    except sqlite3.Error as error:
        raise RecoveryError("draft transaction unavailable") from error


def provision(path, owner: Principal, target: Target, body=""):
    """Create once, retaining the returned generation outside the disposable store."""
    _require(type(owner) is Principal and type(target) is Target and target.version == 1
             and owner.space == target.space, "invalid initial draft binding")
    digest = _digest(body)
    path = Path(path).absolute()
    generation = uuid4().hex
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _database(path) as db:
        for sql in _SCHEMA:
            db.execute(sql)
        db.execute("INSERT INTO document VALUES (1,?,?,?,?,1,0,0,0)",
                   (generation, owner.actor, owner.space, target.name))
        db.execute("INSERT INTO revisions VALUES (1,NULL,?,?)", (body, digest))
    return generation


def _call(db, operation):
    _identifier(operation)
    row = db.execute("SELECT * FROM calls WHERE operation=?", (operation,)).fetchone()
    _require(row is not None, "unknown draft operation")
    return row


def _verified_body(db, version):
    """Never seed an edit or undo with a missing or unverified revision."""
    row = db.execute("""SELECT r.body,r.digest,r.operation,c.version,c.digest,c.status
                        FROM revisions r LEFT JOIN calls c ON r.operation=c.operation
                        WHERE r.version=?""", (version,)).fetchone()
    if (not row or type(row[0]) is not str or _digest(row[0]) != row[1]
            or (version == 1 and row[2] is not None)
            or (version != 1 and tuple(row[3:]) != (version-1, row[1], "verified_local"))):
        raise RecoveryError("missing or unverified draft revision")
    return row[0]


class LocalDraftRuntime:
    """Only the built-in draft capability. Reopening never restores a grant."""

    def __init__(self, manager, path, generation, *, clock=_utc):
        _require(type(manager) is CapabilityManager and callable(clock), "invalid host binding")
        _require(type(generation) is str and len(generation) == 32, "invalid generation")
        self._manager, self._clock = manager, clock
        self._path, self._generation = Path(path).absolute(), generation
        self._grant = None
        self._previews = {}
        self._confirmations = {}
        self._write_guards = {}

    @contextmanager
    def _transaction(self, owner):
        _require(type(owner) is Principal, "expected verified principal")
        with self._manager._lock, _database(self._path) as db:
            schema = {r[0] for r in db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")}
            if schema != set(_SCHEMA):
                raise RecoveryError("unrecognized draft schema")
            doc = db.execute("SELECT * FROM document WHERE singleton=1").fetchone()
            if not doc or doc["generation"] != self._generation:
                raise RecoveryError("wrong draft generation")
            _require((doc["actor"], doc["space"]) == (owner.actor, owner.space), "wrong owner")
            now = _timestamp(self._clock())
            _require(now >= doc["watermark"], "draft clock regression")
            if now > doc["watermark"]:
                db.execute("UPDATE document SET watermark=?", (now,))
            db.execute("SAVEPOINT action")
            try:
                yield db, doc, now
            except ValueError:
                # An observed expiry must survive a rejected request and restart.
                db.execute("ROLLBACK TO action")
                db.commit()
                raise

    def discover(self):
        return tuple(h for h in self._manager.discover(provider=DRAFT.provider)
                     if h.version == DRAFT.version and h.capability == DRAFT.capabilities[0])

    def grant(self, owner, target, handle, *, expires_utc):
        """Host control plane. Supersedes any earlier grant for this object."""
        with self._transaction(owner) as (db, doc, now):
            _require(type(target) is Target and target == Target(owner.space, doc["name"], doc["version"])
                     and type(handle) is Handle and handle in self.discover()
                     and _timestamp(expires_utc) > now, "stale or invalid grant")
            db.execute("UPDATE document SET epoch=epoch+1, expires=?", (expires_utc,))
            self._grant = DraftGrant(handle, target, doc["epoch"] + 1, expires_utc)
            return self._grant

    def revoke(self, owner):
        with self._transaction(owner) as (db, _, _now):
            db.execute("UPDATE document SET epoch=epoch+1, expires=0")
            self._grant = None

    def _active(self, grant, doc, now):
        _require(type(grant) is DraftGrant and grant is self._grant
                 and grant.epoch == doc["epoch"] and now < doc["expires"] == grant.expires_utc
                 and grant.target.version == doc["version"] and grant.handle in self.discover(),
                 "stale or missing draft permission")

    def read(self, owner, grant):
        with self._transaction(owner) as (db, doc, now):
            self._active(grant, doc, now)
            return _verified_body(db, doc["version"])

    def preview(self, owner, grant, operation, *, deadline_utc, body=None, undo_of=None):
        """Undo is itself a new, previewed edit of the current verified revision."""
        _identifier(operation)
        with self._transaction(owner) as (db, doc, now):
            self._active(grant, doc, now)
            _require(now < _timestamp(deadline_utc) <= grant.expires_utc, "bad consent deadline")
            _require(not db.execute("SELECT 1 FROM calls WHERE status='unknown'").fetchone(),
                     "unresolved draft operation")
            _verified_body(db, doc["version"])
            if undo_of is not None:
                prior = _call(db, undo_of)
                _require(body is None and prior["status"] == "verified_local"
                         and prior["version"] + 1 == doc["version"]
                         and self._matches(db, doc, prior), "stale undo")
                body = _verified_body(db, prior["version"])
            binding = (doc["version"], _digest(body), undo_of, grant.epoch, doc["expires"], deadline_utc)
            old = db.execute("SELECT * FROM calls WHERE operation=?", (operation,)).fetchone()
            if old:
                _require(old[1:7] == binding and old["status"] in ("preview", "confirmed")
                         and operation in self._previews, "operation conflict or closed")
                return self._previews[operation]
            _require(db.execute("SELECT COUNT(*) FROM calls").fetchone()[0] < _LIMIT, "journal full")
            db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,NULL,NULL,NULL,'preview')",
                       (operation, *binding, now))
            preview = DraftPreview(grant, operation, deadline_utc, undo_of, body)
            self._previews[operation] = preview
            return preview

    def _check(self, db, doc, now, preview):
        _require(type(preview) is DraftPreview and self._previews.get(preview.operation) is preview,
                 "invalid draft preview")
        row = _call(db, preview.operation)
        self._active(preview.grant, doc, now)
        _require(row["version"] == doc["version"] and row["epoch"] == doc["epoch"]
                 and row["digest"] == _digest(preview.body) and row["undo_of"] == preview.undo_of
                 and now < row["deadline"] == preview.deadline_utc, "changed or expired preview")
        return row

    def confirm(self, owner, preview):
        with self._transaction(owner) as (db, doc, now):
            row = self._check(db, doc, now, preview)
            op = preview.operation
            if row["status"] == "preview":
                db.execute("UPDATE calls SET confirmed=?,status='confirmed' WHERE operation=?", (now, op))
                self._confirmations[op] = DraftConfirmation(preview)
            else:
                _require(row["status"] == "confirmed", "closed operation")
            return self._confirmations[op]

    @staticmethod
    def _matches(db, doc, row):
        # Read exact stored content and its operation, independently of the call result.
        revision = db.execute("SELECT operation,body,digest FROM revisions WHERE version=?",
                              (row["version"] + 1,)).fetchone()
        return (doc["version"] >= row["version"] + 1 and revision is not None
                and revision["operation"] == row["operation"]
                and _digest(revision["body"]) == revision["digest"] == row["digest"])

    def _receipt(self, db, owner, doc, op):
        row = _call(db, op)
        if row["status"] == "verified_local" and not self._matches(db, doc, row):
            raise RecoveryError("missing draft effect")
        target = Target(owner.space, doc["name"], row["version"])
        return DraftReceipt(self._generation, owner, target, op, row["digest"], row["undo_of"],
                            row["epoch"], row["expires"], row["deadline"], row["previewed"],
                            row["confirmed"], row["claimed"], row["settled"], row["status"])

    def inspect(self, owner, operation):
        with self._transaction(owner) as (db, doc, _now):
            return self._receipt(db, owner, doc, operation)

    def cancel(self, owner, operation):
        """Serialize cancellation with the write. Never mask a possible committed effect."""
        with self._transaction(owner) as (db, doc, now):
            row = _call(db, operation)
            if row["status"] in ("preview", "confirmed") or (
                    row["status"] == "unknown" and doc["version"] == row["version"]
                    and not db.execute("SELECT 1 FROM revisions WHERE operation=? OR version>?",
                                       (operation, row["version"])).fetchone()):
                db.execute("UPDATE calls SET status='cancelled',settled=? WHERE operation=?",
                           (now, operation))
            return self._receipt(db, owner, doc, operation)

    def execute(self, owner, confirmation):
        _require(type(confirmation) is DraftConfirmation
                 and type(confirmation.preview) is DraftPreview, "confirmation required")
        preview = confirmation.preview
        op = preview.operation
        with self._transaction(owner) as (db, doc, now):
            _identifier(op)
            _require(self._confirmations.get(op) is confirmation, "invalid confirmation")
            if _call(db, op)["status"] != "confirmed":
                return self._receipt(db, owner, doc, op)
            self._check(db, doc, now, preview)
            _require(not db.execute("SELECT 1 FROM calls WHERE status='unknown'").fetchone(),
                     "unresolved draft operation")
            db.execute("UPDATE calls SET status='unknown',claimed=? WHERE operation=?", (now, op))
        # The reservation survives process loss. No replay ever calls _apply again.
        self._apply(owner, preview)
        return self.reconcile(owner, op)

    def _guard_write(self, preview, guard):
        """Bind an additional veto before approval. Never replace a bound condition."""
        with self._manager._lock:
            _require(type(preview) is DraftPreview and self._previews.get(preview.operation) is preview
                     and preview.operation not in self._confirmations and preview not in self._write_guards
                     and callable(guard), "expected an unconfirmed draft preview")
            self._write_guards[preview] = guard

    def _apply(self, owner, preview):
        guard = self._write_guards.get(preview)
        if guard is None:
            return self._write_revision(owner, preview)
        # Lock order is delivery then draft, just as for preview and cancellation.
        # Only the reservation exists so far. Keep the veto until commit or rollback.
        with guard() as current:
            if current:
                self._write_revision(owner, preview)

    def _write_revision(self, owner, preview):
        with self._transaction(owner) as (db, doc, now):
            if _call(db, preview.operation)["status"] != "unknown":
                return
            row = self._check(db, doc, now, preview)
            _verified_body(db, row["version"])
            changed = db.execute("UPDATE document SET version=version+1 WHERE version=? AND epoch=?",
                                 (row["version"], row["epoch"]))
            _require(changed.rowcount == 1, "stale draft")
            db.execute("INSERT INTO revisions VALUES (?,?,?,?)",
                       (row["version"] + 1, preview.operation, preview.body, row["digest"]))

    def reconcile(self, owner, operation):
        """No dispatch or renewed consent. Only this local store can attest the revision."""
        with self._transaction(owner) as (db, doc, now):
            row = _call(db, operation)
            if row["status"] == "unknown" and self._matches(db, doc, row):
                db.execute("UPDATE calls SET status='verified_local',settled=? WHERE operation=?",
                           (now, operation))
            return self._receipt(db, owner, doc, operation)
