"""Opt-in policy and reservation book for mock runtimes on one trusted host.

The host keeps the provisioned generation and the actual policies separately.
Every joining runtime must supply a matching release and issue fresh grants.
With progress enabled the host must keep that file outside book restores.
Restoring both together is outside this store's recovery contract.
"""
from contextlib import closing, contextmanager
from dataclasses import astuple, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sqlite3
from struct import Struct
from uuid import uuid4

from .api import _serialized
from .governance import GovernedRuntime, _slot
from .quarantine import RecoveryError
from .runtime import ToolRuntime


# One bounded snapshot. Losing even a single slot must not silently refill it.
_ROW = Struct(">32s32sQQ")  # slot, full release binding, revision, reservations
_MAX_SLOTS = 1024
_MAX_INT = (1 << 63) - 1
_SCHEMA = ("CREATE TABLE policies(id INTEGER PRIMARY KEY CHECK(id=1), "
           "generation TEXT NOT NULL, data BLOB NOT NULL, checksum BLOB NOT NULL)")
_LATEST = ("CREATE TABLE latest(id INTEGER PRIMARY KEY CHECK(id=1), "
           "stamp BLOB NOT NULL CHECK(length(stamp)=32))")


# SQLite owns these names next to each database, even when the application
# did not explicitly open them. See https://sqlite.org/tempfiles.html
_AUXILIARY = ("-journal", "-wal", "-shm")


def _companions(path):
    return {path.with_name(path.name + suffix) for suffix in _AUXILIARY}


def _check_new_path(path):
    # Do this only at creation. Recovery may legitimately need a hot journal.
    neighbours = _companions(path)
    for suffix in _AUXILIARY:
        if path.name.endswith(suffix) and path.name != suffix:
            neighbours.add(path.with_name(path.name.removesuffix(suffix)))
    for other in neighbours:
        try:
            other.lstat()
        except FileNotFoundError:
            continue
        raise FileExistsError("policy path conflicts with existing SQLite files")


def _digest(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).digest()


def _checksum(generation, data, *, tracked=False):
    # Distinct formats keep older single-file readers from using a tracked
    # book without its witness. Neither format authenticates untrusted files.
    tag = b"mock-policy-progress-v1" if tracked else b"mock-policy-v1"
    return sha256(tag + generation.encode("ascii") + data).digest()


def _verify_progress(db, stamp):
    schema = db.execute("SELECT type, name, sql FROM progress.sqlite_master").fetchmany(2)
    if schema != [("table", "latest", _LATEST)]:
        raise RecoveryError("unexpected progress schema")
    rows = db.execute("SELECT id, stamp FROM progress.latest").fetchmany(2)
    if rows != [(1, stamp)]:
        raise RecoveryError("policy progress mismatch")


@dataclass(frozen=True, slots=True)
class PolicyStore:
    path: Path
    generation: str
    progress: Path | None = None

    def __post_init__(self):
        if type(self.generation) is not str or not re.fullmatch("[0-9a-f]{32}", self.generation):
            raise ValueError("invalid policy generation")
        object.__setattr__(self, "path", Path(self.path).absolute())
        if self.progress is not None:
            object.__setattr__(self, "progress", Path(self.progress).absolute())
            book = self.path.parent.resolve() / self.path.name
            record = self.progress.parent.resolve() / self.progress.name
            if record in _companions(book) or book in _companions(record):
                raise ValueError("overlapping policy and progress paths")
            if record == book:
                raise ValueError("separate progress file required")

    @classmethod
    def provision(cls, path, *, progress=None):
        """Create new files only. Never bootstrap progress from an existing book."""
        store = cls(path, uuid4().hex, progress)
        _check_new_path(store.path)
        if store.progress is not None:
            _check_new_path(store.progress)
        create = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        with os.fdopen(os.open(store.path, create, 0o600), "wb") as primary:
            if store.progress is not None:
                try:
                    fd = os.open(store.progress, create, 0o600)
                except OSError:
                    # Only undo this call's empty placeholder, before any SQL.
                    if os.path.samestat(store.path.lstat(), os.fstat(primary.fileno())):
                        store.path.unlink()
                    raise
                os.close(fd)
        with store._connection() as db:
            stamp = _checksum(store.generation, b"", tracked=store.progress is not None)
            db.execute(_SCHEMA)
            db.execute("INSERT INTO policies VALUES (1, ?, ?, ?)",
                       (store.generation, b"", stamp))
            if store.progress is not None:
                db.execute(_LATEST.replace("TABLE latest", "TABLE progress.latest"))
                db.execute("INSERT INTO progress.latest VALUES (1, ?)", (stamp,))
            db.commit()
        return store

    @contextmanager
    def _connection(self):
        if self.path.is_symlink() or not self.path.is_file():
            raise RecoveryError("policy file unavailable")
        try:
            if self.progress is not None and (
                    self.progress.is_symlink() or not self.progress.is_file()
                    or self.progress.samefile(self.path)):
                raise RecoveryError("policy progress unavailable")
        except OSError as exc:
            raise RecoveryError("policy progress unavailable") from exc
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True,
                                         timeout=2, isolation_level=None)) as db:
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_SLOTS * _ROW.size + 1024)
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA synchronous=EXTRA")
                if self.progress is not None:
                    uri = self.progress.as_uri() + "?mode=rw"
                    db.execute("ATTACH DATABASE ? AS progress", (uri,))
                    db.execute("PRAGMA progress.synchronous=EXTRA")
                # Acquire first, then retain exclusivity across reservation and
                # the mock batch. Even a peer updating a release must wait.
                db.execute("BEGIN EXCLUSIVE")
                if (db.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone() != ("exclusive",)
                        or db.execute("PRAGMA journal_mode").fetchone() != ("delete",)
                        or db.execute("PRAGMA synchronous").fetchone() != (3,)):
                    raise RecoveryError("unsupported policy journal")
                if self.progress is not None and (
                        db.execute("PRAGMA progress.locking_mode").fetchone() != ("exclusive",)
                        or db.execute("PRAGMA progress.journal_mode").fetchone() != ("delete",)
                        or db.execute("PRAGMA progress.synchronous").fetchone() != (3,)):
                    raise RecoveryError("unsupported progress journal")
                yield db
        except sqlite3.Error as exc:
            raise RecoveryError("policy storage unavailable") from exc

    @contextmanager
    def _open(self):
        with self._connection() as db:
            schema = db.execute("SELECT type, name, sql FROM sqlite_master").fetchmany(2)
            if schema != [("table", "policies", _SCHEMA)]:
                raise RecoveryError("unexpected policy schema")
            records = db.execute("SELECT id, generation, data, checksum FROM policies").fetchmany(2)
            if len(records) != 1 or records[0][:2] != (1, self.generation):
                raise RecoveryError("missing or wrong policy generation")
            data, check = records[0][2:]
            tracked = self.progress is not None
            if (type(data) is not bytes or len(data) % _ROW.size
                    or len(data) > _MAX_SLOTS * _ROW.size
                    or check != _checksum(self.generation, data, tracked=tracked)):
                raise RecoveryError("damaged policy snapshot")
            if tracked:
                _verify_progress(db, check)
            rows = {}
            for key, binding, revision, spent in _ROW.iter_unpack(data):
                if key in rows or not 1 <= revision <= _MAX_INT or spent > _MAX_INT:
                    raise RecoveryError("invalid policy record")
                rows[key] = binding, revision, spent
            yield _Snapshot(db, self.generation, rows, tracked)


@dataclass(slots=True)
class _Snapshot:
    db: sqlite3.Connection
    generation: str
    rows: dict
    tracked: bool

    def save(self):
        data = b"".join(_ROW.pack(k, *v) for k, v in self.rows.items())
        if not self.db.in_transaction:
            self.db.execute("BEGIN EXCLUSIVE")
        stamp = _checksum(self.generation, data, tracked=self.tracked)
        result = self.db.execute("UPDATE policies SET data=?, checksum=? WHERE id=1", (data, stamp))
        if result.rowcount != 1:
            raise RecoveryError("policy snapshot missing")
        if self.tracked:
            updated = self.db.execute("UPDATE progress.latest SET stamp=? WHERE id=1", (stamp,))
            if updated.rowcount != 1:
                raise RecoveryError("policy progress missing")
        self.db.commit()


class SharedRuntime(GovernedRuntime):
    """Per-session permissions with a host-shared cumulative allowance."""

    def __init__(self, manager, *, store, capacity=1024, quarantine=None):
        super().__init__(manager, capacity=capacity, quarantine=quarantine)
        if type(store) is not PolicyStore:
            raise ValueError("policy store required")
        self._store = store
        self._bindings = {}

    @_serialized
    def configure(self, handle, *, revision, audience, limit):
        """Publish a strictly newer release across all participating sessions."""
        return self._register(handle, revision, audience, limit, publish=True)

    @_serialized
    def attach(self, handle, *, revision, audience, limit):
        """Join an existing release without changing it or importing permission."""
        return self._register(handle, revision, audience, limit, publish=False)

    def _register(self, handle, revision, audience, limit, *, publish):
        self._manager._require_live(handle)
        slot = _slot(handle)
        prior = self._releases.get(slot)
        # Validate using the same local rules. Keep the manager lock until the
        # shared state has also accepted the candidate, restoring on failure.
        stamp = super().configure(handle, revision=revision, audience=audience, limit=limit)
        try:
            if max(revision, limit, stamp.version) > _MAX_INT:
                raise ValueError("unsupported policy range")
            key = _digest(slot)
            binding = _digest([astuple(stamp), astuple(handle.capability),
                               sorted((p.actor, p.space) for p in audience)])
            with self._store._open() as snapshot:
                row = snapshot.rows.get(key)
                if publish:
                    if row and revision <= row[1]:
                        raise ValueError("stale shared revision")
                    if not row and len(snapshot.rows) >= _MAX_SLOTS:
                        raise RecoveryError("policy store full")
                    snapshot.rows[key] = binding, revision, row[2] if row else 0
                    snapshot.save()
                elif not row or row[:2] != (binding, revision):
                    raise ValueError("mismatched shared policy")
            self._bindings[slot] = key, binding
        except BaseException:
            if prior is None:
                self._releases.pop(slot)
            else:
                self._releases[slot] = prior
            raise
        return stamp

    def _check(self, snapshot, handles):
        for handle in handles:
            key, binding = self._bindings[_slot(handle)]
            row = snapshot.rows.get(key)
            if row is None or row[0] != binding:
                raise ValueError("superseded shared policy")

    def _policies(self, principal, handles):
        stamps = super()._policies(principal, handles)
        with self._store._open() as snapshot:
            self._check(snapshot, handles)
        return stamps

    @_serialized
    def status(self, handle):
        local = super().status(handle)
        key, binding = self._bindings[_slot(handle)]
        with self._store._open() as snapshot:
            row = snapshot.rows.get(key)
            if row is None:
                raise RecoveryError("missing policy slot")
            return replace(local, current=local.current and binding == row[0], reserved=row[2])

    def _dispatch(self, entry, fields, intents, batch):
        ticket = entry.ticket
        with self._store._open() as snapshot:
            # Recheck the entire grant under the writer lock, including unused
            # alternatives. Charge only the selected, distinct steps.
            self._check(snapshot, ticket.grant.handles)
            prior = {}
            for handle in ticket.plan.steps:
                slot = _slot(handle)
                key, _ = self._bindings[slot]
                binding, revision, spent = snapshot.rows[key]
                if spent >= self._releases[slot].policy.limit:
                    raise ValueError("plan exceeds shared budget")
                prior[key] = snapshot.rows[key]
                snapshot.rows[key] = binding, revision, spent + 1
            snapshot.save()
            try:
                # Replace the parent's memory-only reservation, retaining the
                # base runtime's quarantine, ordering and receipt semantics.
                return ToolRuntime._dispatch(self, entry, fields, intents, batch)
            finally:
                if entry.receipt.attempted == 0:
                    snapshot.rows.update(prior)
                    snapshot.save()
