"""Optional local unknown-step storage for synthetic simulations.

The host retains the provisioned generation separately and supplies it when
reopening. Never create a replacement during recovery. No ticket, permission,
result, raw input or executable action is serialized.
"""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from .api import MAX_CANDIDATES


_LIMIT = 4096
_WIDTH = 32
_SCHEMA = ("CREATE TABLE unresolved(slot INTEGER PRIMARY KEY CHECK(slot=1), "
           "generation TEXT NOT NULL, data BLOB NOT NULL, checksum BLOB NOT NULL)")


class RecoveryError(RuntimeError):
    """Storage unavailable, unrecognized or inconsistent. Stop dispatch."""


def _checksum(generation, data):
    # Detect accidental damage to the snapshot. Not an authenticity proof.
    return sha256(b"mock-intents-v1" + generation.encode("ascii") + data).digest()


@dataclass(frozen=True, slots=True)
class Quarantine:
    path: Path
    generation: str

    def __post_init__(self):
        if type(self.generation) is not str or not re.fullmatch("[0-9a-f]{32}", self.generation):
            raise ValueError("invalid quarantine generation")
        object.__setattr__(self, "path", Path(self.path).absolute())

    @classmethod
    def provision(cls, path):
        """Explicit one-time setup in a local, host-controlled directory."""
        store = cls(path, uuid4().hex)
        os.close(os.open(store.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        with store._connection() as db:
            db.execute(_SCHEMA)
            db.execute("INSERT INTO unresolved VALUES (1, ?, ?, ?)",
                       (store.generation, b"", _checksum(store.generation, b"")))
            db.commit()
        return store

    @contextmanager
    def _connection(self):
        # Keep the file lock across individual step commits. Closing also
        # releases it on an ordinary exception. A process exit releases OS locks.
        if self.path.is_symlink() or not self.path.is_file():
            raise RecoveryError("quarantine file unavailable")
        try:
            with closing(sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True,
                                         isolation_level=None, timeout=2)) as db:
                # Bound row materialization even if the wrong file is mounted.
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _LIMIT * _WIDTH + 1024)
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA synchronous=EXTRA")
                # Acquire before asking SQLite to *retain* locks. Otherwise
                # concurrent openers can each retain a shared lock and block
                # the first writer's upgrade until the busy timeout.
                db.execute("BEGIN EXCLUSIVE")
                if db.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone() != ("exclusive",):
                    raise RecoveryError("exclusive quarantine lock unavailable")
                if (db.execute("PRAGMA journal_mode").fetchone() != ("delete",)
                        or db.execute("PRAGMA synchronous").fetchone() != (3,)):
                    raise RecoveryError("unsupported quarantine journal mode")
                yield db
        except sqlite3.Error as exc:
            raise RecoveryError("quarantine storage unavailable") from exc

    @contextmanager
    def batch(self, keys):
        """Preflight all keys and serialize mock plans across local sessions."""
        if (type(keys) is not tuple or not 1 <= len(keys) <= MAX_CANDIDATES
                or any(type(key) is not bytes or len(key) != _WIDTH for key in keys)
                or len(set(keys)) != len(keys)):
            raise ValueError("invalid intent keys")
        with self._connection() as db:
            # A second table or a trigger may invalidate the one-row update
            # contract even if the previous snapshot still passes its checksum.
            schema = db.execute("SELECT type, name, sql FROM sqlite_master").fetchmany(2)
            if schema != [("table", "unresolved", _SCHEMA)]:
                raise RecoveryError("unrecognized quarantine schema")
            rows = db.execute("SELECT slot, generation, data, checksum FROM unresolved").fetchmany(2)
            if len(rows) != 1 or rows[0][:2] != (1, self.generation):
                raise RecoveryError("wrong quarantine generation or snapshot")
            data, checksum = rows[0][2:]
            if (type(data) is not bytes or len(data) % _WIDTH or len(data) > _LIMIT * _WIDTH
                    or _checksum(self.generation, data) != checksum):
                raise RecoveryError("damaged quarantine snapshot")
            pending = {data[i:i+_WIDTH] for i in range(0, len(data), _WIDTH)}
            if len(pending) * _WIDTH != len(data):
                raise RecoveryError("duplicate quarantine markers")
            if not pending.isdisjoint(keys):
                raise ValueError("prior matching operation unresolved")
            if len(data) >= _LIMIT * _WIDTH:
                raise RecoveryError("quarantine full")
            yield _Batch(db, self.generation, data, keys)


@dataclass(slots=True)
class _Batch:
    db: sqlite3.Connection
    generation: str
    prior: bytes
    keys: tuple[bytes, ...]

    def mark(self, index):
        # Replacing a completed step and marking its successor is one commit.
        # An interrupted write therefore leaves the old marker or the new one.
        data = self.prior if index is None else self.prior + self.keys[index]
        if not self.db.in_transaction:
            self.db.execute("BEGIN EXCLUSIVE")
        result = self.db.execute("UPDATE unresolved SET data=?, checksum=? WHERE slot=1",
                                 (data, _checksum(self.generation, data)))
        if result.rowcount != 1:
            raise RecoveryError("quarantine snapshot missing")
        self.db.commit()
