"""Opt-in receipt history for trusted local simulations, never a source of grants.

The host retains the journal identity and supplies one stable operation number
per logical step, including on retry. Use a private directory on local storage.
An old copy of the same generation cannot be detected by this journal.
"""
from contextlib import closing, contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from .api import KINDS, Simulator, _check


def _number(value):
    _check(type(value) is int and 0 <= value < 2**63, "invalid journal identifier")
    return value


@dataclass(frozen=True, slots=True)
class Summary:
    """Historical outcome only. An interrupted attempt has no proven count."""
    status: str
    settled: bool
    proven_steps: int | None


@dataclass(frozen=True, slots=True)
class ReceiptJournal:
    path: Path
    device: int
    generation: str

    @classmethod
    def create(cls, path, *, device):
        """Start a new book in an exclusively managed SQLite filename family."""
        _number(device)
        path = Path(path).absolute()
        suffixes = ("-journal", "-wal", "-shm")
        _check(not path.name.casefold().endswith(suffixes), "reserved receipt journal name")
        for suffix in suffixes:
            sidecar = path.with_name(path.name + suffix)
            try:
                sidecar.lstat()
            except FileNotFoundError:
                continue
            raise FileExistsError(sidecar)
        book = cls(path, device, str(uuid4()))
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE identity(device INTEGER, generation TEXT) STRICT")
            db.execute("INSERT INTO identity VALUES (?, ?)", (device, book.generation))
            db.execute("""CREATE TABLE attempts(
                operation INTEGER PRIMARY KEY, owner INTEGER NOT NULL,
                status TEXT, proven INTEGER,
                CHECK ((status IS NULL AND proven IS NULL) OR
                       (status IS NOT NULL AND proven IS NOT NULL AND
                        status IN ('complete','progress','partial','unknown','failed')
                        AND proven BETWEEN 0 AND 3))
            ) STRICT""")
        return book

    @contextmanager
    def _connection(self, *, write=False):
        mode = "rw" if write else "ro"
        with closing(sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True)) as db, db:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            identity = db.execute("SELECT device, generation FROM identity").fetchall()
            _check(identity == [(_number(self.device), self.generation)], "wrong receipt journal")
            yield db

    @staticmethod
    def _row(db, owner, operation):
        return db.execute("SELECT status, proven FROM attempts WHERE owner=? AND operation=?",
                          (_number(owner), _number(operation))).fetchone()

    def read(self, owner, operation):
        """For the trusted host after checking the reader. No observations or tickets."""
        with self._connection() as db:
            row = self._row(db, owner, operation)
        if row is None:
            return None
        status, proven = row
        if status is None:
            _check(proven is None, "unsettled step count")
            return Summary("unknown", False, None)
        limit = len(KINDS)
        allowed = {"complete": range(1, limit + 1), "progress": range(1, limit),
                   "failed": range(1), "unknown": range(limit), "partial": range(limit)}
        _check(type(proven) is int and proven in allowed.get(status, ()), "invalid receipt")
        return Summary(status, True, proven)

    def _reserve(self, owner, operation):
        with self._connection(write=True) as db:
            inserted = db.execute(
                "INSERT INTO attempts(owner,operation) VALUES (?,?) ON CONFLICT(operation) DO NOTHING",
                (_number(owner), _number(operation)))
            _check(inserted.rowcount == 1, "operation already reserved")
            _check(self._row(db, owner, operation) == (None, None), "invalid reservation")

    def _finish(self, owner, operation, verdict):
        with self._connection(write=True) as db:
            updated = db.execute(
                "UPDATE attempts SET status=?, proven=? WHERE owner=? AND operation=? AND status IS NULL",
                (verdict.status, verdict.proven_steps, _number(owner), _number(operation)))
            _check(updated.rowcount == 1, "missing or settled operation")
            _check(self._row(db, owner, operation) == (verdict.status, verdict.proven_steps),
                   "settlement drift")


class RecordedSimulator(Simulator):
    def __init__(self, journal: ReceiptJournal, *, retention=3):
        super().__init__(journal.device, retention=retention)
        self._journal = journal

    def confirm(self, lease, plan, before, *, operation):
        _number(operation)
        approval = super().confirm(lease, plan, before)
        self._operation = operation
        return approval

    def simulate(self, lease, approval):
        self._active(lease)
        _check(self._phase == "confirmed" and approval is self._approval
               and self._anchor is self._snapshot, "invalid confirmation")
        try:
            self._journal._reserve(lease.owner, self._operation)
        except BaseException:
            self.emergency_stop()
            raise
        return super().simulate(lease, approval)

    def verify(self, lease, attempt, after):
        settling = attempt is self._pending
        verdict = super().verify(lease, attempt, after)
        if settling:
            try:
                self._journal._finish(lease.owner, self._operation, verdict)
            except BaseException:
                # Never expose in-memory progress when durable settlement is uncertain.
                self.emergency_stop()
                raise
        return verdict
