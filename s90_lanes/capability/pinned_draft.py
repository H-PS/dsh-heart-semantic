"""Opt-in draft store with a separate, host-retained same-generation watermark.

Use a trusted keeper path per draft, on a local filesystem. Only the ordinary
draft database is replaceable. Rolling both files back is outside this contract.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path

from .local_draft import LocalDraftRuntime, _database, _require, _utc, provision
from .quarantine import RecoveryError

_PREFIX = "pinned-v1-"
_SCHEMA = "CREATE TABLE latest(singleton INTEGER PRIMARY KEY CHECK(singleton=1), digest TEXT NOT NULL)"


def _attach(db, keeper, *, create=False):
    if keeper.is_symlink() or not keeper.is_file():
        raise RecoveryError("draft watermark unavailable")
    db.execute("ATTACH DATABASE ? AS keeper", (keeper.as_uri() + "?mode=rw",))
    if (db.execute("PRAGMA keeper.journal_mode").fetchone()[0] != "delete"
            or db.execute("PRAGMA keeper.synchronous").fetchone()[0] < 2):
        raise RecoveryError("unexpected watermark durability")
    if create:
        db.execute(_SCHEMA.replace("TABLE latest", "TABLE keeper.latest"))
    schema = [r[0] for r in db.execute("SELECT sql FROM keeper.sqlite_master WHERE sql IS NOT NULL")]
    if schema != [_SCHEMA]:
        raise RecoveryError("draft watermark schema mismatch")


def _state(db, doc):
    digest = sha256()
    # The document supplied by the base transaction is sampled BEFORE its
    # tentative clock advance. All other rows are still unchanged on entry.
    for table, rows in (("document", (doc,)),
                        ("revisions", db.execute("SELECT * FROM main.revisions ORDER BY version")),
                        ("calls", db.execute("SELECT * FROM main.calls ORDER BY operation"))):
        digest.update(table.encode())
        for row in rows:
            digest.update(json.dumps(tuple(row), separators=(",", ":")).encode())
            digest.update(b"\n")
    return digest.hexdigest()


def provision_pinned(path, keeper, owner, target, body=""):
    """New pairs only. Never bootstrap a watermark from an existing draft."""
    path, keeper = Path(path).absolute(), Path(keeper).absolute()
    _require(path != keeper and not keeper.exists() and not keeper.is_symlink(), "new keeper required")
    generation = _PREFIX + provision(path, owner, target, body)
    os.close(os.open(keeper, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _database(path) as db:
        _attach(db, keeper, create=True)
        db.execute("UPDATE main.document SET generation=?", (generation,))
        doc = db.execute("SELECT * FROM main.document").fetchone()
        db.execute("INSERT INTO keeper.latest VALUES (1,?)", (_state(db, doc),))
    return generation


class PinnedDraftRuntime(LocalDraftRuntime):
    """All inherited actions share the same draft and keeper transaction."""

    def __init__(self, manager, path, generation, keeper, *, clock=_utc):
        _require(type(generation) is str and generation.startswith(_PREFIX), "pinned draft required")
        super().__init__(manager, path, generation[len(_PREFIX):], clock=clock)
        self._generation = generation
        self._keeper = Path(keeper).absolute()

    @contextmanager
    def _transaction(self, owner):
        rejection = None
        with super()._transaction(owner) as (db, doc, now):
            _attach(db, self._keeper)
            pin = db.execute("SELECT digest FROM keeper.latest WHERE singleton=1").fetchone()
            if pin is None or pin[0] != _state(db, doc):
                raise RecoveryError("draft watermark mismatch")
            before = db.total_changes
            try:
                yield db, doc, now
            except ValueError as error:
                # Preserve the original clock-on-rejection rule. Delay raising
                # until both the clock and its new digest have committed.
                db.execute("ROLLBACK TO action")
                rejection = error
            if before != db.total_changes or now != doc["watermark"]:
                latest = db.execute("SELECT * FROM main.document WHERE singleton=1").fetchone()
                changed = db.execute("UPDATE keeper.latest SET digest=? WHERE singleton=1 AND digest=?",
                                     (_state(db, latest), pin[0]))
                if changed.rowcount != 1:
                    raise RecoveryError("draft watermark update failed")
        if rejection is not None:
            raise rejection
