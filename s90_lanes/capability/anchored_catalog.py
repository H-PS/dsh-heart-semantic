"""Opt-in local catalog generation with an independently retained host position.

The host must protect the anchor against rollback, pin all three paths, and
authenticate the principal. Only new generations can acquire this contract.
"""
from contextlib import closing, contextmanager
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from .local_catalog import (
    LocalCatalog, _GUARDED, _MARK_SCHEMA, _SCHEMA, _check_watermark,
    _fingerprint, _key, _require, _state,
)
from .runtime import Principal

_PREFIX = "anchored-v1:"
_POSITION = "CREATE TABLE position (generation TEXT, revision INTEGER, fingerprint TEXT)"


def _separate(paths):
    # Compare directory identities even before creation, including parent aliases.
    entries = set()
    for path in paths:
        folder = path.parent.stat()
        entry = folder.st_dev, folder.st_ino, os.path.normcase(path.name)
        _require(entry not in entries)
        entries.add(entry)
    for dev, ino, name in entries:
        _require(all((dev, ino, name+suffix) not in entries
                     for suffix in ("-journal", "-wal", "-shm")))


@contextmanager
def _transaction(path, watermark, anchor):
    paths = path, watermark, anchor
    _separate(paths)
    _require(all(not p.is_symlink() and p.is_file() for p in paths))
    _require(len({(s.st_dev, s.st_ino) for s in map(Path.stat, paths)}) == 3)
    try:
        with closing(sqlite3.connect(path.as_uri()+"?mode=rw", uri=True, isolation_level=None,
                                     timeout=3)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("ATTACH DATABASE ? AS host", (watermark.as_uri()+"?mode=rw",))
            db.execute("ATTACH DATABASE ? AS keeper", (anchor.as_uri()+"?mode=rw",))
            for name in ("main", "host", "keeper"):
                db.execute(f"PRAGMA {name}.synchronous=EXTRA")
            db.execute("BEGIN IMMEDIATE")
            for name in ("main", "host", "keeper"):
                _require(db.execute(f"PRAGMA {name}.journal_mode").fetchone() == ("delete",))
                _require(db.execute(f"PRAGMA {name}.synchronous").fetchone() == (3,))
            yield db
            if db.total_changes:
                db.commit()
            else:
                db.rollback()
    except sqlite3.Error as exc:
        raise ValueError("anchored catalog unavailable") from exc


def _position(db):
    return db.execute("SELECT generation,revision,fingerprint FROM main.catalog").fetchone()


def _verified_position(db):
    _check_watermark(db)
    schema = db.execute("SELECT sql FROM keeper.sqlite_master WHERE sql IS NOT NULL").fetchall()
    _require(schema == [(_POSITION,)])
    position = _position(db)
    observed = db.execute("SELECT * FROM keeper.position").fetchmany(2)
    _require(observed == [position] and type(position[1]) is int)
    return position


def _advance(db, previous):
    current = _position(db)
    _require(current[0] == previous[0] and current[1] == previous[1]+1)
    mark = db.execute("UPDATE host.watermark SET revision=?,fingerprint=?", current[1:])
    change = db.execute("UPDATE keeper.position SET revision=?,fingerprint=? "
                        "WHERE generation=? AND revision=? AND fingerprint=?", current[1:]+previous)
    _require(mark.rowcount == change.rowcount == 1)


def provision_anchored(path, owner, approved=(), *, watermark, anchor):
    """Create fresh files only. Never derive a missing host position from the pair."""
    _require(type(owner) is Principal and type(approved) is tuple)
    keys = {_key(m) for m in approved}
    _require(len(keys) == len(approved))
    paths = tuple(Path(p).absolute() for p in (path, watermark, anchor))
    _separate(paths)
    _require(all(not p.exists() and not p.is_symlink() for p in paths))
    for p in paths:
        os.close(os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    generation = _PREFIX + _GUARDED + uuid4().hex
    with _transaction(*paths) as db:
        for statement in _SCHEMA:
            db.execute(statement)
        db.execute(_MARK_SCHEMA.replace("TABLE ", "TABLE host."))
        db.execute(_POSITION.replace("TABLE ", "TABLE keeper."))
        db.executemany("INSERT INTO providers VALUES (?,?,'approved',0)", sorted(keys))
        identity = generation, owner.actor, owner.space
        db.execute("INSERT INTO catalog VALUES (?,?,?,0,?)",
                   (*identity, _fingerprint(identity, 0, _state(db))))
        db.execute("INSERT INTO host.watermark SELECT revision,fingerprint FROM main.catalog")
        db.execute("INSERT INTO keeper.position VALUES (?,?,?)", _position(db))
        _verified_position(db)
    return generation


class AnchoredCatalog(LocalCatalog):
    """A separate generation. Recheck all three files before any use or change."""

    def __init__(self, path, generation, *, watermark, anchor):
        _require(type(generation) is str and generation.startswith(_PREFIX) and watermark is not None)
        super().__init__(path, generation[len(_PREFIX):], watermark=watermark)
        self._generation = generation
        self._paths += (Path(anchor).absolute(),)

    @classmethod
    def restore(cls, path, generation, owner, *, expected, watermark, anchor):
        _require(type(expected) is str and len(expected) == 64)
        catalog = cls(path, generation, watermark=watermark, anchor=anchor)
        _require(catalog.checkpoint(owner) == expected)
        return catalog

    @contextmanager
    def _open(self, owner):
        _require(type(owner) is Principal and self._pid == os.getpid())
        with self._lock:
            verified = False
            try:
                with _transaction(*self._paths) as db:
                    previous = _verified_position(db)
                    current = self._snapshot(db, owner)
                    verified = True
                    if current[0] != self._revision:
                        self._pending.clear()
                        self._revision, self._state, self._manager = current
                    yield db
                    updated = self._snapshot(db, owner) if db.total_changes else None
                    if updated is not None:
                        _advance(db, previous)
            finally:
                if not verified:
                    # Never revive a pending approval across a gap in host progress.
                    self._pending.clear()
            # A failed COMMIT must never advance this reader's in-memory position.
            if updated is not None:
                self._pending.clear()
                self._revision, self._state, self._manager = updated
