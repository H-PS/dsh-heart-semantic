"""Offline text providers with a durable, host-provisioned capability directory.

Only a trusted host calls the control plane and supplies verified principals.
No entry point imports, callable arguments, raw commands or stored request data.
"""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from threading import Lock
import time
import unicodedata
from uuid import uuid4
from weakref import WeakKeyDictionary

from s90_integrated.schema import utf16_length
from .api import Capability, CapabilityManager, Handle, Manifest, Preview, MAX_CANDIDATES
from .runtime import Principal, _snapshot as _snapshot_bindings


def _normalizer(provider, version, outputs):
    return Manifest(provider, version, (Capability("normalize", "transform", ("text",), outputs,
                                                  input_types=("text",)),))


NFC = _normalizer("canonical", 1, ("normalized",))
NFC2 = _normalizer("canonical", 2, ("normalized", "points"))
NFKC = _normalizer("compatibility", 1, ("normalized",))
SIZER = Manifest("utf16", 1, (Capability("measure", "observe", ("limit",), ("units", "fits"),
                                       requires=("normalized",), input_types=("integer",)),))
COUNTER = Manifest("codepoints", 1, (Capability("count", "observe", (), ("points",),
                                               requires=("normalized",)),))
_BUILTINS = {(m.provider, m.version): m for m in (NFC, NFC2, NFKC, SIZER, COUNTER)}
_OUTPUTS = {"normalized": str, "points": int, "units": int, "fits": bool}
MAX_PREVIEW_SECONDS = 300
_SCHEMA = (
    "CREATE TABLE catalog (generation TEXT, actor TEXT, space TEXT, revision INTEGER, fingerprint TEXT)",
    "CREATE TABLE providers (provider TEXT, version INTEGER, state TEXT, seen INTEGER, PRIMARY KEY(provider,version))",
)
_MARK_SCHEMA = "CREATE TABLE watermark (revision INTEGER, fingerprint TEXT)"
_GUARDED = "guarded:"


def _require(test):
    if not test:
        raise ValueError("unavailable or invalid local capability")


def _key(item):
    _require(type(item) is Manifest)
    key = item.provider, item.version
    _require(item == _BUILTINS.get(key))
    return key


def _state(db):
    rows = {(p,v): (status,seen) for p,v,status,seen in db.execute("SELECT * FROM providers")}
    _require(rows.keys() <= _BUILTINS.keys())
    return rows


def _fingerprint(identity, revision, state):
    records = [(asdict(_BUILTINS[k]), state[k]) for k in sorted(state)]
    data = [unicodedata.unidata_version, identity, revision, records]
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _commit_revision(db):
    generation, actor, space, previous = db.execute(
        "SELECT generation,actor,space,revision FROM catalog").fetchone()
    revision = previous + 1
    fingerprint = _fingerprint((generation, actor, space), revision, _state(db))
    db.execute("UPDATE catalog SET revision=?, fingerprint=?", (revision, fingerprint))


def _check_watermark(db):
    # The fingerprint also binds owner, generation, approved versions and revocations.
    schema = db.execute("SELECT sql FROM host.sqlite_master WHERE sql IS NOT NULL").fetchall()
    _require(schema == [(_MARK_SCHEMA,)])
    pinned = db.execute("SELECT revision,fingerprint FROM host.watermark").fetchmany(2)
    current = db.execute("SELECT revision,fingerprint FROM main.catalog").fetchmany(2)
    _require(len(pinned) == 1 and type(pinned[0][0]) is int and pinned == current)


@contextmanager
def _transaction(path, watermark=None):
    _require(not path.is_symlink() and path.is_file())
    try:
        with closing(sqlite3.connect(path.as_uri()+"?mode=rw", uri=True, isolation_level=None,
                                     timeout=3)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA synchronous=EXTRA")
            if watermark is not None:
                _require(not watermark.is_symlink() and watermark.is_file()
                         and not watermark.samefile(path))
                db.execute("ATTACH DATABASE ? AS host", (watermark.as_uri()+"?mode=rw",))
                db.execute("PRAGMA host.synchronous=EXTRA")
            db.execute("BEGIN IMMEDIATE")
            _require(db.execute("PRAGMA main.journal_mode").fetchone() == ("delete",))
            if watermark is not None:
                _require(db.execute("PRAGMA host.journal_mode").fetchone() == ("delete",))
            yield db
            # Provision and every lifecycle write change at least one row. An
            # unchanged guarded snapshot only needs to release its write locks.
            if watermark is not None and not db.total_changes:
                db.rollback()
            else:
                db.commit()
    except sqlite3.Error as exc:
        raise ValueError("catalog unavailable") from exc


def provision(path, owner, approved=(), *, watermark=None):
    """Create once. Optional independent host storage is mandatory for that generation."""
    _require(type(owner) is Principal and type(approved) is tuple)
    keys = {_key(item) for item in approved}
    _require(len(keys) == len(approved))
    generation = uuid4().hex
    target = Path(path).absolute()
    if watermark is not None:
        watermark = Path(watermark).absolute()
        _require(watermark != target)
        generation = _GUARDED + generation
    os.close(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    if watermark is not None:
        os.close(os.open(watermark, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    with _transaction(target, watermark) as db:
        for statement in _SCHEMA:
            db.execute(statement)
        db.executemany("INSERT INTO providers VALUES (?,?,'approved',0)", sorted(keys))
        identity = generation, owner.actor, owner.space
        db.execute("INSERT INTO catalog VALUES (?,?,?,0,?)",
                   (*identity, _fingerprint(identity, 0, _state(db))))
        if watermark is not None:
            db.execute(_MARK_SCHEMA.replace("TABLE ", "TABLE host."))
            db.execute("INSERT INTO host.watermark SELECT revision,fingerprint FROM main.catalog")
    return generation


def _call(handle, args):
    """Fixed pure functions. Upstream fields arrive only over declared links."""
    if handle.provider in (NFC.provider, NFKC.provider):
        form = "NFC" if handle.provider == NFC.provider else "NFKC"
        value = unicodedata.normalize(form, args["text"])
        result = {"normalized": value}
        if handle.version == 2:
            result["points"] = len(value)
        return result
    if handle.provider == SIZER.provider:
        units = utf16_length(args["normalized"])
        return {"units": units, "fits": units <= args["limit"]}
    _require(handle.provider == COUNTER.provider)
    return {"points": len(args["normalized"])}


@dataclass(slots=True, repr=False)
class _Pending:
    issued: int
    deadline: int
    inputs: dict
    approval: object | None = None


class LocalCatalog:
    """One loaded generation. Any directory change retires outstanding previews."""

    def __init__(self, path, generation, *, watermark=None):
        self._paths = (Path(path).absolute(),)
        self._pid = os.getpid()
        self._guarded = watermark is not None
        _require(type(generation) is str)
        if self._guarded:
            _require(generation.startswith(_GUARDED) and len(generation) == len(_GUARDED) + 32)
            self._paths += (Path(watermark).absolute(),)
        else:
            _require(len(generation) == 32)
        self._generation = generation
        self._lock = Lock()
        self._revision = -1
        self._state = {}
        self._manager = None
        self._pending = WeakKeyDictionary()

    def _snapshot(self, db, owner):
        _require({r[0] for r in db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")}
                 == set(_SCHEMA))
        meta = db.execute("SELECT * FROM catalog").fetchall()
        _require(len(meta) == 1 and meta[0][:3] == (self._generation, owner.actor, owner.space))
        rev, fingerprint = meta[0][3:]
        _require(type(rev) is int and rev >= max(0, self._revision))
        state = _state(db)
        _require(_fingerprint(meta[0][:3], rev, state) == fingerprint)
        if rev == self._revision:
            _require(state == self._state)
            return rev, state, self._manager
        # A peer may skip many revisions. The approval set is fixed for this
        # generation and neither a previous installation nor a revoke can vanish.
        if self._revision >= 0:
            _require(state.keys() == self._state.keys())
            for key, (previous, installed) in self._state.items():
                _require(not installed or state[key][1] == 1)
                _require(previous != "revoked" or state[key] == (previous, installed))
        active = []
        for key, (status, seen) in state.items():
            _require(status in ("approved", "live", "removed", "revoked") and seen in (0, 1))
            _require(status == "revoked" or seen == int(status != "approved"))
            if status == "live":
                _require(key[1] == self._highest(state, key[0]))
                active.append(_BUILTINS[key])
        manager = CapabilityManager(tuple(active))
        for manifest in active:
            manager.install(manifest.provider, manifest)
        return rev, state, manager

    @contextmanager
    def _open(self, owner):
        # Do not enter an inherited lock or accept a copied pending input.
        _require(type(owner) is Principal and self._pid == os.getpid())
        with self._lock:
            with _transaction(*self._paths) as db:
                if self._guarded:
                    _check_watermark(db)
                current = self._snapshot(db, owner)
                if current[0] != self._revision:
                    self._pending.clear()
                    self._revision, self._state, self._manager = current
                yield db
                # Read back under the write lock, but publish only after COMMIT.
                updated = self._snapshot(db, owner) if db.total_changes else None
                if updated is not None and self._guarded:
                    change = db.execute("UPDATE host.watermark SET (revision,fingerprint)="
                                        "(SELECT revision,fingerprint FROM main.catalog)")
                    _require(change.rowcount == 1)
            if updated is not None:
                self._pending.clear()
                self._revision, self._state, self._manager = updated

    @staticmethod
    def _highest(state, provider):
        return max((v for (p,v), (_,seen) in state.items() if p == provider and seen), default=0)

    def checkpoint(self, owner):
        """The host retains this value outside the directory after lifecycle changes."""
        with self._open(owner) as db:
            return db.execute("SELECT fingerprint FROM catalog").fetchone()[0]

    @classmethod
    def restore(cls, path, generation, owner, *, expected, watermark=None):
        """Reopen only the exact snapshot last pinned by the trusted host."""
        _require(type(expected) is str and len(expected) == 64)
        catalog = cls(path, generation, watermark=watermark)
        _require(catalog.checkpoint(owner) == expected)
        return catalog

    def install(self, owner, manifest):
        key = _key(manifest)
        with self._open(owner) as db:
            _require(key in self._state and self._state[key][0] != "revoked"
                     and manifest.version >= self._highest(self._state, manifest.provider))
            if self._state[key][0] == "live":
                return False
            db.execute("UPDATE providers SET state='removed' WHERE provider=? AND state='live'", (key[0],))
            db.execute("UPDATE providers SET state='live',seen=1 WHERE provider=? AND version=?", key)
            _commit_revision(db)
            return True

    def uninstall(self, owner, handle):
        with self._open(owner) as db:
            _require(type(handle) is Handle and self._manager.is_current(handle))
            db.execute("UPDATE providers SET state='removed' WHERE provider=? AND version=?",
                       (handle.provider, handle.version))
            _commit_revision(db)

    def revoke(self, owner, manifest):
        key = _key(manifest)
        with self._open(owner) as db:
            _require(key in self._state)
            if self._state[key][0] == "revoked":
                return False
            db.execute("UPDATE providers SET state='revoked' WHERE provider=? AND version=?", key)
            _commit_revision(db)
            return True

    def discover(self, owner, *, category=None, provider=None):
        with self._open(owner):
            return self._manager.discover(category=category, provider=provider)

    def resolve(self, owner, name, *, provider=None):
        with self._open(owner):
            return self._manager.resolve(name, provider=provider)

    def preview(self, owner, goals, bindings, *, sources=None, valid_for_s=MAX_PREVIEW_SECONDS):
        """Issue one process-local preview for at most five minutes of monotonic time."""
        _require(type(valid_for_s) is int and 1 <= valid_for_s <= MAX_PREVIEW_SECONDS)
        with self._open(owner):
            _require(type(bindings) is dict and 1 <= len(bindings) <= MAX_CANDIDATES)
            _require(all(type(arg) is dict for arg in bindings.values()))
            copied = {h: args.copy() for h, args in bindings.items()}
            plan = self._manager.preview(goals, copied, sources=sources)
            for args in copied.values():
                if "text" in args:
                    _require(len(args["text"]) <= 8192)
                    args["text"].encode("utf-8")
                if "limit" in args:
                    _require(0 <= args["limit"] <= 2**31-1)
            issued = time.monotonic_ns()
            for prior, item in list(self._pending.items()):
                if not item.issued <= issued < item.deadline:
                    del self._pending[prior]
            deadline = issued + valid_for_s * 10**9
            self._pending[plan] = _Pending(issued, deadline, {h: copied[h] for h in plan.steps})
            return plan

    def _review_locked(self, plan, bindings):
        _require(self._guarded and type(plan) is Preview and self._manager.is_current(plan)
                 and plan in self._pending)
        item = self._pending[plan]
        if not item.issued <= time.monotonic_ns() < item.deadline:
            del self._pending[plan]
            raise ValueError("expired capability preview")
        _require(item.approval is None and _snapshot_bindings(bindings, plan.steps) == item.inputs)
        return item

    def approve(self, owner, plan, bindings):
        """Trusted host confirms only the selected steps, their typed inputs and this preview."""
        with self._open(owner):
            item = self._review_locked(plan, bindings)
            item.approval = object()
            return item.approval

    def approve_and_execute(self, owner, plan, bindings):
        """Trusted host only. Confirm a reviewed preview for immediate use.

        Review must finish outside the transaction. No approval object leaves
        this call, and a previously issued one cannot be replaced here.
        """
        with self._open(owner):
            item = self._review_locked(plan, bindings)
            return self._dispatch_locked(plan, item)

    def execute(self, owner, plan, *, approval=None):
        """Only host-approved pure steps. Consume the exact preview before dispatch."""
        with self._open(owner):
            _require(type(plan) is Preview and self._manager.is_current(plan) and plan in self._pending)
            item = self._pending[plan]
            _require(approval is item.approval and (not self._guarded or approval is not None))
            return self._dispatch_locked(plan, item)

    def _dispatch_locked(self, plan, item):
        del self._pending[plan]
        outputs = {}
        for step in plan.steps:
            args = item.inputs[step]
            for link in plan.links:
                if link.consumer is step:
                    args[link.output] = outputs[link.producer][link.output]
            _require(item.issued <= time.monotonic_ns() < item.deadline)
            result = _call(step, args)
            _require(type(result) is dict and result.keys() == set(step.capability.outputs)
                     and all(type(v) is _OUTPUTS[k] for k,v in result.items()))
            outputs[step] = result
        return {goal: next(out[goal] for out in outputs.values() if goal in out) for goal in plan.goals}
