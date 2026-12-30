"""Explicit local draft delivery with independently retained transaction state.

Use new private directories under one host. Back up the host directory and
binding separately from replaceable files. Host authentication, exclusive
custody and serialization of full PAS inputs remain prerequisites.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from threading import Lock
from uuid import uuid4

from s90_integrated.schema import ContractError
from s90_lanes.behavior import BehaviorSession
from s90_lanes.capability.local_draft import _database, _utc
from s90_lanes.capability.pinned_draft import PinnedDraftRuntime, _attach, provision_pinned
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.capability.runtime import Principal
from s90_lanes.draft_behavior import DraftBehaviorSession
from s90_lanes.draft_relay import DraftRelay, RelayedDraftSession, _SCHEMA


@dataclass(frozen=True)
class RelayBinding:
    generation: str
    creation: str


def _paths(data, host):
    data, host = Path(data).resolve(), Path(host).resolve()
    if host.is_relative_to(data) or not data.is_dir() or not host.is_dir():
        raise ContractError("expected separate private directories")
    return data, host


def _digest(row):
    if row["operation"] is not None and type(row["operation"]) is not str:
        raise RecoveryError("invalid relay operation")
    body = json.dumps(tuple(row), separators=(",", ":")).encode()
    return sha256(b"heart.draft.relay.v1\0" + body).hexdigest()


def provision_pair(data, host, owner, target, body=""):
    """Never attach a fresh head to an existing draft or restore an old permit."""
    data, host = _paths(data, host)
    delivery, latest = data/"relay.db", host/"relay.latest"
    if any(os.path.lexists(p) for p in (delivery, latest)):
        raise FileExistsError("new relay required")
    generation = provision_pinned(data/"draft.db", host/"draft.latest", owner, target, body)
    creation = uuid4().hex
    for path in (delivery, latest):
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _database(delivery) as db:
        db.execute(_SCHEMA)
        db.execute("INSERT INTO relay VALUES (1,?,?,?,?,0,NULL,0)",
                   (creation, generation, owner.actor, owner.space))
        _attach(db, latest, create=True)
        row = db.execute("SELECT * FROM main.relay WHERE singleton=1").fetchone()
        db.execute("INSERT INTO keeper.latest VALUES(1,?)", (_digest(row),))
    return RelayBinding(generation, creation)


class PinnedRelay(DraftRelay):
    """Keep the two independent commits of advance, including interrupted drains."""

    def __init__(self, data, host, binding, owner, manager, *, clock=_utc):
        if (type(binding) is not RelayBinding or type(owner) is not Principal
                or type(binding.creation) is not str or not re.fullmatch("[0-9a-f]{32}", binding.creation)):
            raise ContractError("expected pinned delivery identity")
        data, host = _paths(data, host)
        self._drafts = PinnedDraftRuntime(manager, data/"draft.db", binding.generation,
                                          host/"draft.latest", clock=clock)
        self._owner = owner
        self._path, self._latest = data/"relay.db", host/"relay.latest"
        self._identity = (binding.creation, binding.generation, owner.actor, owner.space)

    @property
    def drafts(self):
        return self._drafts

    def _recovery_time(self, requested):
        # Delivery lock first, then the document and its independent keeper.
        # Commit each sample even if rebuilding the PAS prefix later fails.
        try:
            with self._drafts._transaction(self._owner) as (_, _, now):
                if now < requested:
                    raise ContractError("relay recovery exceeds host clock")
                return now
        except ContractError:
            raise
        except ValueError as exc:
            raise ContractError("draft host clock check failed") from exc

    @contextmanager
    def _head(self):
        # R49 acquires delivery before the document. Keep distinct SQLite
        # keepers so nested document commits never reacquire the relay lock.
        with super()._head() as (db, head):
            _attach(db, self._latest)
            pin = db.execute("SELECT digest FROM keeper.latest WHERE singleton=1").fetchone()
            if pin is None or pin[0] != _digest(head):
                raise RecoveryError("relay watermark mismatch")
            before = db.total_changes
            yield db, head
            if db.total_changes != before:
                updated = db.execute("SELECT * FROM main.relay WHERE singleton=1").fetchone()
                change = db.execute("UPDATE keeper.latest SET digest=? WHERE singleton=1 AND digest=?",
                                    (_digest(updated), pin[0]))
                if change.rowcount != 1:
                    raise RecoveryError("relay watermark update failed")


class _PinnedBehavior(DraftBehaviorSession):
    """Reuse the original choice and approval methods with a fixed pinned tool."""

    def __init__(self, relay, **options):
        if type(relay) is not PinnedRelay or type(relay.drafts) is not PinnedDraftRuntime:
            raise ContractError("expected pinned relay")
        self._owner, self._drafts = relay._owner, relay.drafts
        self._session = BehaviorSession(scope=self._owner.space, self_speaker=self._owner.actor, **options)
        self._lock = Lock()
        self._proposal = self._preview = self._review = self._confirmation = None


class PinnedRelaySession(RelayedDraftSession):
    """The original host retains approval objects. Other receivers can only drain."""

    def __init__(self, relay, **options):
        self._local = _PinnedBehavior(relay, **options)
        self._relay, self._ordinal, self._lock = relay, None, Lock()
