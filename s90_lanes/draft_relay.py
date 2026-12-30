"""Explicit host delivery barrier for one private draft and one PAS writer.

The trusted host retains a separate relay file and its creation ID, serializes
incoming deliveries (including retries), and never restores either database
from an older image. Other processes may retire, never inherit, a review.
"""
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock
from uuid import uuid4

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _timestamp
from s90_lanes.capability.local_draft import LocalDraftRuntime, _database
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.capability.runtime import Principal
from s90_lanes.draft_behavior import DraftBehaviorSession, DraftReview

_SCHEMA = """CREATE TABLE relay(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1), creation TEXT NOT NULL,
    generation TEXT NOT NULL, actor TEXT NOT NULL, space TEXT NOT NULL,
    ordinal INTEGER NOT NULL, operation TEXT, draining INTEGER NOT NULL)"""
_CHECKPOINT_SCHEMA = "heart.draft.relay.checkpoint.v2"
_MAX_CHECKPOINT = 1024 * 1024


def _binding(drafts, owner):
    if type(drafts) is not LocalDraftRuntime or type(owner) is not Principal:
        raise ContractError("expected a private local draft and its owner")
    return drafts._generation, owner.actor, owner.space


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def _profile_digest(pas):
    # Each accepted version contributes one fixed-size digest, in journal order.
    return sha256(b"heart.relay.profiles.v1\0" + b"".join(pas._packer.prefix)).hexdigest()


def _session_settings(local):
    pas = local._session._pas
    living = pas._living
    packer = pas._packer
    zone = getattr(living._zone, "key", str(living._zone))
    return dict(scope=living._scope, speaker=living._speaker, agent=living._agent,
                zone=zone, tokenizer=packer.tokenizer, budget_tokens=packer.budget,
                budget_utf16=living._reports._budget)


def provision_relay(path, drafts, owner):
    """Provision once, before the first delivery to a dedicated draft."""
    binding = _binding(drafts, owner)
    with drafts._transaction(owner) as (db, _, _now):
        if db.execute("SELECT 1 FROM calls LIMIT 1").fetchone():
            raise ContractError("cannot adopt existing draft operations")
    path = Path(path).absolute()
    creation = uuid4().hex
    os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    with _database(path) as db:
        db.execute(_SCHEMA)
        db.execute("INSERT INTO relay VALUES (1,?,?,?,?,0,NULL,0)", (creation, *binding))
    return creation


class DraftRelay:
    """An independent receiver only needs advance. No grants or text cross processes."""

    def __init__(self, path, creation, drafts, owner):
        self._path = Path(path).absolute()
        self._identity = (creation, *_binding(drafts, owner))
        self._drafts, self._owner = drafts, owner

    @contextmanager
    def _head(self):
        with _database(self._path) as db:
            if [row[0] for row in db.execute("SELECT sql FROM sqlite_master")] != [_SCHEMA]:
                raise RecoveryError("unexpected draft relay schema")
            head = db.execute("SELECT * FROM relay WHERE singleton=1").fetchone()
            if (head is None or head[1:5] != self._identity or type(head["ordinal"]) is not int
                    or head["ordinal"] < 0 or head["draining"] not in (0, 1)
                    or head["draining"] and head["operation"] is None):
                raise RecoveryError("unexpected draft relay binding or state")
            yield db, head

    def advance(self, ordinal):
        """Invalidate first. An interrupted drain must finish before the next delivery."""
        with self._head() as (db, row):
            retry = bool(row["draining"])
            expected = row["ordinal"] if retry else row["ordinal"] + 1
            if type(ordinal) is not int or ordinal != expected:
                raise ContractError("expected the next host delivery or pending retry")
            operation = row["operation"]
            if not retry:
                db.execute("UPDATE relay SET ordinal=?, draining=?", (ordinal, int(operation is not None)))
        if operation is None:
            return None
        # Cancellation is idempotent. A crash between these commits leaves a
        # durable obligation, never permission to publish a new operation.
        with self._head() as (db, row):
            if (row["ordinal"], row["operation"], row["draining"]) != (ordinal, operation, 1):
                raise ContractError("delivery already drained")
            receipt = self._drafts.cancel(self._owner, operation)
            observed = self._drafts.inspect(self._owner, operation)
            if observed.status not in ("cancelled", "unknown", "verified_local") or receipt != observed:
                raise RecoveryError("draft retirement not verified")
            db.execute("UPDATE relay SET operation=NULL, draining=0")
            return observed

    @contextmanager
    def _current(self, ordinal, operation):
        with self._head() as (db, row):
            if row["draining"] or ordinal != row["ordinal"] or operation != row["operation"]:
                raise ContractError("superseded draft delivery")
            yield db

    def _recovery_time(self, requested):
        # The plain relay only has a caller-supplied PAS clock.
        return requested

    @contextmanager
    def _writable(self, ordinal, operation):
        with self._head() as (_, row):
            yield (row["ordinal"], row["operation"], row["draining"]) == (ordinal, operation, 0)


class RelayedDraftSession:
    """Keep the original PAS and approval objects private to the one issuing process."""

    def __init__(self, relay, **options):
        if type(relay) is not DraftRelay:
            raise ContractError("expected draft relay")
        self._relay = relay
        self._local = DraftBehaviorSession(drafts=relay._drafts, scope=relay._owner.space,
                                           self_speaker=relay._owner.actor, **options)
        self._ordinal = None
        self._lock = Lock()

    def checkpoint(self):
        """Export only a quiet PAS prefix; draft reviews never cross a restart."""
        with self._serial():
            if self._ordinal is None:
                raise ContractError("incomplete draft delivery")
            if (self._local._preview is not None or self._local._review is not None
                    or self._local._confirmation is not None):
                raise ContractError("draft operation is not quiet")
            with self._relay._current(self._ordinal, None):
                pas = self._local._session._pas
                now = pas._living._now
                state = dict(schema=_CHECKPOINT_SCHEMA, relay=list(self._relay._identity),
                             ordinal=self._ordinal, now=now, settings=_session_settings(self._local),
                             text_only_ids=sorted(self._local._session._text_only_ids),
                             profiles=_profile_digest(pas), pas=pas._checkpoint())
                raw = _encode(state)
                if len(raw) > _MAX_CHECKPOINT:
                    raise ContractError("oversize draft relay checkpoint")
                return raw

    @classmethod
    def restore(cls, raw, relay, *, expected_sha256, messages, activities, profiles,
                ordinal, now_utc, **options):
        """Restore a quiet prefix only after rechecking the current relay head."""
        try:
            if not isinstance(relay, DraftRelay):
                raise ContractError("expected draft relay")
            if (type(raw) is not bytes or not 0 < len(raw) <= _MAX_CHECKPOINT
                    or type(expected_sha256) is not str
                    or sha256(raw).hexdigest() != expected_sha256):
                raise ContractError("wrong draft relay checkpoint")
            state = json.loads(raw)
            if (type(state) is not dict
                    or state.keys() != {"schema", "relay", "ordinal", "now", "settings",
                                        "text_only_ids", "profiles", "pas"}
                    or state["schema"] != _CHECKPOINT_SCHEMA
                    or _encode(state) != raw
                    or type(state["relay"]) is not list
                    or tuple(state["relay"]) != relay._identity
                    or type(state["ordinal"]) is not int
                    or state["ordinal"] < 0
                    or state["ordinal"] != ordinal
                    or type(state["text_only_ids"]) is not list
                    or state["text_only_ids"] != sorted(set(state["text_only_ids"]))
                    or not all(type(item) is str for item in state["text_only_ids"])):
                raise ContractError("invalid draft relay checkpoint")
            if type(ordinal) is not int or ordinal < 0:
                raise ContractError("invalid draft relay ordinal")
            state_now = _timestamp(state["now"])
            if _timestamp(now_utc) < state_now:
                raise ContractError("draft relay clock regression")
            live = cls(relay, **options)
            if _encode(_session_settings(live._local)) != _encode(state["settings"]):
                raise ContractError("wrong draft relay settings")
            with relay._current(ordinal, None):
                start = relay._recovery_time(now_utc)
                pas = live._local._session._pas
                pas._resume(state["pas"], messages=messages, activities=activities,
                            profiles=profiles, now=state_now,
                            budget_utf16=state["settings"]["budget_utf16"])
                if _profile_digest(pas) != state["profiles"]:
                    raise ContractError("wrong draft relay profile prefix")
                # Check historical evidence at its original cutoff, then pin
                # the current time before accepting another delivery.
                pas._living._now = relay._recovery_time(start)
                live._local._session._text_only_ids = set(state["text_only_ids"])
                live._ordinal = ordinal
            return live
        except ContractError:
            raise
        except (KeyError, TypeError, ValueError, UnicodeError, OverflowError,
                RecursionError, json.JSONDecodeError) as exc:
            raise ContractError("invalid draft relay checkpoint") from exc

    @contextmanager
    def _serial(self):
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize draft deliveries")
        try:
            yield
        finally:
            self._lock.release()

    def begin(self, messages, *, ordinal, activities, profiles, now_utc):
        with self._serial():
            self._ordinal = None
            try:
                self._relay.advance(ordinal)
            except BaseException:
                # Preserve all three observed prefixes even before the original
                # session can run its own retirement and control observers.
                # Cancelled tasks can also be retried in the same process.
                pas = self._local._session._pas
                try:
                    pas._observe_control(messages, activities, now_utc)
                finally:
                    pas._packer.observe(profiles, pas._living._now)
                raise
            view = self._local.begin(messages, activities=activities, profiles=profiles, now_utc=now_utc)
            self._ordinal = ordinal
            return view

    def preview(self, choice, grant, *, deadline_utc):
        with self._serial():
            with self._relay._current(self._ordinal, None) as db:
                review = self._local.preview(choice, grant, deadline_utc=deadline_utc)
                guard = partial(self._relay._writable, self._ordinal, review.operation)
                self._relay._drafts._guard_write(self._local._preview, guard)
                db.execute("UPDATE relay SET operation=?", (review.operation,))
            return review

    def _review(self, review):
        if type(review) is not DraftReview or review is not self._local._review:
            raise ContractError("expected current private review")
        return self._relay._current(self._ordinal, review.operation)

    def confirm(self, review):
        with self._serial(), self._review(review):
            self._local.confirm(review)

    def execute(self, review):
        with self._serial():
            with self._review(review):
                pass
            # Do not hold the relay across dispatch. Draft.cancel and _apply
            # decide the race in the same private document transaction.
            return self._local.execute(review)

    def cancel(self):
        with self._serial():
            self._ordinal = None
            return self._local.cancel()
