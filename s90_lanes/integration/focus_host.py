"""Opt-in, serialized candidate focus for hosts with durable journal publication.

The host owns the ordered journal, clock domain, single-writer lease and latest
digest per (scope, speaker). Its publish(previous_digest, payload) must commit
the matching journal prefix and new digest together, returning True only after
a durable conditional write. None as predecessor means insert only.
Only heart.focus.published.v2 checkpoints record ordered processing with
persistent denials. Quarantine older streams for host review. Never relabel a
v1 snapshot, clear restrictions or replay external actions during migration.
"""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from threading import Lock

from s90_integrated.schema import ContractError

from . import focus_checkpoint
from .focus import FocusSession, _deadlines, _journal, _retired_replies


class _PublishingSession(FocusSession):
    _published = True

    def _reservation_deadline(self, rows, active):
        # Replay only the dependency metadata across the bounded journal.
        # Truncating to the decoder's window can lose an expired ancestor.
        parents = {}
        for origin, control in self._revisions:
            parents.setdefault(control, set()).add(origin)
        # Each v+1 update (including withdrawal) invalidates exactly v.
        # The explicit reply graph alone misses controls bound by semantics.
        invalid = {(row["id"], row["version"] - 1) for row in rows if row["version"] > 1}
        invalid.update(_retired_replies(rows, self._revisions))
        limits = dict.fromkeys(invalid | self._cancelled | self._unresolved, 0)
        return _deadlines(rows, limits, parents)[-1]

    def _finish_build(self, root, messages, state=None):
        # Ordinary sessions can silently drop an obsolete callback. A durable
        # writer must distinguish an abandoned build from a non-dispatching
        # journal entry (peer, withdrawal, already expired). Advancing the
        # prefix on the former would lose any edit it had not yet applied.
        if not super()._finish_build(root, messages, state):
            raise ContractError("focus build expired or superseded before publication")
        # A new edit can bind an earlier version during inference. Finalize
        # both references under the session lock before accepting any edits.
        if state is not None and state.deadlines[-1] < root.expires_at:
            until = state.deadlines[-1]
            if self._last_time >= until:
                self._root = None
                raise ContractError("focus evidence expired during decode")
            self._root = state.root = replace(root, expires_at=until)
        return True


def create(*, scope, self_speaker, clock, publish, ttl=30, budget_utf16=256):
    """Start an empty stream. Existing streams must use resume, even after a crash."""
    session = _PublishingSession(scope=scope, self_speaker=self_speaker, clock=clock,
                                 mode="candidate", ttl=ttl, budget_utf16=budget_utf16)
    return _HostedFocus(session, scope, publish, None, 0)


def resume(*, scope, self_speaker, clock, publish, prefix, checkpoint, checkpoint_sha256,
           ttl=30, budget_utf16=256):
    """Verify exactly the published prefix now, before accepting any new turn."""
    pinned = focus_checkpoint.load(checkpoint, checkpoint_sha256, scope, self_speaker, published=True)
    rows, history = _journal(prefix, scope)
    if len(rows) != pinned.count:
        raise ContractError("expected exactly the published focus prefix")
    session = _PublishingSession(scope=scope, self_speaker=self_speaker, clock=clock,
                                 mode="candidate", ttl=ttl, budget_utf16=budget_utf16,
                                 checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha256)
    if session.begin(rows) is not None:
        raise ContractError("unexpected recovered callback")
    if _journal(prefix, scope)[1] != history:
        raise ContractError("focus journal changed during recovery")
    return _HostedFocus(session, scope, publish, checkpoint_sha256, pinned.count)


class _HostedFocus:
    def __init__(self, session, scope, publish, head, count):
        if not callable(publish):
            raise ContractError("missing focus publisher")
        self._session = session
        self._scope = scope
        self._publish = publish
        self._head = head
        self._count = count
        self._lock = Lock()

    @contextmanager
    def _operation(self):
        # Never await a host callback while holding the session's own lock.
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize host focus operations")
        try:
            if self._session is None:
                raise ContractError("reload focus from the host journal")
            yield self._session
        finally:
            self._lock.release()

    def _save(self, payload):
        if self._publish(self._head, payload) is not True:
            raise ContractError("focus checkpoint publication not confirmed")
        self._head = sha256(payload).hexdigest()

    def begin(self, messages):
        """Submit a stable journal snapshot with zero or one new version."""
        with self._operation() as session:
            # Even a rejected gap may contain a cancellation. Invalidate the
            # prior handle until the host reloads a confirmed journal head.
            self._session = None
            rows, history = _journal(messages, self._scope)
            if len(rows) not in (self._count, self._count + 1):
                raise ContractError("missing or skipped focus update")
            root = session.begin(rows)
            if len(rows) > self._count:
                if root is not None:
                    view = session.snapshot(root)
                    if not view or not view["healthy"] or view["selected"] != "candidate":
                        raise ContractError("focus candidate unavailable")
                payload = session.checkpoint()
                if _journal(messages, self._scope)[1] != history:
                    raise ContractError("focus journal changed before publication")
                self._save(payload)
                self._count = len(rows)
                # The commit is final even if the callback expired during IO.
                if root is not None and session.snapshot(root) is None:
                    root = None
            if _journal(messages, self._scope)[1] != history:
                raise ContractError("focus journal changed during publication or replay")
            self._session = session
            return root

    def cancel(self, root):
        with self._operation() as session:
            self._session = None
            changed = session.cancel(root)
            if changed:
                self._save(session.checkpoint())
            self._session = session
            return changed

    def snapshot(self, root):
        with self._operation() as session:
            return session.snapshot(root)

    def claim_recall(self, root):
        with self._operation() as session:
            return session.claim_recall(root)

    def merge(self, root, references):
        with self._operation() as session:
            return session.merge(root, references)
