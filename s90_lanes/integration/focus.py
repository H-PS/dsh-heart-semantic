"""Opt-in focus over a host-verified, append-only shadow journal.

All public turn numbers index the active host window (last 50 live revisions).
Redacted positions in sources are None. Only PAS context spends the UTF-16 budget.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import inf
from threading import Lock
from time import monotonic

from s90_integrated.schema import ContractError, utf16_length

from . import association, focus_checkpoint, shadow
from .views import _freeze

_ABSENT = object()


@dataclass(frozen=True, eq=False)
class FocusRoot:
    """A local callback handle. Matching fields alone never grant a callback."""

    scope: str
    speaker: str
    id: str
    version: int
    expires_at: float


@dataclass
class _Round:
    root: FocusRoot
    window: association._Window
    deadlines: tuple
    events: list
    hits: list
    suspended: frozenset
    edits: tuple
    dependencies: dict
    unresolved: frozenset
    phase: str = "idle"
    chosen: tuple = ()


def _seconds(value):
    if type(value) not in (int, float) or not 0 <= value <= 1e15:
        raise ContractError("expected non-negative monotonic seconds")
    return value


def _expiry(row):
    return _seconds(row["expires_at"]) if "expires_at" in row else inf


def _records(items, minimum, maximum):
    """Snapshot the bounded list and each record before validating its fields."""
    if not isinstance(items, list) or not minimum <= len(items) <= maximum:
        raise ContractError(f"expected {minimum}..{maximum} records")
    records = items.copy()
    if not minimum <= len(records) <= maximum:
        raise ContractError(f"expected {minimum}..{maximum} records")
    for raw in records:
        if not isinstance(raw, dict):
            raise ContractError("expected a record")
        yield dict(raw)


def _journal(messages, scope):
    unique = {}
    signatures = []
    for row in _records(messages, 1, 256):
        if isinstance(row.get("reply_to"), list):
            row["reply_to"] = tuple(row["reply_to"])
        key = shadow._validate_update(row, scope)
        if row.keys() - {"scope", "speaker", "id", "version", "text", "reply_to", "withdrawn",
                         "allow_context", "world", "expires_at", "long_term_intent"}:
            raise ContractError("unexpected shadow message field")
        intent = row.get("long_term_intent", False)
        if type(intent) is not bool or intent and (
                not row.get("allow_context") or row.get("world", "conversation") != "conversation"):
            raise ContractError("intent requires an explicitly shared conversation turn")
        deadline = _expiry(row)
        if key in unique:
            if row != unique[key]:
                raise ContractError("conflicting redelivery")
            continue
        unique[key] = row
        signatures.append((key, row["speaker"], row.get("withdrawn", False), row.get("reply_to"),
                           row.get("allow_context", False), row.get("world"), deadline, intent,
                           sha256(row.get("text", "").encode()).digest()))
    return list(unique.values()), signatures


def _deadlines(rows, limits=None, dependencies=None):
    """Parents precede their children after authorization and revision replay."""
    by_version = {}
    for row in rows:
        key = row["id"], row["version"]
        until = _expiry(row) if limits is None else min(_expiry(row), limits.get(key, inf))
        if "reply_to" in row:
            until = min(until, by_version.get(tuple(row["reply_to"]), inf))
        if dependencies:
            for parent in dependencies.get(key, ()):
                until = min(until, by_version.get(parent, 0))
        by_version[key] = until
    return tuple(by_version.values())


def _span(window, span):
    turn, start, end = span
    return [window.positions[turn], start, end]


def _key(row):
    return row["id"], row["version"]


def _denies_control(row):
    """Only a complete first-person denial can rule out a pending cancellation.

    Keep questions, imperatives, multi-clause messages and composed negations
    in the ordinary decoder. A denial supplies no new evidence for an order.
    """
    from s90_lanes.crossturn.controls import _CONTROL
    from s90_lanes.joint.scope import proposition_scope

    text = row["text"]
    marker = _CONTROL.search(text)
    if not marker or text[marker.end():].strip(" \t\r\n。.!！"):
        return False
    start, end = (utf16_length(text[:i]) for i in marker.span())
    scope = proposition_scope([row], [0, start, end])
    cues = scope["evidence"]["negated"]
    if not scope["negated"] or scope["quoted"] or scope["hypothetical"] or len(cues) != 1:
        return False
    _, left, right = cues[0]
    raw = text.encode("utf-16-le")
    return (right == start and raw[:2 * left].decode("utf-16-le").strip() in {"我", "本人"}
            and raw[2 * left:2 * right].decode("utf-16-le").endswith(("没", "没有", "未", "曾")))


def _controls(rows, positions, order):
    """Distinguish ordinal references from controls requiring explicit evidence."""
    from s90_lanes.crossturn.controls import cancellation, correction
    from s90_lanes.crossturn.repairs import speech_edit

    by_ordinal = {order[_key(rows[index])]: _key(rows[index]) for index in positions}
    relative = {}
    named = set()
    for index in positions:
        row = rows[index]
        edit = speech_edit([row], 0)
        if edit:
            implicit = not edit.topic and edit.kind != "inline"
            if edit.topic:
                named.add(_key(row))
        else:
            strategy, _ = cancellation([row], 0)
            if strategy == "named":
                named.add(_key(row))
            implicit = strategy == "recent" or (strategy == "unbound" and correction(row["text"]) == "recent")
        if implicit:
            key = _key(row)
            relative[key] = by_ordinal.get(order[key] - 1)
    return relative, named


def _retired_replies(rows, revisions, denied=()):
    """Trace explicit replies without revoking the evidence for the edit itself."""
    retired = {origin for origin, _ in revisions}
    excluded = set(denied)
    for row in rows:
        if "reply_to" not in row:
            continue
        parent, key = tuple(row["reply_to"]), _key(row)
        if parent in excluded or (parent in retired and (parent, key) not in revisions):
            excluded.add(key)
    return excluded


def _positions(rows, speaker, now, revisions, order):
    """Keep a previously bound edit and its original together or use neither.

    Dropping just the original can redirect 'withdraw my previous sentence'
    onto an independent earlier message. Also remove dependent replies.
    """
    excluded = _retired_replies(rows, revisions)
    positions = tuple(i for i in association._authorized(rows, speaker, now=now)
                      if _key(rows[i]) not in excluded)
    relative, named = _controls(rows, positions, order)
    if not revisions and not relative:
        return positions, relative, named
    live = {_key(rows[index]) for index in positions}
    while True:
        before = len(live)
        for origin, control in revisions:
            if origin not in live or control not in live:
                live.discard(origin)
                live.discard(control)
        for index in positions:
            row = rows[index]
            key = _key(row)
            if index != len(rows) - 1 and key in relative and relative[key] not in live:
                live.discard(key)
            if "reply_to" in row and tuple(row["reply_to"]) not in live:
                live.discard(key)
        if len(live) == before:
            return tuple(index for index in positions if _key(rows[index]) in live), relative, named & live


def _edits(window, revisions, order, named, *, published=False, omitted=()):
    """Suspend whole-message consumers, without changing the audited event stream."""
    rows = window.active
    blocked = {origin for origin, _ in revisions}
    bound = {control for _, control in revisions}
    proposed = {}
    if window.authorized and window.healthy:
        for event in window.views["core"]["events"]:
            revision = event.get("revision_provenance")
            if (not isinstance(revision, dict) or not revision.get("span")
                    or revision.get("confirmed") is not True):
                continue
            origin = event["predicate"][0]
            control = revision["span"][0]
            if origin >= control:  # inline repair can contain a replacement
                continue
            if published and control != len(rows) - 1:
                # Only the appended version can supply a new confirmation.
                # The ordered prefix has already published its decisions.
                continue
            # An implicit previous turn can move across a filtered gap. It
            # cannot override an explicit host intent in this situation.
            explicit = "target" in revision
            contiguous = (order[_key(rows[control])] - order[_key(rows[origin])] == control - origin
                          and not any(origin < i < control for i in omitted))
            flag = "cancelled" if revision["type"] == "cancel" else "retracted"
            if event.get(flag) is True and (explicit or contiguous):
                key = _key(rows[origin])
                pair = key, _key(rows[control])
                if pair[1] in bound and pair not in revisions:
                    continue
                proposed.setdefault(pair[1], set()).add(key)
    # A first projection may include both a cancellation and a later
    # reply trying to edit another topic through the cancelled version.
    # Replay in journal order, independent of the decoder's event order.
    edits = []
    denied = set()
    for row in rows:
        key = _key(row)
        parent = tuple(row.get("reply_to", ()))
        if parent in denied or (parent in blocked and (parent, key) not in revisions):
            denied.add(key)
            continue
        for origin in sorted(proposed.get(key, ())):
            if origin not in denied:
                edits.append((origin, key))
                blocked.add(origin)
        if key in named and key not in bound and not proposed.get(key):
            denied.add(key)
    # A disappearing namesake cannot supply confirmation. Keep the original
    # intents intact and withhold the unresolved control and its reply branch.
    unresolved = frozenset(named - bound - {control for _, control in edits})
    # A control on a denied branch cannot regain access as a pending query.
    bindings = revisions.union(edits)
    excluded = _retired_replies(rows, bindings)
    unresolved -= excluded
    blocked.update(_retired_replies(rows, bindings, unresolved))
    suspended = frozenset(i for i, row in enumerate(rows) if _key(row) in blocked)
    return suspended, tuple(edits), unresolved


def _events(window, deadlines, pending, suspended):
    """Keep current events only. Old evidence may expire independently of the root."""
    if not window.healthy or not window.authorized:
        return []
    result = []
    for event in window.views["core"]["events"]:
        predicate = event["predicate"]
        if predicate[0] != len(window.active) - 1 or any(
                event.get(flag) for flag in ("cancelled", "revoked", "retracted")):
            continue
        arguments = event["arguments"]
        turns = {a["span"][0] for a in arguments} | {predicate[0]}
        if event.get("source_span"):
            turns.add(event["source_span"][0])
        if not turns.isdisjoint(suspended):
            continue
        item = dict(predicate=_span(window, predicate), factuality=event["factuality"],
                    status=event["status"], source=event["source"],
                    time=[_span(window, a["span"]) for a in arguments if a["role"] == "time"],
                    themes=[_span(window, a["span"]) for a in arguments if a["role"] == "theme"])
        result.append((item, min(deadlines[i] for i in turns), predicate in pending))
    return result


def _build(root, active, now, mode, budget, cancelled, revisions, order, require_reply_context=False):
    current = len(active) - 1
    rows = [dict(row, allow_context=False) if index != current and (
        _expiry(row) <= now or row.get("world", "conversation") != "conversation"
        or (row["id"], row["version"]) in cancelled
    ) else row for index, row in enumerate(active)]
    positions, relative, named = _positions(rows, root.speaker, now, revisions, order)
    world = rows[-1].get("world", "conversation")
    authorized = bool(positions and positions[-1] == current and world == "conversation")
    if not authorized:
        # Some ordinal dependencies have no confirmed semantic edge to
        # checkpoint. A durable writer can discover their loss here, once
        # the exact versions have been projected, before decoding a reply.
        if require_reply_context and "reply_to" in rows[-1]:
            return None
        positions = (current,)
    live = [rows[index] for index in positions]
    # An ordinal predecessor can be present without evidence for an edit.
    # Preserve that dependency for replies and expiry, but never let a wider
    # future projection turn a published no-match into an effective control.
    # Filtering only the revision ledger would still suppress PAS via Life.
    omitted = set()
    if require_reply_context:
        unbound = relative.keys() - {control for _, control in revisions}
        omitted = {i for i, row in enumerate(live[:-1]) if _key(row) in unbound or _denies_control(row)}
    projected = [dict(scope=root.scope, speaker=root.speaker, id=row["id"], version=1,
                      allow_context=i not in omitted, text=row["text"]) for i, row in enumerate(live)]
    snapshot = shadow.build_shadow(projected, scope=root.scope, self_speaker=root.speaker,
                                   mode=mode, budget_utf16=0)
    views = snapshot["consumer_views"]
    window = association._Window(live, views, root.speaker, budget, snapshot["healthy"],
                                 snapshot["selected"], snapshot["engine_version"], positions, authorized)
    suspended, confirmed, unresolved = _edits(window, revisions, order, named,
                                              published=require_reply_context, omitted=omitted)
    # Authorizing a control requires its bound original too. Replay this same
    # graph when callback references shorten the lifetime of individual versions.
    dependencies = {key: {origin} for key, origin in relative.items() if origin is not None}
    for origin, control in (*revisions, *confirmed):
        dependencies.setdefault(control, set()).add(origin)
    current_key = _key(live[-1])
    deadlines = _deadlines(live, {key: 0 for key in unresolved if key != current_key}, dependencies)
    until = {_key(row): deadline for row, deadline in zip(live, deadlines)}
    edits = tuple((origin, control, until[control]) for origin, control in confirmed)
    if current_key in relative and relative[current_key] not in until:
        # A withdrawal elsewhere may later make an old version visible
        # again. Do not let that change the meaning of a published edit.
        if require_reply_context:
            unresolved = unresolved | {current_key}
            suspended = suspended | {len(live) - 1}
        return _Round(root, window, deadlines, [], [], suspended, edits, dependencies, unresolved)
    events = _events(window, deadlines, snapshot["pco"]["pending"], suspended)
    hits = []
    if window.healthy and authorized and budget and len(live) - 1 not in suspended:
        hits = [hit for hit in association._bounded(window) if hit[1] not in suspended]
    return _Round(root, window, deadlines, events, hits, suspended, edits, dependencies, unresolved)


def _references(items, root):
    deadlines = {}
    for item in _records(items, 0, 50):
        if (item.keys() - {"scope", "speaker", "id", "version", "expires_at"}
                or item.get("scope") != root.scope or item.get("speaker") != root.speaker
                or type(item.get("version")) is not int or item["version"] < 1):
            raise ContractError("expected a scoped, versioned source reference only")
        key = shadow._identifier(item.get("id")), item["version"]
        deadlines[key] = min(deadlines.get(key, inf), _expiry(item))
    return deadlines


def _snapshot(state, now):
    root, window = state.root, state.window
    last = window.active[-1]
    current = window.positions[-1]
    fresh = now < state.deadlines[-1]
    authorized = window.authorized and fresh and (
        len(window.active) - 1 not in state.suspended or _key(last) in state.unresolved)
    sources = [None] * (current + 1)
    intents = []
    for index, (row, position, until) in enumerate(zip(window.active, window.positions, state.deadlines)):
        if position == current or fresh and now < until:
            sources[position] = association._source(row)
            if authorized and index not in state.suspended and row.get("long_term_intent"):
                intents.append(position)

    events, pending = [], []
    for item, until, uncertain in state.events:
        if now < until:
            events.append(item)
            if uncertain:
                pending.append(item["predicate"])
    edited = root.version > 1 or any(control == _key(last) and now < until
                                     for _, control, until in state.edits)
    priority = "correction" if edited else "pending" if pending else "current"
    context, links, used = [], [], 0
    for index, link, size, until in state.chosen:
        if fresh and now < until:
            context.append(dict(turn=window.positions[index], text=window.active[index]["text"]))
            links.append({k: _span(window, v) if k in ("now", "earlier", "now_action",
                                                       "earlier_action") else v
                          for k, v in link.items()})
            used += size
    return _freeze(dict(
        scope=root.scope, engine_version=window.engine, healthy=window.healthy,
        authorized=authorized,
        selected=window.selected, recall=state.phase if fresh else "expired",
        focus=dict(world=last.get("world", "conversation"), priority=priority,
                   expires_at=min(root.expires_at, state.deadlines[-1]), events=events),
        sources=sources, pco=dict(current_turn=current, speaker=root.speaker, pending=pending,
                                  intent_turns=intents),
        association=links,
        pas=dict(current=dict(speaker=root.speaker, text=last["text"]), context=context,
                 budget_utf16=window.budget, used_utf16=used),
    ))


class FocusSession:
    """Use one instance per (scope, speaker). Deadlines use the injected monotonic clock.

    A host may explicitly mark shared long_term_intent turns. These are versioned
    PCO pointers only, never inferred facts or extra text for PAS.
    """

    _published = False

    def __init__(self, *, scope, self_speaker, mode="baseline", budget_utf16=256, ttl=30,
                 clock=monotonic, checkpoint=_ABSENT, checkpoint_sha256=_ABSENT):
        self._scope = shadow._identifier(scope)
        self._speaker = shadow._identifier(self_speaker)
        if mode not in ("baseline", "candidate") or not _seconds(ttl):
            raise ContractError("invalid mode or focus lifetime")
        if type(budget_utf16) is not int or not 0 <= budget_utf16 <= 4096:
            raise ContractError("invalid context budget")
        self._mode, self._budget, self._ttl = mode, budget_utf16, ttl
        self._clock = clock
        self._last_time = 0
        self._lock = Lock()
        self._history = []
        self._cancelled = set()
        # One message may contain several propositions corrected separately.
        self._revisions = set()
        self._unresolved = set()
        self._building = False
        self._root = self._round = None
        self._restore = None
        if checkpoint is not _ABSENT or checkpoint_sha256 is not _ABSENT:
            self._restore = focus_checkpoint.load(checkpoint, checkpoint_sha256, self._scope, self._speaker,
                                                  published=self._published)
            self._last_time = self._restore.watermark

    def checkpoint(self):
        """Export restrictions only. Pin the latest digest with the host journal.

        Resume in the same monotonic time domain. A published prefix is never
        dispatched again, even when its callback was still pending at export.
        """
        with self._lock:
            now = self._now()
            if (not self._history or self._building or self._restore
                    or self._root is not None and self._round is None):
                raise ContractError("focus journal has not settled")
            return focus_checkpoint.dump(self._scope, self._speaker, now, self._history,
                                         self._cancelled, self._unresolved, self._revisions,
                                         published=self._published)

    def _now(self):
        now = _seconds(self._clock())
        if now < self._last_time:
            raise ContractError("clock moved backwards")
        self._last_time = now
        if self._root and now >= self._root.expires_at:
            self._root = self._round = None
        return now

    def _reservation_deadline(self, rows, active):
        """A disposable view can still carry the current text after context expiry."""
        return _deadlines(active)[-1]

    def _reserve(self, rows, history, now):
        """Under the session lock, accept only fully validated extensions."""
        if history[:len(self._history)] != self._history:
            raise ContractError("journal rollback or changed prefix")
        active = shadow._window(rows, self._scope, allow_control=True)
        if self._restore is not None:
            self._cancelled, self._unresolved, self._revisions = self._restore.bind(history, self._speaker)
            self._history = history[:self._restore.count]
            self._restore = None
        if history != self._history:
            self._history = history
            self._root = self._round = None
            self._building = False
            if active and active[-1]["speaker"] == self._speaker:
                deadline = self._reservation_deadline(rows, active)
                if deadline > now:
                    last = active[-1]
                    self._root = FocusRoot(self._scope, self._speaker, last["id"], last["version"],
                                           min(now + self._ttl, deadline))
        return active

    def _finish_build(self, root, messages, state=None):
        """Check the caller's journal even if the decoder failed before publication."""
        if self._root is not root:
            return False
        self._building = False
        try:
            rows, history = _journal(messages, self._scope)
            now = self._now()
            if history != self._history:
                # Pin an observed append immediately. Only an explicit begin on the
                # new prefix may decode it, with its original reservation deadline.
                self._reserve(rows, history, now)
        except Exception:
            # A changed prefix invalidates this build. Replaying the old prefix
            # must never reauthorize it, even when the caller fixes its buffer.
            self._root = self._round = None
            raise
        return self._root is root

    def begin(self, messages):
        """Reserve before decoding. Retry the latest journal after supersession.

        Duplicate delivery during a build returns None. Hosts should submit a new
        journal for each update. Local revalidation cannot observe edits reverted
        between snapshots or an update after publication.
        """
        with self._lock:
            rows, history = _journal(messages, self._scope)
            now = self._now()
            if history == self._history and (self._round or not self._root or self._building):
                return self._root if self._round else None
            active = self._reserve(rows, history, now)
            root = self._root
            if root is None:
                return None
            self._building = True
            cancelled = frozenset(self._cancelled | self._unresolved)
            revisions = frozenset(self._revisions)
        try:
            order = {_key(row): index for index, row in enumerate(rows)}
            state = _build(root, active, now, self._mode, self._budget, cancelled, revisions, order,
                           self._published)
        except Exception:
            with self._lock:
                self._finish_build(root, messages)
            raise
        with self._lock:
            if not self._finish_build(root, messages, state):
                return None
            if state is None:
                # Keep the exact denied reply version out of future windows,
                # even if its missing ancestor later re-enters the last 50.
                self._unresolved.add((root.id, root.version))
                self._root = None
                return None
            # Only a published root can affect subsequent windows. A failed or
            # superseded decode cannot retire an unrelated source in its place.
            for origin, control, until in state.edits:
                if self._last_time < until:
                    self._revisions.add((origin, control))
            if state.window.healthy and state.window.authorized and state.window.selected == "candidate":
                self._unresolved.update(state.unresolved)
            self._round = state
            return state.root

    def cancel(self, root):
        with self._lock:
            self._now()
            if root is None or root is not self._root:
                return False
            self._cancelled.add((root.id, root.version))
            self._root = self._round = None
            return True

    def claim_recall(self, root):
        """Grant at most one external lookup; no consumer callback runs inside this module."""
        with self._lock:
            now = self._now()
            state = self._round
            if (not state or root is not state.root or state.phase != "idle"
                    or now >= state.deadlines[-1]):
                return False
            hits = [hit for hit in state.hits if now < state.deadlines[hit[1]]]
            if not hits:
                return False
            possible = association._pack(state.window, hits, optimize=True)
            now = self._now()
            if (state is not self._round or now >= state.deadlines[-1]
                    or not any(now < state.deadlines[i] for _, i, _, _ in possible)):
                return False
            state.phase = "waiting"
            return True

    def merge(self, root, references):
        """Join one callback by source identity. Never parse a summary or issue a child query."""
        with self._lock:
            now = self._now()
            state = self._round
            if (not state or root is not state.root or state.phase != "waiting"
                    or now >= state.deadlines[-1]):
                return False
            deadlines = _references(references, root)
            state.phase = "merging"
        # Packing is pure. Cancellation or a newer journal can supersede it.
        try:
            inherited = _deadlines(state.window.active, deadlines, state.dependencies)
            # The association consumes both the recalled version and the query.
            # Callback restrictions never mutate the journal's own permissions.
            valid = [min(until, inherited[-1]) if _key(row) in deadlines else -inf
                     for row, until in zip(state.window.active, inherited)]
            hits = [hit for hit in state.hits if now < valid[hit[1]]]
            chosen = association._pack(state.window, hits, optimize=True)
        except Exception:
            with self._lock:
                state.phase = "done"
            raise
        with self._lock:
            state.phase = "done"
            now = self._now()
            if state is not self._round or now >= state.deadlines[-1]:
                return False
            if _references(references, root) != deadlines:
                raise ContractError("source references changed during merge")
            state.chosen = tuple((i, link, size, valid[i]) for _, i, link, size in chosen
                                 if now < valid[i])
            return bool(state.chosen)

    def snapshot(self, root):
        """Read again at PAS assembly time. Earlier snapshots are not send permits."""
        with self._lock:
            now = self._now()
            state = self._round
            if not state or root is not state.root:
                return None
            deadlines = (*state.deadlines, *(item[3] for item in state.chosen))
            while True:
                view = _snapshot(state, now)
                end = self._now()
                if state is not self._round:
                    return None
                if not any(now < deadline <= end for deadline in deadlines):
                    return view
                now = end
