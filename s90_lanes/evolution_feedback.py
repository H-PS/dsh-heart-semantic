"""Opt-in evolution from a host-annotated, private FeedbackSession stream.

The trusted host binds a displayed UTF-16 interval to one occasion and trait
before collecting feedback, authenticates commands and supplies the latest
complete log each time. This single-writer projection is local and volatile.
"""
from itertools import combinations
from threading import Lock

from s90_integrated.schema import validate_span
from s90_lanes.attested_prefix import AttestedPrefix
from s90_lanes.feedback import FeedbackSession
from s90_lanes.integration.views import _freeze
from s90_lanes.personality_evolution import (
    PersonalityEvolution, _MIN_SPAN, _TRAITS, _digest, _id, _require,
)

_MARKS = {"occasion", "trait", "value", "left", "right"}
_COMMANDS = {
    "review": {"proposal", "decision"}, "publish": {"proposal"},
    "rollback": {"edition"}, "reconsider": {"proposal"},
}


def _supports(rows, binding, now):
    plain, labels = [], {}
    for i, row in enumerate(rows, 1):
        if _MARKS.intersection(row):
            _require(_MARKS <= row.keys() and (row.get("action") == "displayed" or
                     (row.get("action") == "reconcile" and row.get("resolved") == "displayed")),
                     "annotation requires an exact display")
            _id(row["occasion"])
            trait = _id(row["trait"])
            _require(trait in _TRAITS and _id(row["value"]) in _TRAITS[trait]
                     and type(row["left"]) is int and type(row["right"]) is int,
                     "invalid expression annotation")
            labels[i] = row
        plain.append({k: v for k, v in row.items() if k not in _MARKS})
    view = FeedbackSession(**binding).project(plain, through=len(rows), now_utc=now)
    for label in labels.values():
        target = plain[label["target"]-1]
        validate_span([0, label["left"], label["right"]], [target])

    blocked, groups = set(), {}
    for claim in [*view["disputed"], *(item["claim"] for item in view["feedback"])]:
        row = rows[claim-1]
        label = labels.get(row["display"])
        if not label or row["about"] != "wording":
            continue
        span = row["start"], row["end"]
        bounds = label["left"], label["right"]
        axis = label["trait"]
        if row["assessment"] != "approve":
            if span[0] < bounds[1] and bounds[0] < span[1]:
                blocked.add(axis)
            continue
        if span != bounds:
            continue
        # The source and its entire ancestry must still be visible. Use the
        # original comment time, never the later feedback registration time.
        source = rows[row["source"]-1]
        branch = [source]
        while "reply" in branch[-1]:
            branch.append(rows[branch[-1]["reply"]-1])
        root = branch[-1]["seq"]
        end = min(row["expires_utc"], *(m["expires_utc"] for m in branch))
        identity = _digest([label, row, branch])
        evidence = dict(id="entry:"+identity, source_id="claim:"+identity, source_kind="feedback",
                        scope=binding["scope"], actor=binding["agent"], audience=binding["audience"],
                        context=label["occasion"], trait=axis, value=label["value"], status="confirmed",
                        at_utc=source["at_utc"], expires_utc=end)
        groups.setdefault(axis, []).append((root, evidence))
    return groups, blocked


def _independent(group):
    return any(first != second and a["context"] != b["context"]
               and abs(a["at_utc"] - b["at_utc"]) >= _MIN_SPAN
               for (first, a), (second, b) in combinations(group, 2))


class _ReviewedBook(PersonalityEvolution):
    # An active objection interrupts even a previously approved nomination.
    # Use the original supersession and reconsideration path. Never export
    # this private book without its annotated feedback journal.
    objections = frozenset()

    def _candidate(self, trait, history, now):
        if trait in self.objections:
            return None
        return super()._candidate(trait, history, now)


class FeedbackEvolution:
    """One authenticated stream. Never export raw feedback or a mutable ledger."""

    def __init__(self, *, stream, scope, agent, audience, reviewer, initial_traits):
        self._binding = dict(stream=stream, scope=scope, agent=agent, audience=audience)
        FeedbackSession(**self._binding)
        self._book = _ReviewedBook(scope=scope, actor=agent, audience=audience,
                                   reviewer=reviewer, initial_traits=initial_traits)
        self._reviewer = reviewer
        self._prefix = AttestedPrefix()
        self._lock = Lock()
        self._accepted = set()
        self._seen = self._at = 0

    def _apply(self, cmd, permitted, now):
        _require(type(cmd) is dict and all(type(k) is str for k in cmd), "invalid evolution command")
        cmd = cmd.copy()
        name = _id(cmd.get("action"))
        _require(name in _COMMANDS and set(cmd) == _COMMANDS[name] | {"action", "reviewer"}
                 and _id(cmd["reviewer"]) == self._reviewer, "invalid command or reviewer")
        if name == "rollback":
            self._book.rollback(cmd["edition"], reviewer=self._reviewer, at_utc=now)
            return
        key = _id(cmd["proposal"])
        _require(key in permitted, "missing independent support")
        if name == "publish":
            self._book.publish(key, at_utc=now)
        elif name == "review":
            self._book.review(key, reviewer=self._reviewer, decision=cmd["decision"], at_utc=now)
        else:
            self._book.reconsider(key, reviewer=self._reviewer, at_utc=now)

    def _sync(self, groups, blocked, now_utc):
        live = {e["source_id"] for group in groups.values() for _, e in group}
        for missing in sorted(self._accepted - live):
            self._book.withdraw(missing, reviewer=self._reviewer, at_utc=now_utc)
        self._accepted.intersection_update(live)
        self._book.objections = blocked
        eligible = {}
        for axis, group in sorted(groups.items()):
            # Match the original ledger's per-axis cutoff after either
            # manual or inherited rollback. Old rows stay in the host log.
            cutoff = self._book._rolled_back_at.get(axis, -1)
            group = [(root, row) for root, row in group if row["at_utc"] > cutoff]
            if not _independent(group):
                continue
            support = [e for _, e in group]
            self._book.propose(support, audience=self._binding["audience"], now_utc=now_utc)
            sources = {e["source_id"] for e in support}
            self._accepted.update(sources)
            if axis not in blocked and len({e["value"] for e in support}) == 1:
                eligible[axis] = sources

        return eligible

    def project(self, records, *, through, now_utc, command=None):
        """Refresh first, then optionally perform a separately authenticated action."""
        with self._lock:
            rows, current = self._prefix.read(
                records, through=through, now_utc=now_utc,
                replay=lambda rows: (rows, _supports(rows, self._binding, now_utc)))
            # Validate the complete delivery before an intermediate observation
            # can affect state. Do not miss an intervening objection and undo.
            for i in range(self._seen, through):
                entry = rows[i]
                if entry["action"] not in ("feedback", "undo", "invalidate", "withdraw", "message"):
                    continue
                stamp = max(self._at, entry["at_utc"])
                if i+1 == through and stamp == now_utc:
                    break
                self._sync(*_supports(rows[:i+1], self._binding, stamp), stamp)
            eligible = self._sync(*current, now_utc)
            self._seen, self._at = through, now_utc

            def permitted(snapshot):
                return {p["id"] for p in snapshot["proposals"]
                        if set(p["sources"]) == eligible.get(p["trait"])}

            state = self._book.snapshot(now_utc=now_utc)
            if command is not None:
                self._apply(command, permitted(state), now_utc)
                state = self._book.snapshot()
            keys = permitted(state)
            pending = [p for p in state["proposals"] if p["id"] in keys and p["status"] == "pending_review"]
            return _freeze(dict(schema="heart.evolution.feedback.v1", through=through,
                                current=state["current"], pending=pending,
                                timeline=self._book.timeline(now_utc=now_utc)))
