"""Opt-in, per-delivery index for reviewed feedback. Never persist this index."""
from s90_lanes.evolution_feedback import FeedbackEvolution, _supports
from s90_lanes.feedback import _Replay
from s90_lanes.integration.views import _freeze
from s90_lanes.personality_evolution import _digest


def _observations(rows, binding, seen, previous, now):
    """Intermediate observations only, after complete R54 validation.

    Each wording claim names an earlier display and a direct reply. A revision,
    invalidation, undo or expiry closes its visibility permanently. Conflicting
    corrections are still objections, so they need no second dispute filter.
    """
    messages = _Replay(binding, None)
    invalid_targets = set()
    claims = {}
    for row in rows:
        action = row["action"]
        seq = row["seq"]
        stamp = max(previous, row["at_utc"])
        if seq == len(rows) and stamp == now:
            break  # The fully checked endpoint handles this observation.
        if action in ("message", "withdraw"):
            messages._message(row)
        elif action == "invalidate":
            # A receipt chain is unique per target, including reconciliations.
            invalid_targets.add(rows[row["receipt"] - 1]["target"])
        elif action == "undo":
            claims.pop(row["claim"], None)
        elif action == "feedback":
            label = rows[row["display"] - 1]
            if row["about"] == "wording" and "trait" in label:
                axis = label["trait"]
                span = row["start"], row["end"]
                bounds = label["left"], label["right"]
                if row["assessment"] != "approve":
                    if span[0] < bounds[1] and bounds[0] < span[1]:
                        claims[seq] = row, axis, None
                elif span == bounds:
                    source = rows[row["source"] - 1]
                    branch = [source]
                    while "reply" in branch[-1]:
                        branch.append(rows[branch[-1]["reply"] - 1])
                    identity = _digest([label, row, branch])
                    evidence = dict(
                        id="entry:"+identity, source_id="claim:"+identity, source_kind="feedback",
                        scope=binding["scope"], actor=binding["agent"], audience=binding["audience"],
                        context=label["occasion"], trait=axis, value=label["value"], status="confirmed",
                        at_utc=source["at_utc"],
                        expires_utc=min(row["expires_utc"], *(m["expires_utc"] for m in branch)))
                    claims[seq] = row, axis, (branch[-1]["seq"], evidence)
        else:
            continue
        if seq <= seen:
            continue
        groups, blocked = {}, set()
        for key, (claim, axis, support) in tuple(claims.items()):
            if (claim["target"] in invalid_targets or stamp >= claim["expires_utc"]
                    or not messages._live_branch(claim["source"], stamp)):
                del claims[key]
            elif support is None:
                blocked.add(axis)
            else:
                groups.setdefault(axis, []).append(support)
        yield groups, blocked, stamp


class IndexedFeedbackEvolution(FeedbackEvolution):
    """Same private, single-writer contract and review ledger as FeedbackEvolution."""

    def project(self, records, *, through, now_utc, command=None):
        with self._lock:
            rows, current = self._prefix.read(
                records, through=through, now_utc=now_utc,
                replay=lambda rows: (rows, _supports(rows, self._binding, now_utc)))
            if through > self._seen:
                for groups, blocked, stamp in _observations(
                        rows, self._binding, self._seen, self._at, now_utc):
                    self._sync(groups, blocked, stamp)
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
