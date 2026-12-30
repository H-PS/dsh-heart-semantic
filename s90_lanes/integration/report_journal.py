"""Bounded, version-local report restrictions for a single speaker.

No body or source identity inferred from text survives observation. The host
owns the immutable prefix, including original order, versions and grants.
"""
from copy import deepcopy
from math import inf
from threading import Lock

from s90_integrated.schema import ContractError, utf16_length, utf16_offsets

from . import association, attribution38, discourse90, report_scope, shadow


POLICY_VERSIONS = {"off": 4, "local": 5, "journal": 6, "passage": 7, "evidence": 8,
                   "qualified": 9, "clausal": 10}
REVISION_VERSION = 13
PROVENANCE_VERSION = 14


def _policy(value):
    if type(value) is not str or value not in POLICY_VERSIONS:
        raise ContractError("unknown journal modality policy")
    return value


def _version(policy, ancestor_policy):
    """Bind the same consumer revision in the output and host-pinned context."""
    return {"off": POLICY_VERSIONS[policy], "verified": 11, "guarded": 12,
            "revision": REVISION_VERSION, "provenance": PROVENANCE_VERSION}[ancestor_policy]


def _closes_inherited(text, expected):
    """Distinguish a pop of the prior stack from a new, self-contained pair."""
    local = []
    for char in text:
        if not local and char == expected:
            return True
        if local and local[-1] == char:
            local.pop()
        elif char in attribution38._PAIRS:
            local.append(attribution38._PAIRS[char])
    return False


def _backward_caption(text, cues):
    """Find a credit whose scope reaches the preceding delivery.

    A local sentence consumes a singular credit. An aggregate can continue
    across the message boundary only inside the same opening passage. Quotes,
    headings, other credits and speaker changes start separate scopes.
    """
    prose = False
    for cue in cues:
        if cue.kind == "text":
            prose = prose or any(c.isalnum() for c in text[cue.start:cue.end])
        elif cue.kind == "blank" and not prose:
            continue
        elif cue.kind in ("all", "many") or (cue.kind == "last" and not prose):
            return cue
        else:
            break
    return None


class ReportBook:
    """Coordinates index unique original deliveries, never positions in a new window."""

    def __init__(self, *, cross_modal=False, passage=False, qualified=False, clausal=False, provenance=False):
        self._provenance = provenance
        self._clausal = clausal
        self._qualified = qualified or clausal
        self._passage = passage or self._qualified
        self._cross_modal = cross_modal or self._passage
        self._pending_modal = None
        self._size = 0
        self._targets = {}
        self._tails = {}
        self._forward = report_scope.Forward()
        self._edges = []
        self._gap = None
        self._closures = {}
        self.valid_until = inf

    @classmethod
    def for_policy(cls, policy, *, provenance=False):
        return cls(cross_modal=_policy(policy) == "journal", passage=policy in ("passage", "evidence"),
                   qualified=policy == "qualified", clausal=policy == "clausal", provenance=provenance)

    def _recheck_closures(self, journal, now):
        """A closing delimiter permits future live speech only while supported.

        Check metadata even outside the decoder horizon. Redelivered old
        versions cannot supersede a newer edit. An expired or withdrawn
        ancestor invalidates a reply just as it does inside the live window.
        """
        if not self._closures:
            return
        latest = {}
        for row in journal:
            key = row["id"]
            latest[key] = max(latest.get(key, 0), row["version"])
        deadlines = {}
        for row in journal:
            key = row["id"], row["version"]
            if latest[key[0]] != key[1] or row.get("withdrawn"):
                continue
            deadline = row.get("expires_at", inf)
            if "reply_to" in row:
                deadline = min(deadline, deadlines.get(tuple(row["reply_to"]), 0))
            deadlines[key] = deadline
        if now is None:
            now = association.monotonic()
        self.valid_until = inf
        for key, i in self._closures.items():
            if self._gap is not None and i >= self._gap:
                break
            deadline = deadlines.get(key, 0)
            if deadline <= now:
                self._gap = i
                break
            self.valid_until = min(self.valid_until, deadline)

    def _credit(self, i, row, *, kind=None, origin=None):
        """An unknown successor could be an aggregate or a targeted credit."""
        explicit = "reply_to" in row
        target = self._targets.get(tuple(row["reply_to"])) if explicit else i - 1
        while target in self._tails:
            sentence, passage, end, extend = self._tails[target]
            start = sentence if kind == "last" else passage
            if start is None:
                break
            self._edges.append(dict(reason="caption_" + (kind or "unavailable"), origin=origin,
                                    content=(target, start, end)))
            if explicit or kind == "last" or not extend:
                break
            target -= 1

    def _modal_credit(self, i, row, origin):
        # Never replace a missing reply target with a nearby visible message.
        target = self._targets.get(tuple(row["reply_to"])) if "reply_to" in row else i - 1
        if target in self._tails:
            start, _, end, _ = self._tails[target]
            if start is not None:
                self._edges.append(dict(reason="modal_backward" if origin else "prior_restriction",
                                        origin=origin, content=(target, start, end)))

    def _evaluation(self, text):
        from . import modal_journal

        return modal_journal.evaluation(text, passage=self._passage, qualified=self._qualified,
                                        clausal=self._clausal)

    def _observe_modal(self, i, row, text, cues, offsets, edge, caption):
        from . import modal_journal

        pending, self._pending_modal = self._pending_modal, None
        if pending and not (edge or caption):
            key, origin, reason = pending
            if (origin[0] == i - 1 and key[0] != row["id"]
                    and ("reply_to" not in row or tuple(row["reply_to"]) == key)):
                span = modal_journal.complement(text, cues, passage=self._passage)
                if span:
                    self._edges.append(dict(reason=reason, origin=origin,
                                            content=(i, offsets[span[0]], offsets[span[1]])))
        closing = None if edge or caption else self._evaluation(text)
        if closing:
            self._modal_credit(i, row, (i, offsets[closing.start()], offsets[closing.end()]))
        after = offsets.index(edge["content"][2]) if edge else 0
        reading = modal_journal.forward_scope(text, cues, after=after, passage=self._passage,
                                             qualified=self._qualified, clausal=self._clausal)
        if reading:
            opening, reason, left, right = reading
            key = (row["id"], row["version"])
            origin = (i, offsets[opening.start()], offsets[opening.end()])
            if self._clausal and reason == "modal_owner_unknown":
                # The introduction can itself contain a first-person event.
                # Restrict it immediately, even if no complement ever arrives.
                self._edges.append(dict(reason="modal_owner_clause", origin=origin,
                                        content=(i, offsets[left], offsets[right])))
            self._pending_modal = key, origin, reason

    def _observe(self, i, row, active):
        if active is None:
            # Only delivery metadata is available. It cannot identify the
            # sender of any quotation or certify that no quote was opened.
            self._credit(i, row)
            if self._gap is None:
                self._gap = i
            return
        text = active["text"]
        cues = list(attribution38._cues(text, True, True, True))
        refined = discourse90.refine(text, cues) if self._provenance else cues
        caption = _backward_caption(text, cues)
        credit = caption or (_backward_caption(text, refined) if self._provenance else None)
        if self._gap is not None:
            # A visible explicit credit can still reach back across a gap.
            if credit:
                self._credit(i, row)
            if self._cross_modal and "reply_to" in row and self._evaluation(text):
                self._modal_credit(i, row, None)
            return
        offsets = utf16_offsets(text)
        if self._forward.closing and _closes_inherited(text, self._forward.closing[-1]):
            self._closures[row["id"], row["version"]] = i
        edge = self._forward.advance(i, text, offsets, adjacent=i - 1 in self._tails)
        if self._provenance:
            if not self._forward.closing and not edge:
                final = next((cue for cue in reversed(refined) if cue.kind != "blank"), None)
                if final and final.kind == "head":
                    self._forward.heading = [i, offsets[final.start], offsets[final.end]]
            self._edges.extend(discourse90.local_edges(i, text, offsets, refined))
        if edge:
            self._edges.append(edge)
        elif credit:
            self._credit(i, row, kind=credit.kind, origin=(i, offsets[credit.start], offsets[credit.end]))
        if self._cross_modal:
            self._observe_modal(i, row, text, cues, offsets, edge, caption)
        if len(self._forward.closing) > 64:
            # Cap cross-call state. Overflow cannot be interpreted as closure.
            self._gap = i
            self._forward = report_scope.Forward()
        last, block, extend = report_scope._tail(text, cues)
        self._tails[i] = (None if last is None else offsets[last],
                          None if block is None else offsets[block], offsets[-1],
                          extend and not edge and "reply_to" not in row)
        self._targets[row["id"], row["version"]] = i

    def _pin_revisions(self, i, row, active, events):
        """Keep a veto at the original predicate when its edit later disappears.

        The scoped decoder validated both UTF-16 spans and any explicit target.
        Its turn numbers omit hidden versions. Bind a relative edit only if
        this omission did not change the distance in the original journal.
        Never reinterpret an old edit because a later subject disappeared.
        """
        if self._gap is not None or not row.get("allow_context"):
            return
        if any(edge["content"][0] == i for edge in self._edges):
            return  # A suspended delivery cannot supply a new edit.
        current = len(active) - 1
        for event in events:
            revision = event.get("revision_provenance")
            if not revision or revision.get("confirmed") is not True:
                continue
            action = revision.get("type")
            flag = {"cancel": "cancelled", "correction": "retracted"}.get(action)
            if flag is None or event.get(flag) is not True or not revision.get("span"):
                continue
            control, left, right = revision["span"]
            turn, start, end = event["predicate"]
            if control != current or turn >= current:
                continue
            source = active[turn]
            key = source["id"], source["version"]
            prior = self._targets.get(key)
            if prior is None or "reply_to" in row and tuple(row["reply_to"]) != key:
                continue
            if "target" not in revision and i - prior != current - turn:
                continue
            if attribution38.in_report(revision["span"], {current: attribution38.report_ranges(row["text"])}):
                continue
            self._edges.append(dict(reason="semantic_" + action, origin=(i, left, right),
                                    content=(prior, start, end)))

    def project(self, journal, active, speaker, *, now=None, revisions=()):
        """Consume new versions once. Emit spans only for presently visible versions."""
        self._recheck_closures(journal, now)
        visible = {(r["id"], r["version"]): i for i, r in enumerate(active)}
        seen = set()
        positions = {}
        for row in journal:
            key = row["id"], row["version"]
            if key in seen or row.get("withdrawn"):
                continue
            i = len(seen)
            seen.add(key)
            if row["speaker"] != speaker:
                continue
            position = visible.get(key)
            if position is not None:
                positions[i] = position
            if i >= self._size:
                self._observe(i, row, active[position] if position is not None else None)
                if revisions and position == len(active) - 1:
                    self._pin_revisions(i, row, active, revisions)
        self._size = len(seen)
        for edge in self._edges:
            target, start, end = edge["content"]
            if target not in positions:
                continue
            origin, reason = edge["origin"], edge["reason"]
            if origin is not None:
                if origin[0] in positions:
                    origin = [positions[origin[0]], *origin[1:]]
                else:
                    # No stale source coordinates or attribution can be exposed.
                    origin, reason = None, "prior_restriction"
            yield dict(reason=reason, origin=origin, content=[positions[target], start, end])
        if self._gap is not None:
            for i, position in positions.items():
                if i >= self._gap:
                    yield dict(reason="continuity_unknown", origin=None,
                               content=[position, 0, utf16_length(active[position]["text"])])


class ReportSession:
    """Observe live versions in order, even peers and withdrawals.

    Resume only from a host-pinned checkpoint and the exact journal prefix.
    Without a checkpoint, views56.build_journal suspends unobserved continuations.
    Never reconstruct restrictions by playing invalidated text as live.
    With modal_policy="clausal", ancestor_policy="verified" permits complete,
    personally witnessed replies through safe ancestors without a theme.
    This affects association materials only, including the PAS excerpt.
    "guarded" additionally requires verified ancestry for personal evidence,
    Life and emotional self-reports. Neutral replies only relay an existing
    witness. "revision" also retains confirmed inter-message edit restrictions
    on the particular version and predicate, including after controller loss.
    "provenance" additionally resolves relayed passages and anaphoric edits.
    The diagnostic event stream is unchanged.
    """

    def __init__(self, *, scope, self_speaker, budget_utf16=256, modal_policy="off",
                 ancestor_policy="off"):
        self._scope = shadow._identifier(scope)
        self._speaker = shadow._identifier(self_speaker)
        if type(budget_utf16) is not int or not 0 <= budget_utf16 <= 4096:
            raise ContractError("invalid context budget")
        self._budget = budget_utf16
        self._modal_policy = _policy(modal_policy)
        if (type(ancestor_policy) is not str or ancestor_policy not in ("off", "verified", "guarded", "revision", "provenance")
                or ancestor_policy != "off" and modal_policy != "clausal"):
            raise ContractError("verified reply ancestors require the clausal journal")
        self._ancestor_policy = ancestor_policy
        self._book = ReportBook.for_policy(modal_policy, provenance=ancestor_policy == "provenance")
        self._history = []
        self._observed = []
        self._lock = Lock()
        self._watermark = 0

    def _now(self):
        from .focus import _seconds

        now = _seconds(association.monotonic())
        if now < self._watermark:
            raise ContractError("report journal clock moved backwards")
        self._watermark = now
        return now

    def _context(self):
        version = _version(self._modal_policy, self._ancestor_policy)
        return self._scope, self._speaker, self._budget, self._modal_policy, version

    def checkpoint(self):
        """Export only committed restrictions. Pin the latest digest separately at the host."""
        from . import report_checkpoint

        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize report journal operations")
        try:
            if not self._history or self._history != self._observed:
                raise ContractError("incomplete report journal prefix")
            return report_checkpoint.dump(self._book, self._history, self._context(), self._now())
        finally:
            self._lock.release()

    @classmethod
    def restore(cls, messages, *, checkpoint, expected_sha256, scope, self_speaker,
                budget_utf16=256, modal_policy="off", ancestor_policy="off"):
        """Resume in the same monotonic time domain. No decoding, dispatch or implicit fallback."""
        from . import report_checkpoint

        try:
            session = cls(scope=scope, self_speaker=self_speaker, budget_utf16=budget_utf16,
                          modal_policy=modal_policy, ancestor_policy=ancestor_policy)
            now = session._now()
            rows, signatures, _ = session._validate_messages(messages)
            report_checkpoint.load(session._book, rows, signatures, session._context(), now,
                                   checkpoint, expected_sha256)
        except UnicodeError as exc:
            raise ContractError("invalid conversation identity") from exc
        session._history = session._observed = signatures
        return session

    def _validate_messages(self, messages):
        from . import focus

        rows, signatures = focus._journal(messages, self._scope)
        live = shadow._window(rows, self._scope, allow_control=True)
        return rows, signatures, live

    def _retain_prefix(self, messages):
        """Find the longest valid prefix under bounded replay with controls allowed."""
        if not isinstance(messages, list):
            return
        records = messages[:256]
        low, high = 0, len(records) + 1
        while high - low > 1:
            mid = (low + high) // 2
            try:
                _, verified, _ = self._validate_messages(records[:mid])
            except (ContractError, UnicodeError):
                high = mid
            else:
                low = mid
                if verified[:len(self._observed)] == self._observed:
                    self._observed = verified

    def _observe(self, messages, *, starting=False):
        """Pin the verified prefix independently of projection or Life delivery."""
        try:
            rows, signatures, live = self._validate_messages(messages)
        except (ContractError, UnicodeError) as error:
            self._retain_prefix(messages)
            if isinstance(error, UnicodeError):
                raise ContractError("invalid conversation identity") from error
            raise
        if signatures[:len(self._observed)] != self._observed:
            raise ContractError("missing or changed conversation prefix")
        new = len(signatures) - len(self._observed)
        if new > 1:
            if self._observed or not starting:
                self._observed = signatures
            raise ContractError("retry the complete journal after a delivery gap")
        self._observed = signatures
        return rows, signatures, live

    def _reserve(self, rows, signatures):
        """Commit the observed prefix before decoding, with metadata-only vetoes."""
        pending = deepcopy(self._book)
        # Reserve before invoking the host clock. Live projections check all
        # deadlines again with the current sample, including retired parents.
        list(pending.project(rows, (), self._speaker, now=self._watermark))
        self._history, self._book = signatures, pending

    def begin(self, messages, *, compare=False):
        """Submit one new version or a redelivery. Controls return None."""
        return self._begin(messages, compare=compare)

    def _begin(self, messages, *, compare=False, pool=False, on_deadline=None):
        from . import views56

        if type(compare) is not bool:
            raise ContractError("expected a boolean comparison flag")
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize report journal operations")
        try:
            rows, signatures, live = self._observe(messages, starting=True)
            if len(signatures) > len(self._history) + 1:
                self._reserve(rows[:-1], signatures[:-1])
            current = rows[-1]
            book = self._book
            self._reserve(rows, signatures)
            out = None
            try:
                self._now()
                if live and current["speaker"] == self._speaker:
                    out = views56._assemble(rows, self._scope, self._speaker, self._budget,
                                            backward=True, compare=compare, book=book,
                                            modal_policy=self._modal_policy, clock=self._now,
                                            ancestor_policy=self._ancestor_policy, pool=pool,
                                            on_deadline=on_deadline)
            finally:
                latest, observed, _ = self._observe(messages)
                if observed != signatures:
                    self._reserve(latest, observed)
                    raise ContractError("report journal changed during observation")
            if out and out["authorized"] and out["healthy"] and current.get("allow_context"):
                self._book = book
            return out
        finally:
            self._lock.release()
