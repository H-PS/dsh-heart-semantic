"""One in-process Life and report journal per (scope, speaker, agent).

A result means selected for the local PAS rehearsal, never sent or persisted.
The owner must serialize deliveries and supply the complete verified journals.
"""
from hashlib import sha256
from json import dumps
from threading import Lock

from s90_integrated.schema import ContractError
from s90_lanes.integration import views56
from .api import _assemble, _key, _replay, _text, _timeline, _timestamp, _zone


def _digest(values):
    return sha256(dumps(values, sort_keys=True, allow_nan=False).encode()).digest()


def _material(observation):
    return _digest([_key(observation[k]) for k in ("life", "mood")])


class LivingSession:
    """Read-only PAS rehearsal with monotonic observations and no replay of a published turn.

    Start at the first delivery. Include peer messages and withdrawals. At most
    one new message version and any number of Life updates per call. A Life-only
    update retires earlier evidence but cannot initiate a conversation. On a
    rejected batch retry the full verified prefix. Skipped versions contribute
    restrictions only, never a delayed reply.

    For a clausal journal, ancestor_policy="guarded" applies the same reply
    checks to personal evidence, Life, self-reports and context as ReportSession.
    Assistant Life receipts have a separate source and never attest to a reply.
    """

    def __init__(self, *, scope, self_speaker, agent, zone, budget_utf16=256, modal_policy="off",
                 ancestor_policy="off"):
        self._scope, self._speaker, self._agent = map(_text, (scope, self_speaker, agent))
        if self_speaker == agent:
            raise ContractError("cannot share the agent and speaker identity")
        self._zone = _zone(zone)
        self._reports = views56.ReportSession(
            scope=scope, self_speaker=self_speaker, budget_utf16=budget_utf16,
            modal_policy=modal_policy, ancestor_policy=ancestor_policy)
        self._lock = Lock()
        self._activities = ()
        self._used = set()
        self._published = self._now = 0

    def _observe_life(self, activities, now):
        # Commit only a contiguous extension of the known prefix, even if a
        # later receipt fails. A damaged suffix cannot undo a valid withdrawal.
        accepted = []

        def accept(row):
            index = len(accepted)
            # Receipt equality in _replay treats equal JSON numbers alike.
            # Don't let a change of representation hide a later revocation.
            if "impact" in row:
                row = dict(row, impact=float(row["impact"]) or 0.0)
            signature = _digest(row)
            if index < len(self._activities) and signature != self._activities[index]:
                raise ContractError("missing or changed Life journal prefix")
            accepted.append(signature)

        try:
            replay = _replay(activities, self._scope, self._agent, self._speaker, now,
                             on_accept=accept)
        finally:
            if len(accepted) > len(self._activities):
                self._activities = tuple(accepted)
        if len(accepted) < len(self._activities):
            raise ContractError("missing or changed Life journal prefix")
        return replay

    def _advance(self, now_utc):
        now = _timestamp(now_utc)
        if now < self._now:
            raise ContractError("Life clock moved backwards")
        self._now = now

    def timeline(self, *, activities, now_utc):
        """Read private version references from the same complete, pinned Life prefix.

        Only a fresh, uniquely latest completion can be current. Started and
        paused are last reported phases. Planned means due without confirmation,
        scheduled means future. None of these buckets grants a PAS publication.
        """
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize living journal operations")
        try:
            try:
                self._advance(now_utc)
            finally:
                entries, observation = self._observe_life(activities, self._now)
            prefix = self._activities
            try:
                return _timeline(entries, observation, self._now, self._zone)
            finally:
                self._observe_life(activities, self._now)
                if self._activities != prefix:
                    raise ContractError("Life journal changed during timeline read")
        finally:
            self._lock.release()

    def _observe_control(self, messages, activities, now_utc):
        """Retain withdrawals even when the host hasn't supplied a usable decision."""
        try:
            try:
                self._advance(now_utc)
            finally:
                self._observe_life(activities, self._now)
        finally:
            if messages or self._reports._observed:
                rows, signatures, live = self._reports._observe(messages)
                # A new audience turn awaits its own decision. Only a control
                # or peer update can be committed without assembling a reply.
                if len(signatures) > self._published and (not live or rows[-1]["speaker"] != self._speaker):
                    self._reports._reserve(rows, signatures)
                    self._published = len(signatures)

    def _checkpoint(self):
        """Called only by the enclosing, serialized shadow session."""
        if (len(self._reports._history) != self._published
                or len(self._reports._observed) != self._published):
            raise ContractError("uncommitted report delivery")
        report = self._reports.checkpoint().decode() if self._published else None
        return dict(report=report, published=self._published,
                    receipts=_digest([item.hex() for item in self._activities]).hex(),
                    used=sorted(item.hex() for item in self._used))

    def _resume(self, state, *, messages, activities, now, budget_utf16):
        """Rebind an already pinned projection on a fresh instance, without decoding."""
        if (type(state) is not dict or state.keys() != {"report", "published", "receipts", "used"}
                or type(state["published"]) is not int or type(messages) is not list):
            raise ContractError("invalid living checkpoint")
        count = state["published"]
        if count:
            if type(state["report"]) is not str:
                raise ContractError("missing report checkpoint")
            raw = state["report"].encode()
            self._reports = views56.ReportSession.restore(
                messages, checkpoint=raw, expected_sha256=sha256(raw).hexdigest(),
                scope=self._scope, self_speaker=self._speaker, budget_utf16=budget_utf16,
                modal_policy="clausal", ancestor_policy="provenance")
            if len(self._reports._history) != count:
                raise ContractError("wrong published turn count")
        elif messages or state["report"] is not None:
            raise ContractError("unexpected report history")
        self._observe_life(activities, now)
        if _digest([item.hex() for item in self._activities]).hex() != state["receipts"]:
            raise ContractError("wrong Life prefix")
        available = {_material(row).hex() for row in activities
                     if row["phase"] == "completed" and row["allow_context"]}
        used = state["used"]
        if (type(used) is not list or len(used) > count or not all(type(x) is str for x in used)
                or used != sorted(set(used)) or not available.issuperset(used)):
            raise ContractError("invalid consumed Life materials")
        self._used = {bytes.fromhex(item) for item in used}
        self._published, self._now = count, now

    def begin(self, messages, *, activities, now_utc):
        """Return one frozen snapshot per eligible turn, or None on control/redelivery."""
        return self._begin(messages, activities, now_utc)

    def _begin(self, messages, activities, now_utc, *, packer=None, profiles=None):
        if not self._lock.acquire(blocking=False):
            raise ContractError("serialize living journal operations")
        try:
            def observe():
                try:
                    _, pair = self._observe_life(activities, self._now)
                finally:
                    try:
                        plans = packer.observe(profiles, self._now) if packer else ()
                    finally:
                        if type(messages) is list and not messages and not self._reports._observed:
                            signatures = []
                        else:
                            _, signatures, _ = self._reports._observe(messages)
                return pair, plans, (self._activities, packer.prefix if packer else (), signatures)

            # A rejected clock cannot publish a preview. Still retain updates
            # provably valid as of the last accepted clock in either journal.
            try:
                self._advance(now_utc)
            finally:
                observation, plans, earlier = observe()
            now = self._now
            count = len(earlier[-1])
            if count == self._published:
                return None
            # The initial expiry filter is also a clock observation. A later
            # sample must never make a grant already expired here usable again.
            start = self._reports._now()
            deadline = float("inf")

            def pin_deadline(limit):
                # Use the exact decoder dependencies plus quote closures outside
                # the window. Retired or inaccessible rows have no live grant.
                nonlocal deadline
                if limit > start:
                    deadline = min(deadline, limit)

            def check_grants():
                _, _, observed = observe()
                if earlier != observed or deadline <= self._reports._now():
                    raise ContractError("journal or grant changed during living projection")

            try:
                preview = self._reports._begin(messages, pool=packer is not None, on_deadline=pin_deadline)
                if observation and observation.get("allow_context") and _material(observation) in self._used:
                    observation = None
                if preview is None:
                    result = None
                elif packer:
                    result = packer.assemble(preview, observation, now, self._zone, plans, check_grants)
                else:
                    result = _assemble(preview, observation, now, self._zone)
            finally:
                check_grants()
            if result and result["pas"]["living"]:
                self._used.add(_material(observation))
            self._published = count
            return result
        finally:
            self._lock.release()
