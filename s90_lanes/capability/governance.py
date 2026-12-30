"""Optional, process-local rollout controls for the offline tool simulator.

The host chooses this runtime and supplies trusted policy updates. One budget
unit admits one selected mock step. Allowances are cumulative per provider and
capability for this instance, including across upgrades and reinstalls.
"""
from dataclasses import dataclass
from weakref import WeakKeyDictionary

from .api import Capability, Handle, _serialized
from .runtime import Principal, ToolRuntime


@dataclass(frozen=True, slots=True)
class PolicyStamp:
    provider: str
    capability: str
    version: int
    revision: int
    limit: int


@dataclass(frozen=True, slots=True)
class PolicyStatus:
    policy: PolicyStamp
    current: bool
    audience_size: int
    reserved: int

    @property
    def enabled(self):
        return self.current and self.audience_size > 0

    @property
    def available(self):
        return max(0, self.policy.limit - self.reserved) if self.enabled else 0


@dataclass(slots=True)
class _Release:
    handle: Handle
    policy: PolicyStamp
    audience: frozenset[Principal]
    reserved: int


def _slot(handle):
    return handle.provider, handle.capability.name


class GovernedRuntime(ToolRuntime):
    """Default deny. An empty audience disables a release, even for old grants."""

    def __init__(self, manager, *, capacity=1024, quarantine=None):
        super().__init__(manager, capacity=capacity, quarantine=quarantine)
        self._releases = {}
        self._issued = WeakKeyDictionary()

    def __getstate__(self):
        raise TypeError("governed runtime is process local")

    @_serialized
    def configure(self, handle, *, revision, audience, limit):
        """Host-only replacement. A higher revision always requires fresh grants."""
        self._manager._require_live(handle)
        if (type(revision) is not int or revision < 1
                or type(limit) is not int or limit < 0
                or type(audience) is not tuple
                or any(type(p) is not Principal for p in audience)
                or len(set(audience)) != len(audience)):
            raise ValueError("invalid rollout policy")
        key = _slot(handle)
        prior = self._releases.get(key)
        if prior is not None and revision <= prior.policy.revision:
            raise ValueError("stale rollout revision")
        stamp = PolicyStamp(*key, handle.version, revision, limit)
        self._releases[key] = _Release(handle, stamp, frozenset(audience),
                                       prior.reserved if prior else 0)
        return stamp

    @_serialized
    def status(self, handle):
        """Host-only view. A removed release cannot grant, even if budget remains."""
        if (type(handle) is not Handle or type(handle.provider) is not str
                or type(handle.capability) is not Capability):
            raise ValueError("invalid handle")
        release = self._releases.get(_slot(handle))
        if release is None or release.handle is not handle:
            raise ValueError("unconfigured handle")
        return PolicyStatus(release.policy, self._manager.is_current(handle),
                            len(release.audience), release.reserved)

    def _policies(self, principal, handles):
        stamps = {}
        for handle in handles:
            release = self._releases.get(_slot(handle))
            if (release is None or release.handle is not handle
                    or principal not in release.audience):
                raise ValueError("outside rollout")
            stamps[handle] = release.policy
        return stamps

    @_serialized
    def grant(self, principal, target, handles):
        self._check_scope(principal, target, handles)
        stamps = self._policies(principal, handles)
        grant = super().grant(principal, target, handles)
        self._issued[grant] = stamps
        return grant

    def _active(self, principal, grant):
        super()._active(principal, grant)
        if self._issued.get(grant) != self._policies(principal, grant.handles):
            raise ValueError("superseded policy")

    @_serialized
    def policy_for(self, principal, ticket):
        """Owner audit in plan order. Never expose other members or input values."""
        self._entry(principal, ticket)
        issued = self._issued[ticket.grant]
        return tuple(issued[h] for h in ticket.plan.steps)

    def _admit(self, plan):
        releases = [self._releases[_slot(h)] for h in plan.steps]
        if any(r.reserved >= r.policy.limit for r in releases):
            raise ValueError("plan exceeds budget")
        for release in releases:
            release.reserved += 1
        return releases

    def _dispatch(self, entry, fields, intents, batch):
        # The parent holds the manager lock and has checked confirmation,
        # current policies, replay, fields and unresolved intents. A plan
        # contains each distinct handle at most once. Admit all or none.
        releases = self._admit(entry.ticket.plan)
        # Even an interrupted suffix keeps its reservation. Attempted and
        # completed counts remain the actual counts in the parent's receipt.
        try:
            return super()._dispatch(entry, fields, intents, batch)
        finally:
            # The optional quarantine can fail before the first intent is
            # marked. Only this pre-attempt failure leaves the ticket open.
            if entry.receipt.attempted == 0:
                for release in releases:
                    release.reserved -= 1
