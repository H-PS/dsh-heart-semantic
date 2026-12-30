"""Scoped, in-memory consent and receipt journal for the data-only simulator.

The fixture supplies verified principals, lifecycle events and stable operation IDs.
An optional local quarantine persists only unresolved intent digests.
No callbacks, real tool execution or automatic retries.
"""

from contextlib import nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
import json
from weakref import WeakSet

from .api import (
    CapabilityManager, Handle, MAX_CANDIDATES, Preview, Simulation,
    _check_inputs, _identifier, _serialized,
)


@dataclass(frozen=True, slots=True)
class Principal:
    actor: str
    space: str

    def __post_init__(self):
        _identifier(self.actor)
        _identifier(self.space)


@dataclass(frozen=True, slots=True)
class Target:
    space: str
    name: str
    version: int

    def __post_init__(self):
        _identifier(self.space)
        _identifier(self.name)
        if type(self.version) is not int or self.version < 1:
            raise ValueError("invalid target version")


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class Grant:
    owner: Principal
    target: Target
    handles: tuple[Handle, ...]


@dataclass(frozen=True, slots=True, eq=False)
class Ticket:
    operation: str
    grant: Grant
    plan: Preview


@dataclass(frozen=True, slots=True, eq=False)
class Confirmation:
    ticket: Ticket


@dataclass(frozen=True, slots=True)
class Receipt:
    ticket: Ticket = field(repr=False)
    status: str
    attempted: int = 0
    completed: tuple[Simulation, ...] = ()
    executed: bool = field(default=False, init=False)

    @property
    def operation(self):
        return self.ticket.operation


@dataclass(frozen=True, slots=True)
class SimulationState:
    """One atomic observation of mock consent and the owner's historical ticket."""

    receipt: Receipt
    current_plan: bool
    active_grant: bool


@dataclass(slots=True)
class _Entry:
    ticket: Ticket
    fingerprint: bytes = field(repr=False)
    receipt: Receipt
    confirmation: Confirmation | None = None


def _snapshot(bindings, handles):
    """Detach once. Only exact scalar types can reach validation or the simulator."""
    if type(bindings) is not dict or not 1 <= len(bindings) <= MAX_CANDIDATES:
        raise ValueError("invalid bindings")
    fields = {}
    for item, values in bindings.copy().items():
        if type(item) is not Handle or item not in handles or type(values) is not dict:
            raise ValueError("invalid binding scope")
        fields[item] = values.copy()
        _check_inputs(item.capability, fields[item])
    return fields


_encode = json.JSONEncoder(sort_keys=True, ensure_ascii=False).encode


def _digest(data):
    # Preserve scalar types and reject unpaired surrogates at preview time.
    try:
        encoded = _encode(data).encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("invalid scalar text") from None
    return sha256(encoded).digest()


def _fingerprint(plan, fields):
    # The ticket separately binds the exact step identities and links.
    if any(item not in fields for item in plan.steps):
        raise ValueError("missing selected inputs")
    return _digest([[fields[item][key] for key in item.capability.inputs] for item in plan.steps])


def _step_digests(plan, fields):
    """Identify each mock call by its own inputs and its upstream dependencies.

    The planner gives a topological order. Bind named ports to their producers'
    digests, never to positions that change when a sibling is added or removed.
    Version checks belong to consent. Reinstalling or republishing alone cannot
    settle a lost receipt.
    """
    upstream = {item: {} for item in plan.steps}
    for link in plan.links:
        upstream[link.consumer][link.output] = link.producer
    digests = {}
    for item in plan.steps:
        sources = {port: digests[producer].hex() for port, producer in upstream[item].items()}
        digests[item] = _digest([item.provider, item.capability.name, fields[item], sources])
    return tuple(digests.values())


class ToolRuntime:
    """One journal per host session. Keep terminal operations even after revocation."""

    def __init__(self, manager: CapabilityManager, *, capacity=1024, quarantine=None):
        if type(manager) is not CapabilityManager or type(capacity) is not int or capacity < 1:
            raise ValueError("invalid runtime configuration")
        if quarantine is not None:
            from .quarantine import Quarantine
            if type(quarantine) is not Quarantine:
                raise ValueError("invalid quarantine")
        self._quarantine = quarantine
        self._manager = manager
        self._lock = manager._lock
        self._capacity = capacity
        self._targets = {}
        self._grants = WeakSet()
        self._journal = {}
        self._unresolved = set()

    @_serialized
    def publish(self, target: Target):
        if type(target) is not Target:
            raise ValueError("invalid target")
        key = target.space, target.name
        if target.version < self._targets.get(key, 0):
            raise ValueError("stale target")
        self._targets[key] = target.version

    def _check_scope(self, principal, target, handles):
        if (type(principal) is not Principal or type(target) is not Target
                or principal.space != target.space
                or self._targets.get((target.space, target.name)) != target.version):
            raise ValueError("invalid target scope or version")
        if (type(handles) is not tuple or not 1 <= len(handles) <= MAX_CANDIDATES
                or any(type(item) is not Handle or not self._manager.is_current(item) for item in handles)
                or len(set(handles)) != len(handles)):
            raise ValueError("invalid or expired capabilities")

    @_serialized
    def grant(self, principal: Principal, target: Target, handles: tuple[Handle, ...]) -> Grant:
        self._check_scope(principal, target, handles)
        grant = Grant(principal, target, handles)
        self._grants.add(grant)
        return grant

    @_serialized
    def revoke(self, grant: Grant) -> bool:
        if type(grant) is not Grant or grant not in self._grants:
            return False
        self._grants.remove(grant)
        return True

    def _active(self, principal, grant):
        if (type(grant) is not Grant or grant not in self._grants
                or type(principal) is not Principal or principal != grant.owner):
            raise ValueError("invalid permission")
        self._check_scope(principal, grant.target, grant.handles)

    @_serialized
    def preview(self, principal, grant, operation, goals, bindings, *, sources=None) -> Ticket:
        self._active(principal, grant)
        _identifier(operation)
        fields = _snapshot(bindings, grant.handles)
        plan = self._manager.preview(goals, fields, sources=sources)
        fingerprint = _fingerprint(plan, fields)
        key = principal, operation
        old = self._journal.get(key)
        if old:
            prior = old.ticket.plan
            if (grant is not old.ticket.grant or old.fingerprint != fingerprint
                    or (prior.steps, prior.links, prior.goals) != (plan.steps, plan.links, plan.goals)):
                raise ValueError("operation conflict")
            return old.ticket
        if len(self._journal) >= self._capacity:
            raise ValueError("journal full")
        ticket = Ticket(operation, grant, plan)
        self._journal[key] = _Entry(ticket, fingerprint, Receipt(ticket, "preview"))
        return ticket

    def _entry(self, principal, ticket):
        if type(principal) is not Principal or type(ticket) is not Ticket:
            raise ValueError("invalid ticket")
        _identifier(ticket.operation)
        entry = self._journal.get((principal, ticket.operation))
        if entry is None or entry.ticket is not ticket:
            raise ValueError("invalid ticket")
        return entry

    def _validate(self, principal, entry, bindings):
        ticket = entry.ticket
        self._active(principal, ticket.grant)
        if not self._manager.is_current(ticket.plan):
            raise ValueError("stale plan")
        fields = _snapshot(bindings, ticket.plan.steps)
        if _fingerprint(ticket.plan, fields) != entry.fingerprint:
            raise ValueError("changed inputs")
        return fields

    @_serialized
    def inspect(self, principal, ticket) -> Receipt:
        """The owner may still audit a call or cancel pending work after revocation."""
        return self._entry(principal, ticket).receipt

    @_serialized
    def inspect_state(self, principal, ticket) -> SimulationState:
        receipt = self._entry(principal, ticket).receipt
        current = self._manager.is_current(ticket.plan)
        try:
            self._active(principal, ticket.grant)
        except ValueError:
            return SimulationState(receipt, current, False)
        return SimulationState(receipt, current, True)

    @_serialized
    def cancel(self, principal, ticket) -> Receipt:
        entry = self._entry(principal, ticket)
        if entry.receipt.status in ("preview", "confirmed"):
            entry.receipt = Receipt(ticket, "cancelled")
        return entry.receipt

    @_serialized
    def confirm(self, principal, ticket, bindings) -> Confirmation:
        entry = self._entry(principal, ticket)
        self._validate(principal, entry, bindings)
        if entry.receipt.status == "preview":
            entry.confirmation = Confirmation(ticket)
            entry.receipt = Receipt(ticket, "confirmed")
        if entry.receipt.status != "confirmed":
            raise ValueError("closed operation")
        return entry.confirmation

    @_serialized
    def simulate(self, principal, confirmation, bindings) -> Receipt:
        if type(confirmation) is not Confirmation:
            raise ValueError("confirmation required")
        ticket = confirmation.ticket
        entry = self._entry(principal, ticket)
        if entry.confirmation is not confirmation:
            raise ValueError("invalid confirmation")
        fields = self._validate(principal, entry, bindings)
        if entry.receipt.status != "confirmed":
            return entry.receipt
        # Check the whole plan before calling even the first step. A replan
        # can overlap an unknown step while changing every unrelated input.
        intents = tuple((principal, ticket.grant.target.name, digest)
                        for digest in _step_digests(ticket.plan, fields))
        if not self._unresolved.isdisjoint(intents):
            raise ValueError("prior matching operation unresolved")
        session = nullcontext()
        if self._quarantine is not None:
            keys = tuple(_digest([owner.actor, owner.space, target, digest.hex()])
                         for owner, target, digest in intents)
            session = self._quarantine.batch(keys)
        with session as batch:
            return self._dispatch(entry, fields, intents, batch)

    def _dispatch(self, entry, fields, intents, batch):
        ticket = entry.ticket
        # Transition before every call. Unexpected exceptions propagate but
        # leave the interrupted step quarantined. At most one per journal entry
        # remains because the simulator stops at the first unknown receipt.
        completed = []
        steps = self._manager._steps(ticket.plan, fields)
        for index, intent in enumerate(intents):
            if batch is not None:
                batch.mark(index)
            self._unresolved.add(intent)
            entry.receipt = Receipt(ticket, "unknown", index + 1, tuple(completed))
            try:
                completed.append(next(steps))
            except OSError:
                return entry.receipt
            self._unresolved.remove(intent)
            if batch is not None:
                # The next commit can fail (including the final clear). Keep
                # all verified observations while the batch is still unknown.
                entry.receipt = Receipt(ticket, "unknown", index + 1, tuple(completed))
        if batch is not None:
            batch.mark(None)
        entry.receipt = Receipt(ticket, "simulated_only", len(completed), tuple(completed))
        return entry.receipt
