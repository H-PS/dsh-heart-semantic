"""In-memory mock. The fixture owns approvals and lifecycle events."""

from dataclasses import dataclass, field
from functools import wraps
from threading import RLock
from graphlib import TopologicalSorter
from itertools import combinations
import os
import re
from weakref import WeakSet


MAX_CANDIDATES = 10
CATEGORIES = frozenset({"observe", "lookup", "transform", "draft"})
_SCALARS = {"text": str, "integer": int, "boolean": bool}
_IDENTIFIER = re.compile(r"[a-z][a-z0-9_]{0,47}")


def _identifier(value):
    if type(value) is not str or not _IDENTIFIER.fullmatch(value):
        raise ValueError("invalid identifier")


def _names(values, *, required=False):
    if type(values) is not tuple or len(values) > 16 or (required and not values):
        raise ValueError("invalid field list")
    for value in values:
        _identifier(value)
    if len(set(values)) != len(values):
        raise ValueError("duplicate field")


@dataclass(frozen=True, slots=True)
class Capability:
    name: str
    category: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    requires: tuple[str, ...] = ()
    kind: str = "capability"
    input_types: tuple[str, ...] = ()

    def __post_init__(self):
        _identifier(self.name)
        if type(self.kind) is not str or self.kind != "capability":
            raise ValueError("unsupported kind")
        if type(self.category) is not str or self.category not in CATEGORIES:
            raise ValueError("unsupported category")
        _names(self.inputs)
        _names(self.outputs, required=True)
        _names(self.requires)
        if set(self.inputs).intersection(self.requires):
            raise ValueError("external field shadows dependency")
        if (type(self.input_types) is not tuple
                or self.input_types and len(self.input_types) != len(self.inputs)
                or any(type(kind) is not str or kind not in _SCALARS for kind in self.input_types)):
            raise ValueError("invalid field types")


@dataclass(frozen=True, slots=True)
class Manifest:
    provider: str
    version: int
    capabilities: tuple[Capability, ...]

    def __post_init__(self):
        _identifier(self.provider)
        if type(self.version) is not int or self.version < 1:
            raise ValueError("invalid version")
        if type(self.capabilities) is not tuple or not self.capabilities:
            raise ValueError("invalid manifest")
        if any(type(item) is not Capability for item in self.capabilities):
            raise ValueError("not a capability")
        if len({item.name for item in self.capabilities}) != len(self.capabilities):
            raise ValueError("duplicate capability")


@dataclass(frozen=True, slots=True, eq=False)
class Handle:
    provider: str
    version: int
    capability: Capability


@dataclass(frozen=True, slots=True)
class Link:
    producer: Handle
    output: str
    consumer: Handle


@dataclass(frozen=True, slots=True, weakref_slot=True, eq=False)
class Preview:
    goals: tuple[str, ...]
    steps: tuple[Handle, ...]
    links: tuple[Link, ...] = ()
    status: str = field(default="preview_only", init=False)
    executed: bool = field(default=False, init=False)


@dataclass(frozen=True, slots=True)
class Simulation:
    handle: Handle
    fields: tuple[str, ...]
    upstream: tuple[tuple[str, int], ...]
    status: str = field(default="simulated_only", init=False)
    executed: bool = field(default=False, init=False)


@dataclass(frozen=True, slots=True)
class _Reply:
    """An in-process response envelope. The public observation carries no request state."""
    attempt: object = field(repr=False)
    observation: Simulation


def _mock_call(handle, arguments, upstream, *, attempt):
    """Report only field names and zero-based step references. No plugin callback."""
    return _Reply(attempt, Simulation(handle, tuple(sorted(arguments)), tuple(sorted(upstream.items()))))


def _check_inputs(capability, arguments):
    if type(arguments) is not dict or len(arguments) != len(capability.inputs):
        raise ValueError("input mismatch")
    for key, value in arguments.items():
        if type(key) is not str or key not in capability.inputs:
            raise ValueError("input mismatch")
        if type(value) not in _SCALARS.values():
            raise ValueError("scalar inputs only")
    for key, kind in zip(capability.inputs, capability.input_types):
        if type(arguments[key]) is not _SCALARS[kind]:
            raise ValueError("input type mismatch")


def _ports(candidates, sources):
    """Bind explicit sources before checking feasibility, including unused pins."""
    if sources is None:
        sources = {}
    if type(sources) is not dict:
        raise ValueError("invalid sources")
    ports = {
        (consumer, name): tuple(item for item in candidates if item is not consumer
                                and name in item.capability.outputs)
        for consumer in candidates for name in consumer.capability.requires
    }
    for port, producer in sources.items():
        if (type(port) is not tuple or len(port) != 2 or type(port[0]) is not Handle
                or type(port[1]) is not str or type(producer) is not Handle
                or producer not in ports.get(port, ())):
            raise ValueError("invalid source binding")
        ports[port] = (producer,)
    return ports


def _reachable(candidates, ports, *, exclude=None):
    """Least closure allowing any declared source per port, with one optional omission."""
    ready = set()
    while True:
        before = len(ready)
        for item in candidates:
            if item is not exclude and item not in ready and all(
                not ready.isdisjoint(ports[item, name]) for name in item.capability.requires
            ):
                ready.add(item)
        if len(ready) == before:
            return ready


def _required_steps(incoming, goals):
    """Find a lower bound shared by all legal covers, then close its ports."""
    required = set()
    for goal in goals:
        source = None
        for item in incoming:
            if goal in item.capability.outputs:
                if source is not None:
                    break  # Neither alternative is known to be mandatory.
                source = item
        else:
            if source is None:
                raise ValueError("ambiguous dependency")
            required.add(source)
    pending = list(required)
    while pending:
        item = pending.pop()
        if item not in incoming:
            raise ValueError("ambiguous dependency")
        for link in incoming[item]:
            if link.producer not in required:
                required.add(link.producer)
                pending.append(link.producer)
    return required


def _ordered_plan(group, incoming):
    graph = {item: tuple(link.producer for link in incoming[item]) for item in group}
    steps = tuple(TopologicalSorter(graph).static_order())
    return steps, tuple(link for item in steps for link in incoming[item])


def _minimum(candidates, goals, ports, *, closed_plans=False):
    if closed_plans:
        for item in candidates:
            if not item.capability.requires and goals.issubset(item.capability.outputs):
                return (item,), ()
    reachable = _reachable(candidates, ports)
    if not goals.issubset(name for item in reachable for name in item.capability.outputs):
        raise ValueError("unreachable goals")
    incoming = {}
    for item in candidates:
        if item not in reachable:
            continue
        # An upstream source that itself needs this step cannot precede it.
        needs = item.capability.requires
        prior = _reachable(candidates, ports, exclude=item) if needs else set()
        links = []
        for name in needs:
            options = prior.intersection(ports[item, name])
            if len(options) != 1:
                break  # ambiguous step, still permit independent goals
            links.append(Link(options.pop(), name, item))
        else:
            incoming[item] = tuple(links)

    required = _required_steps(incoming, goals) if closed_plans else ()
    optional = incoming
    if required:
        goals = goals.difference(name for item in required for name in item.capability.outputs)
        if not goals:
            return _ordered_plan(tuple(item for item in incoming if item in required), incoming)
        optional = tuple(item for item in incoming if item not in required)

    # Removing the common subset preserves both size and lexicographic order.
    # Restore candidate order before sorting the graph, including shared steps.
    for size in range(1, len(optional) + 1):
        for group in combinations(optional, size):
            if not goals.issubset(name for item in group for name in item.capability.outputs):
                continue
            if any(link.producer not in group and link.producer not in required
                   for item in group for link in incoming[item]):
                continue
            if required:
                group = tuple(item for item in incoming if item in required or item in group)
            return _ordered_plan(group, incoming)
    raise ValueError("ambiguous dependency")


class _ProcessLock:
    """Keep the manager and its runtimes in the host process that issued approvals."""

    def __init__(self):
        self._pid = os.getpid()
        self._mutex = RLock()

    def __enter__(self):
        # A fork can copy a mutex held by a thread absent in the child.
        if os.getpid() != self._pid:
            raise ValueError("capability manager belongs to another process")
        return self._mutex.__enter__()

    def __exit__(self, *exc):
        return self._mutex.__exit__(*exc)


def _serialized(method):
    """One lock covers lifecycle changes and complete local mock batches."""
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


class CapabilityManager:
    """Host-approved manifests only. Opt into mandatory-step pruning with closed_plans."""

    def __init__(self, approved: tuple[Manifest, ...] = (), *, closed_plans=False):
        if type(closed_plans) is not bool:
            raise ValueError("invalid planner mode")
        self._closed_plans = closed_plans
        self._lock = _ProcessLock()
        self._approved = {}
        for manifest in approved:
            if type(manifest) is not Manifest:
                raise ValueError("invalid approval")
            key = manifest.provider, manifest.version
            if key in self._approved:
                raise ValueError("duplicate approval")
            self._approved[key] = manifest
        self._versions = {}
        self._live = {}
        self._previews = WeakSet()

    @_serialized
    def install(self, provider: str, manifest: Manifest) -> tuple[Handle, ...]:
        _identifier(provider)
        if type(manifest) is not Manifest or provider != manifest.provider:
            raise ValueError("provider mismatch")
        version = manifest.version
        approved = self._approved.get((provider, version))
        if approved != manifest:
            raise ValueError("unapproved manifest")
        if version < self._versions.get(provider, 0):
            raise ValueError("obsolete version")
        if provider in self._live and self._versions[provider] == version:
            return self._live[provider]
        items = sorted(approved.capabilities, key=lambda item: item.name)
        handles = tuple(Handle(provider, version, item) for item in items)
        self._versions[provider] = version
        self._live[provider] = handles
        return handles

    @_serialized
    def uninstall(self, handle: Handle) -> None:
        self._require_live(handle)
        del self._live[handle.provider]

    @_serialized
    def revoke(self, manifest: Manifest) -> bool:
        """Withdraw one trusted snapshot for this instance, including future reinstalls."""
        if type(manifest) is not Manifest:
            raise ValueError("invalid approval")
        key = manifest.provider, manifest.version
        if key not in self._approved:
            return False
        if self._approved[key] != manifest:
            raise ValueError("approval mismatch")
        del self._approved[key]
        if self._versions.get(manifest.provider) == manifest.version:
            self._live.pop(manifest.provider, None)
        return True

    @_serialized
    def discover(self, *, category: str | None = None, provider: str | None = None) -> tuple[Handle, ...]:
        if provider is not None:
            _identifier(provider)
        if category is not None and (type(category) is not str or category not in CATEGORIES):
            raise ValueError("unsupported category")
        return tuple(
            handle for owner in sorted(self._live) if provider is None or owner == provider
            for handle in self._live[owner]
            if category is None or handle.capability.category == category
        )

    def resolve(self, name: str, *, provider: str | None = None) -> Handle:
        _identifier(name)
        matches = [item for item in self.discover(provider=provider) if item.capability.name == name]
        if not matches:
            raise ValueError("unknown capability")
        if len(matches) != 1:
            raise ValueError("ambiguous capability")
        return matches[0]

    @_serialized
    def is_current(self, item: Handle | Preview) -> bool:
        if type(item) is Preview:
            return item in self._previews and all(self.is_current(step) for step in item.steps)
        return (type(item) is Handle and type(item.provider) is str
                and item in self._live.get(item.provider, ()))

    def _require_live(self, handle):
        if type(handle) is not Handle or not self.is_current(handle):
            raise ValueError("not a current capability")

    @_serialized
    def preview(self, goals: tuple[str, ...], bindings: dict[Handle, dict], *,
                sources: dict[tuple[Handle, str], Handle] | None = None) -> Preview:
        """Return a minimum feasible sequence of declarations, never arguments or results."""
        _names(goals, required=True)
        if type(bindings) is not dict or not 1 <= len(bindings) <= MAX_CANDIDATES:
            raise ValueError("invalid candidate count")
        names = set()
        for handle, arguments in bindings.items():
            self._require_live(handle)
            name = handle.capability.name
            if name in names:
                raise ValueError("ambiguous capability")
            names.add(name)
            _check_inputs(handle.capability, arguments)
        candidates = sorted(bindings, key=lambda item: (item.provider, item.capability.name))
        steps, links = _minimum(candidates, set(goals), _ports(candidates, sources),
                                closed_plans=self._closed_plans)
        plan = Preview(goals, steps, links)
        self._previews.add(plan)
        return plan

    @_serialized
    def simulate(self, plan: Preview, bindings: dict[Handle, dict]) -> tuple[Simulation, ...]:
        """Recheck the complete request before dispatching to the local mock."""
        return tuple(self._steps(plan, bindings))

    def _steps(self, plan, bindings):
        """Caller holds the manager lock. Stop before consuming an unverified output."""
        if type(plan) is not Preview or not self.is_current(plan):
            raise ValueError("not a current preview")
        if (type(bindings) is not dict or len(bindings) != len(plan.steps)
                or any(type(item) is not Handle or item not in plan.steps for item in bindings)):
            raise ValueError("preview inputs do not match")
        fields = {}
        for item in plan.steps:
            _check_inputs(item.capability, bindings[item])
            fields[item] = bindings[item].copy()
        indices = {item: index for index, item in enumerate(plan.steps)}
        refs = {item: {} for item in plan.steps}
        for link in plan.links:
            refs[link.consumer][link.output] = indices[link.producer]
        for item in plan.steps:
            expected = Simulation(item, tuple(sorted(fields[item])), tuple(sorted(refs[item].items())))
            attempt = object()
            reply = _mock_call(item, fields[item], refs[item], attempt=attempt)
            if type(reply) is not _Reply or reply.attempt is not attempt:
                raise OSError("missing or mismatched simulation reply")
            receipt = reply.observation
            if (type(receipt) is not Simulation or receipt.handle is not item
                    or type(receipt.fields) is not tuple or type(receipt.upstream) is not tuple
                    or type(receipt.status) is not str
                    or any(type(name) is not str for name in receipt.fields)
                    or any(type(port) is not tuple or len(port) != 2 or type(port[0]) is not str
                           or type(port[1]) is not int for port in receipt.upstream)
                    or receipt.executed is not False or receipt != expected):
                raise OSError("missing or inconsistent simulation receipt")
            yield receipt
