"""Local provider gateway contract with explicit budgets and receipts.

Adapters are injected callables for isolated tests. The gateway never treats a
local callback as a production provider or turns an unknown cost into zero.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from threading import Lock
import re

from s90_integrated.schema import ContractError
from s90_lanes.integration.views import _freeze


_STATUSES = ("completed", "failed", "unknown", "cancelled")
_IDENTIFIER = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


def _require(condition, reason):
    if not condition:
        raise ContractError(reason)


def _identifier(value, label):
    _require(type(value) is str and _IDENTIFIER.fullmatch(value) is not None,
             f"invalid {label}")
    return value


def _digest(value):
    _require(type(value) is str and _DIGEST.fullmatch(value) is not None,
             "invalid input digest")
    return value


def _request(operation, scope, input_digest, requested_units):
    _require(type(requested_units) is int and requested_units > 0, "invalid requested units")
    return dict(operation=_identifier(operation, "operation"), scope=_identifier(scope, "scope"),
                input_digest=_digest(input_digest), requested_units=requested_units)


@dataclass(frozen=True)
class ProviderResult:
    status: str
    used_units: int
    cost_known: bool
    cost_units: int | None = None
    detail: str = ""

    def __post_init__(self):
        _require(type(self.status) is str and self.status in _STATUSES, "invalid provider status")
        _require(type(self.used_units) is int and 0 <= self.used_units, "invalid used units")
        _require(type(self.cost_known) is bool, "invalid cost visibility")
        if self.cost_known:
            _require(type(self.cost_units) is int and 0 <= self.cost_units,
                     "known cost requires non-negative units")
        else:
            _require(self.cost_units is None, "unknown cost cannot carry units")
        _require(type(self.detail) is str and len(self.detail) <= 256, "invalid provider detail")


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    version: int
    max_calls: int
    max_units: int

    def __post_init__(self):
        _identifier(self.name, "provider name")
        _require(type(self.version) is int and self.version > 0, "invalid provider version")
        _require(type(self.max_calls) is int and self.max_calls >= 0, "invalid call budget")
        _require(type(self.max_units) is int and self.max_units >= 0, "invalid unit budget")


@dataclass(frozen=True)
class GatewayReceipt:
    operation: str
    scope: str
    input_digest: str
    status: str
    provider: str | None
    degraded: bool
    calls: int
    requested_units: int
    used_units: int | None
    cost_status: str
    cost_units: int | None
    attempts: tuple
    blocked_fallbacks: tuple = ()

    def view(self):
        data = dict(schema="heart.gateway.receipt.v1", operation=self.operation,
                    scope=self.scope, input_digest=self.input_digest,
                    status=self.status, provider=self.provider,
                    degraded=self.degraded, calls=self.calls,
                    requested_units=self.requested_units, used_units=self.used_units,
                    cost_status=self.cost_status, cost_units=self.cost_units,
                    attempts=self.attempts)
        if self.blocked_fallbacks:
            data["blocked_fallbacks"] = self.blocked_fallbacks
        return _freeze(data)


class Gateway:
    """Single-writer, idempotent provider dispatch with local observable budgets."""

    def __init__(self):
        self._providers = {}
        self._usage = {}
        self._receipts = {}
        self._cancelled = set()
        self._remaining = {}
        self._lock = Lock()

    def register(self, spec: ProviderSpec, adapter):
        _require(type(spec) is ProviderSpec and callable(adapter), "invalid provider adapter")
        with self._lock:
            current = self._providers.get(spec.name)
            _require(current is None or spec.version > current[0].version,
                     "provider version must increase")
            self._providers[spec.name] = (spec, adapter)
            self._usage.setdefault(spec.name, dict(calls=0, units=0))

    def cancel(self, operation):
        """Cancel before admission only. Never claim to retract a reserved attempt."""
        operation = _identifier(operation, "operation")
        with self._lock:
            if operation in self._receipts:
                return False
            self._cancelled.add(operation)
            return True

    def stop_remaining(self, *, operation, scope, input_digest, requested_units):
        """Fence unreserved fallbacks of a matching in-flight operation exactly once."""
        request = _request(operation, scope, input_digest, requested_units)
        with self._lock:
            prior = self._existing(request)
            if prior is None or prior.blocked_fallbacks or operation not in self._remaining:
                return False
            route, start = self._remaining[operation]
            if start == len(route):
                return False
            self._receipts[operation] = replace(prior, blocked_fallbacks=route[start:])
            return True

    def _existing(self, request):
        prior = self._receipts.get(request["operation"])
        if prior is None:
            return None
        _require((prior.operation, prior.scope, prior.input_digest,
                  prior.requested_units) == tuple(request.values()),
                 "operation id reused with different request")
        return prior

    def submit(self, *, operation, scope, input_digest, requested_units, providers):
        request = _request(operation, scope, input_digest, requested_units)
        _require(type(providers) in (tuple, list) and providers, "provider route is empty")
        route = tuple(_identifier(name, "provider name") for name in providers)
        _require(len(set(route)) == len(route), "provider route repeats a provider")
        with self._lock:
            prior = self._existing(request)
            if prior is not None:
                return prior.view()
            if operation in self._cancelled:
                return self._record(request, [], "cancelled").view()
            # Reserve before leaving the lock. An interrupted or reentrant
            # adapter must never find a fresh operation, even during fallback.
            approved = {name: self._providers.get(name) for name in route}
            self._record(request, [], "unknown")
            self._remaining[operation] = (route, 0)

        try:
            attempts, status, selected = self._dispatch(request, route, approved)
        finally:
            with self._lock:
                self._remaining.pop(operation, None)
        with self._lock:
            return self._record(request, attempts, status, selected).view()

    def _dispatch(self, request, route, approved):
        operation = request["operation"]
        requested_units = request["requested_units"]
        attempts = []
        for index, name in enumerate(route):
            with self._lock:
                if self._receipts[operation].blocked_fallbacks:
                    break
                self._remaining[operation] = (route, index + 1)
                provider = self._providers.get(name)
                if provider is None or provider is not approved[name]:
                    attempts.append(dict(provider=name, status="unavailable", used_units=0,
                                         cost_status="unknown"))
                    continue
                spec, adapter = provider
                usage = self._usage[name]
                if usage["calls"] >= spec.max_calls or usage["units"] + requested_units > spec.max_units:
                    attempts.append(dict(provider=name, version=spec.version,
                                         status="budget_exhausted", used_units=0,
                                         cost_status="unknown"))
                    continue
                usage["calls"] += 1
                usage["units"] += requested_units
                pending = dict(provider=name, version=spec.version, status="unknown",
                               used_units=None, cost_status="unknown", cost_units=None)
                self._record(request, [*attempts, pending], "unknown", name)

            # Call outside the registry lock. A duplicate sees the provisional
            # receipt and may read again later. Only this caller can settle it.
            try:
                result = adapter(dict(request))
                _require(type(result) is ProviderResult, "invalid provider reply")
                ProviderResult.__post_init__(result)
            except Exception:
                attempts.append(dict(pending, detail="missing_or_invalid_reply"))
                break
            if result.used_units > requested_units:
                with self._lock:
                    usage["units"] += result.used_units - requested_units
                attempts.append(dict(pending, used_units=result.used_units, detail="unit_overrun"))
                break
            attempts.append(dict(provider=name, version=spec.version, status=result.status,
                                 used_units=result.used_units,
                                 cost_status="known" if result.cost_known else "unknown",
                                 cost_units=result.cost_units, detail=result.detail))
            if result.status != "failed" or not result.cost_known:
                break

        if not attempts:
            return [], "cancelled", None
        last = attempts[-1]
        status = last["status"]
        if status in ("unavailable", "budget_exhausted"):
            status = "failed" if any(a["status"] == "failed" for a in attempts) else "rejected"
        elif status == "completed" and len(attempts) > 1:
            status = "degraded"
        selected = None if status in ("failed", "rejected") else last["provider"]
        return attempts, status, selected

    def _record(self, request, attempts, status, selected=None):
        calls = [a for a in attempts if a["status"] not in ("unavailable", "budget_exhausted")]
        known = bool(calls) and all(a["cost_status"] == "known" for a in calls)
        measured = all(a["used_units"] is not None for a in calls)
        prior = self._receipts.get(request["operation"])
        receipt = GatewayReceipt(
            **request, status=status, provider=selected, degraded=status == "degraded",
            calls=len(calls), attempts=tuple(attempts),
            blocked_fallbacks=prior.blocked_fallbacks if prior else (),
            used_units=sum(a["used_units"] for a in calls) if measured else None,
            cost_status="known" if known else "unknown",
            cost_units=sum(a["cost_units"] for a in calls) if known else None)
        self._receipts[receipt.operation] = receipt
        return receipt

    def usage(self):
        with self._lock:
            return _freeze({name: dict(values) for name, values in sorted(self._usage.items())})
