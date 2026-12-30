"""Read-only self knowledge from a host-attested stream, independent of chat.

One writer per binding. The host verifies identities, timestamps, observation
independence, operation IDs and the complete stream position at every read.
No output from this module authorizes a call or a durable memory write.
"""
from __future__ import annotations

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.attested_prefix import AttestedPrefix
from s90_lanes.capability.runtime import Principal, Ticket, ToolRuntime
from s90_lanes.integration.views import _freeze

MAX_EVENTS = 256
_BASE = {"seq", "at_utc", "kind", "version", "target_version"}
_OPERATION = {"operation", "attempt"}
_FIELDS = {
    "install": set(),
    "remove": {"install"},
    "grant": {"install", "expires_utc"},
    "revoke": {"grant"},
    "attempt": {"operation", "grant"},
    "result": _OPERATION | {"outcome", "issuer", "evidence"},
    "verify": _OPERATION | {"result", "outcome", "issuer", "evidence"},
    "plugin_report": {"claim", "evidence"},
    "inference": {"claim", "evidence"},
    "withdraw": {"source"},
}
_REFS = {"seq", "version", "target_version", "attempt", "result", "grant", "install", "source"}
_VERSIONS = ("version", "target_version")


def simulation_view(runtime: ToolRuntime, owner: Principal, ticket: Ticket):
    """Keep the runtime's simulated status out of the host experience stream."""
    if type(runtime) is not ToolRuntime:
        raise ContractError("expected the local simulator")
    state = runtime.inspect_state(owner, ticket)
    return _freeze(dict(
        origin="simulation", actor=owner.actor, space=owner.space,
        target=ticket.grant.target.name, target_version=ticket.grant.target.version,
        operation=ticket.operation, status=state.receipt.status,
        steps=[dict(provider=h.provider, version=h.version, capability=h.capability.name)
               for h in ticket.plan.steps],
        current_plan=state.current_plan, simulated_grant=state.active_grant,
        attempted=state.receipt.attempted, verified_experience=False,
    ))


def _match(condition, message):
    if not condition:
        raise ContractError(message)


def _version(row):
    return tuple(row[k] for k in _VERSIONS)


def _check(raw, binding, seq, previous_time, now):
    _match(type(raw) is dict, "expected a host receipt")
    row = raw.copy()
    kind = _text(row.get("kind"))
    _match(kind in _FIELDS and row.keys() == binding.keys() | _BASE | _FIELDS[kind],
           "unexpected self model fields")
    for key, value in row.items():
        if key in _REFS:
            _match(type(value) is int and value > 0, "expected a positive reference")
        elif key in ("at_utc", "expires_utc"):
            _timestamp(value)
        else:
            _text(value)
    _match(all(row[k] == v for k, v in binding.items()), "wrong self model binding")
    _match(row["seq"] == seq and previous_time <= row["at_utc"] <= now,
           "invalid stream position or time")
    if kind == "grant":
        _match(row["expires_utc"] > row["at_utc"], "invalid permission interval")
    if kind in ("plugin_report", "inference"):
        _match(row["claim"] in ("available", "unavailable", "completed", "failed"),
               "unknown unverified claim")
    return row


class _Projection:
    def __init__(self):
        self.rows = {}
        self.retired = set()
        self.evidence = set()
        self.operations = {}
        self.install = self.grant = None
        self.removed = False
        self.revoked = False

    def available(self):
        return bool(self.install and not self.removed and self.install["seq"] not in self.retired)

    def permission(self, at):
        if not self.available():
            return "unavailable"
        if not self.grant:
            return "absent"
        if self.grant["seq"] in self.retired:
            return "withdrawn"
        if self.revoked:
            return "revoked"
        return "active" if at < self.grant["expires_utc"] else "expired"

    def apply(self, row):
        kind = row["kind"]
        if "evidence" in row:
            _match(row["evidence"] not in self.evidence, "reused evidence")
            self.evidence.add(row["evidence"])
        if kind == "install":
            if self.install:
                _match(all(a >= b for a, b in zip(_version(row), _version(self.install))),
                       "version regression")
            self.install, self.grant = row, None
            self.revoked = self.removed = False
        elif kind == "withdraw":
            source = self.rows.get(row["source"])
            _match(source and source["kind"] not in ("remove", "revoke", "withdraw")
                   and _version(source) == _version(row), "invalid withdrawal source")
            self.retired.add(row["source"])
        elif kind in ("result", "verify"):
            self._outcome(row)
        elif kind not in ("plugin_report", "inference"):
            _match(self.available() and _version(row) == _version(self.install),
                   "unavailable or changed capability")
            if kind in ("grant", "remove"):
                _match(row["install"] == self.install["seq"], "wrong installation")
                if kind == "remove":
                    self.removed = True
                else:
                    self.grant, self.revoked = row, False
            else:
                _match(self.grant and row["grant"] == self.grant["seq"], "wrong grant")
                if kind == "revoke":
                    self.revoked = True
                else:
                    _match(self.permission(row["at_utc"]) == "active", "inactive permission")
                    _match(row["operation"] not in self.operations, "operation reused")
                    self.operations[row["operation"]] = dict(
                        state="attempted", attempt=row["seq"], version=row["version"],
                        target_version=row["target_version"], at_utc=row["at_utc"],
                        sources=[self.install["seq"], self.grant["seq"], row["seq"]])
        self.rows[row["seq"]] = row

    def _outcome(self, row):
        # A late receipt belongs to the original attempt, even after an upgrade.
        op = self.operations.get(row["operation"])
        _match(op and op["attempt"] == row["attempt"] and _version(op) == _version(row)
               and self.retired.isdisjoint(op["sources"]), "wrong or retired attempt")
        _match(row["issuer"] not in (row["provider"], row["agent"], row["audience"]),
               "untrusted outcome issuer")
        prior = self.rows[op["sources"][-1]]
        if row["kind"] == "result":
            _match((op["state"] == "attempted" or
                    (op["state"] == "unknown" and prior["kind"] == "result"
                     and prior["issuer"] == row["issuer"]))
                   and row["outcome"] in ("returned", "unknown", "failed", "cancelled", "partial"),
                   "invalid execution result")
            op["result"] = row["seq"]
        else:
            verifiers = {
                self.rows[source]["issuer"] for source in op["sources"]
                if self.rows[source]["kind"] == "verify"
            }
            same_issuer_update = (
                prior["kind"] == "verify" and prior["issuer"] == row["issuer"]
                and prior["outcome"] == "unknown" and row["outcome"] != "unknown"
            )
            _match((op["state"] == "returned" or
                    (op["state"] == "unknown" and prior["kind"] == "verify"))
                   and op["result"] == row["result"]
                   and row["issuer"] != self.rows[row["result"]]["issuer"]
                   and (row["issuer"] not in verifiers or same_issuer_update)
                   and row["outcome"] in ("verified", "failed", "partial", "unknown"),
                   "expected independent verification of the returned result")
        op["state"] = row["outcome"]
        op["sources"].append(row["seq"])

    def view(self, binding, now):
        claims, experiences = [], []
        for pos, row in self.rows.items():
            if row["kind"] in ("inference", "plugin_report") and pos not in self.retired:
                claims.append(dict(origin=row["kind"], claim=row["claim"], source=pos,
                                   version=row["version"], target_version=row["target_version"],
                                   at_utc=row["at_utc"]))
        for name, op in self.operations.items():
            if not self.retired.isdisjoint(op["sources"]):
                op["state"] = "withdrawn"
            if op["state"] == "verified":
                proof = self.rows[op["sources"][-1]]
                experiences.append(dict(operation=name, **op, verified_utc=proof["at_utc"],
                                        origin="verified_effect", evidence=proof["evidence"]))
        current = None
        if self.available():
            current = dict(install=self.install["seq"], version=self.install["version"],
                           target_version=self.install["target_version"])
        grant = self.grant if self.available() else None
        return _freeze(dict(binding=binding, through=len(self.rows), as_of_utc=now,
                            current=current, permission=self.permission(now),
                            grant=grant["seq"] if grant else None,
                            expires_utc=grant["expires_utc"] if grant else None,
                            operations=self.operations, unverified=claims, experiences=experiences))


class SelfModel:
    """Replay a complete authenticated prefix. Snapshots are disposable at read time."""

    def __init__(self, *, stream, scope, agent, audience, provider, capability, target):
        self._binding = dict(stream=stream, scope=scope, agent=agent, audience=audience,
                             provider=provider, capability=capability, target=target)
        for value in self._binding.values():
            _text(value)
        _match(agent != audience, "agent cannot be the audience")
        self._prefix = AttestedPrefix(MAX_EVENTS)

    def project(self, records, *, through, now_utc):
        """Return a fresh read only after a complete, consistent replay."""
        def replay(rows):
            projection = _Projection()
            previous = 0
            for index, raw in enumerate(rows, 1):
                row = _check(raw, self._binding, index, previous, now_utc)
                projection.apply(row)
                previous = row["at_utc"]
            return projection

        projection = self._prefix.read(records, through=through, now_utc=now_utc, replay=replay)
        return projection.view(self._binding, now_utc)
