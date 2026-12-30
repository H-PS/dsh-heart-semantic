"""Opt-in comparison of host-attested, normalized slots, without error labels.

A role names the measurement, never who is at fault. A trusted host binds
each slot to one version, attempt and subject, authenticates the reader and
issuers, and assigns the same root to copies and derivations. Returned
differences are review candidates only. No actions or experience writes.
"""
from collections import defaultdict
from threading import Lock

from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.attested_prefix import AttestedPrefix
from s90_lanes.integration.views import _freeze
from s90_lanes.reflection import _positive, _require

_ROLES = {
    "listening": ("reference_speech", "transcript"),
    "memory": ("stored_fact", "recalled_fact"),
    "understanding": ("intent", "interpretation", "verified_input"),
    "expression": ("planned_meaning", "displayed_meaning", "localized_feedback"),
    "timing": ("window", "occurrence"),
    "execution": ("postcondition", "verified_effect", "authorized_request"),
}
_STAGE = {role: stage for stage, roles in _ROLES.items() for role in roles}
_GUARDS = {roles[2] for roles in _ROLES.values() if len(roles) == 3}
_CASE = ("subject", "version", "attempt", "slot")
_HEADER = {"stream", "scope", "agent", "audience", "at_utc", "seq", "action"}
_BASE = _HEADER | set(_CASE) | {"role", "issuer", "root", "state"}


def _reading(row):
    """Validate exact fields. Unknown and missing observations carry no value."""
    _require(_BASE <= row.keys(), "incomplete observation")
    for field in ("subject", "attempt", "slot", "issuer", "root", "role", "state"):
        _text(row[field])
    _require(_positive(row["version"]) < 2**53, "unrepresentable review version")
    role = row["role"]
    _require(role in _STAGE and row["state"] in ("confirmed", "unknown", "missing"),
             "unknown measurement or state")
    if "expires_utc" in row:
        _require(_timestamp(row["expires_utc"]) > row["at_utc"], "expired at observation")
    fields = row.keys() - _BASE - {"expires_utc"}
    if row["state"] != "confirmed" or role in _GUARDS:
        _require(not fields, "unexpected value")
        return None
    if role == "window":
        _require(fields == {"start_utc", "end_utc"}, "expected UTC interval")
        start, end = _timestamp(row["start_utc"]), _timestamp(row["end_utc"])
        _require(start <= end, "invalid time window")
        return start, end
    _require(fields == {"value"}, "expected measurement")
    if role == "occurrence":
        _require(_timestamp(row["value"]) <= row["at_utc"], "future occurrence")
        return row["value"]
    return _text(row["value"])


def _witnesses(roles, available):
    # At most three different issuers. An augmenting path prevents an early
    # choice from hiding an independent assignment for a later role.
    assigned = {}

    def select(role, visited):
        for issuer, seq in available[role].items():
            if issuer in visited:
                continue
            visited.add(issuer)
            if issuer not in assigned or select(assigned[issuer][0], visited):
                assigned[issuer] = role, seq
                return True
        return False

    if not all(select(role, set()) for role in roles):
        return []
    sources = dict(assigned.values())
    return [sources[role] for role in roles]


def _compare(stage, entries, shared):
    roles = _ROLES[stage]
    values = defaultdict(set)
    available = defaultdict(dict)
    unknown = set()
    for row, value in entries:
        role = row["role"]
        if row["state"] == "unknown":
            unknown.add(role)
        elif row["state"] == "confirmed":
            values[role].add(value)
            if row["root"] not in shared:
                available[role].setdefault(row["issuer"], row["seq"])
    if any(len(v) > 1 for v in values.values()):
        return "disputed", []
    needed = set(roles) - values.keys()
    if needed:
        return ("unknown" if needed & unknown else "missing"), []
    sources = _witnesses(roles, available)
    if not sources:
        return "ambiguous", []
    expected, actual = (next(iter(values[r])) for r in roles[:2])
    equal = expected[0] <= actual <= expected[1] if stage == "timing" else expected == actual
    return ("match" if equal else "mismatch"), sources


def _replay(binding, rows, now):
    observations, deadlines, uses, retired = {}, {}, defaultdict(dict), set()
    floors = {}
    previous = 0
    for n, row in enumerate(rows, 1):
        _require(all(type(k) is str for k in row) and _HEADER <= row.keys()
                 and all(type(row[k]) is str and row[k] == v for k, v in binding.items()),
                 "wrong reflection binding")
        _require(_positive(row["seq"]) == n and previous <= _timestamp(row["at_utc"]) <= now,
                 "out of order observation")
        previous = row["at_utc"]
        action = _text(row["action"])
        if action == "revise":
            _require(row.keys() == _HEADER | {"subject", "version"}, "invalid revision")
            subject = _text(row["subject"])
            _require(floors.get(subject, 0) < _positive(row["version"]) < 2**53,
                     "invalid revision floor")
            floors[subject] = row["version"]
            continue
        if action == "withdraw":
            _require(row.keys() == _HEADER | {"source"} and _positive(row["source"]) in observations,
                     "invalid withdrawal")
            retired.add(observations[row["source"]][0]["root"])
            continue
        _require(action == "observe", "unknown reflection action")
        value = _reading(row)
        _require(row["version"] >= floors.get(row["subject"], 0), "obsolete measurement")
        root, role = row["root"], row["role"]
        key = tuple(row[k] for k in _CASE) + (_STAGE[role],)
        deadline = row.get("expires_utc")
        _require(root not in retired and deadlines.setdefault(root, deadline) == deadline,
                 "retired or changed evidence")
        signature = row["issuer"], row["state"], value
        _require(uses[root].setdefault((key, role), signature) == signature,
                 "changed measurement on repeated evidence")
        observations[n] = row, value, key

    groups = defaultdict(list)
    shared = {root for root, positions in uses.items() if len(positions) > 1}
    for row, value, key in observations.values():
        if (row["version"] >= floors.get(row["subject"], 0) and row["root"] not in retired
                and ("expires_utc" not in row or now < row["expires_utc"])):
            groups[key].append((row, value))
    comparisons = []
    for key, entries in sorted(groups.items()):
        status, sources = _compare(key[-1], entries, shared)
        comparisons.append(dict(zip(_CASE, key[:-1], strict=True), error_type=key[-1], status=status,
                                sources=sources, observations=[r["seq"] for r, _ in entries]))
    return _freeze(dict(schema="heart.reflection.stages.v1", binding=binding, through=len(rows),
                        as_of_utc=now, comparisons=comparisons))


class StageReflection:
    """Read a complete scalar prefix for one authorized private audience."""

    def __init__(self, *, stream, scope, agent, audience):
        self._binding = dict(stream=_text(stream), scope=_text(scope), agent=_text(agent),
                             audience=_text(audience))
        _require(agent != audience, "self reflection audience is not allowed")
        self._prefix = AttestedPrefix()
        self._lock = Lock()

    def project(self, records, *, through, now_utc):
        with self._lock:
            return self._prefix.read(records, through=through, now_utc=now_utc,
                                     replay=lambda rows: _replay(self._binding, rows, now_utc))
