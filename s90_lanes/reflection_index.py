"""Offline single-stream alternative to LineageReflection with one final view.

Validate every record, retaining even inactive root claims. Resolve ancestry
only after the last revision or withdrawal, before comparing any measurements.
"""
from collections import defaultdict

from s90_lanes.affect.api import _text, _timestamp
from s90_lanes.integration.views import _freeze
from s90_lanes.reflection import _positive, _require
from s90_lanes.reflection_stages import (
    StageReflection, _CASE, _HEADER, _STAGE, _compare, _reading,
)


def _parents(parents, seq, root, observations):
    _require(type(parents) is tuple and len(parents) < seq,
             "expected earlier observation numbers")
    if not parents:
        return
    seen = {root}
    last = 0
    for parent in parents:
        _require(last < _positive(parent) < seq and parent in observations,
                 "invalid derivation")
        source = observations[parent][0]
        _require(source["state"] == "confirmed" and source["root"] not in seen,
                 "invalid parent state or repeated root")
        seen.add(source["root"])
        last = parent


def _project(binding, rows, now):
    observations, origins, floors = {}, {}, {}
    retired, blocked = set(), set()
    claims = defaultdict(dict)
    previous = 0
    for seq, item in enumerate(rows, 1):
        _require(all(type(k) is str for k in item) and _HEADER <= item.keys()
                 and all(type(item[k]) is str and item[k] == v for k, v in binding.items()),
                 "wrong reflection binding")
        _require(_positive(item["seq"]) == seq and previous <= _timestamp(item["at_utc"]) <= now,
                 "out of order observation")
        previous = item["at_utc"]
        action = _text(item["action"])
        if action == "withdraw":
            _require(item.keys() == _HEADER | {"source"}
                     and _positive(item["source"]) in observations, "invalid withdrawal")
            retired.add(observations[item["source"]][0]["root"])
            continue
        if action == "revise":
            _require(item.keys() == _HEADER | {"subject", "version"}, "invalid revision")
            subject = _text(item["subject"])
            _require(floors.get(subject, 0) < _positive(item["version"]) < 2**53,
                     "invalid revision floor")
            floors[subject] = item["version"]
            continue
        _require(action == "observe", "unknown reflection action")
        # The prefix stores the complete original including the immutable links.
        row = item.copy()
        parents = row.pop("parents", None)
        value = _reading(row)
        root, role = row["root"], row["role"]
        _parents(parents, seq, root, observations)
        _require(row["version"] >= floors.get(row["subject"], 0), "obsolete measurement")
        origin = parents, row.get("expires_utc")
        _require(root not in retired and origins.setdefault(root, origin) == origin,
                 "retired or changed evidence")
        key = (row["subject"], row["version"], row["attempt"], row["slot"], _STAGE[role])
        signature = row["issuer"], row["state"], value
        positions = claims[root]
        _require(positions.setdefault((key, role), signature) == signature,
                 "changed measurement on repeated evidence")
        if parents or len(positions) > 1:
            blocked.add(root)
        observations[seq] = row, value, key, parents

    groups = defaultdict(list)
    live = set()
    for seq, (row, value, key, parents) in observations.items():
        if (row["root"] in retired or row["version"] < floors.get(row["subject"], 0)
                or ("expires_utc" in row and row["expires_utc"] <= now)
                or not live.issuperset(parents)):
            continue
        live.add(seq)
        groups[key].append((row, value))

    comparisons = []
    for key, entries in sorted(groups.items()):
        status, sources = _compare(key[-1], entries, blocked)
        comparisons.append(dict(zip(_CASE, key[:-1], strict=True), error_type=key[-1],
                                status=status, sources=sources,
                                observations=[r["seq"] for r, _ in entries]))
    return _freeze(dict(schema="heart.reflection.stages.v1", binding=binding, through=len(rows),
                        as_of_utc=now, comparisons=comparisons))


class IndexedReflection(StageReflection):
    """Private host-attested prefix. No cache of prior comparisons or approvals."""

    def project(self, records, *, through, now_utc):
        with self._lock:
            return self._prefix.read(records, through=through, now_utc=now_utc,
                                     replay=lambda rows: _project(self._binding, rows, now_utc))
