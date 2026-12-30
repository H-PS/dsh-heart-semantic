"""Private stage review with host-attested derivation links, never inferred links.

Each observation must add an immutable tuple 'parents' of earlier, confirmed
observation numbers. Empty means a direct reading. A derivation is a copy or
report based on other evidence, not an independent measurement of the event.
The host authenticates the ordered stream, all derivations and the reader.
"""
from s90_lanes.integration.views import _freeze
from s90_lanes.reflection import _positive, _require
from s90_lanes.reflection_stages import StageReflection, _CASE, _compare, _reading, _replay


def _split(records):
    rows, links = [], {}
    for n, item in enumerate(records, 1):
        _require(all(type(k) is str for k in item), "invalid observation keys")
        row = item.copy()
        if row.get("action") == "observe":
            parents = row.pop("parents", None)
            _require(type(parents) is tuple and len(parents) < n,
                     "expected earlier observation numbers")
            last = 0
            for p in parents:
                _require(last < _positive(p) < n and p in links
                         and rows[p - 1].get("state") == "confirmed",
                         "invalid derivation")
                last = p
            links[n] = parents
        rows.append(row)
    return rows, links


def _lineage(rows, links, active):
    """Propagate loss in log order. Preserve root reservations even on inactive rows."""
    origins, positions = {}, {}
    blocked, live = set(), set()
    for seq, parents in links.items():
        row = rows[seq - 1]
        root = row["root"]
        _require(origins.setdefault(root, parents) == parents, "changed evidence parents")
        roots = {rows[p - 1]["root"] for p in parents}
        _require(len(roots) == len(parents) and root not in roots, "repeated parent root")
        position = tuple(row[k] for k in _CASE) + (row["role"],)
        if parents or positions.setdefault(root, position) != position:
            blocked.add(root)
        if seq in active and all(p in live for p in parents):
            live.add(seq)
    return live, blocked


def _project(binding, records, now):
    rows, links = _split(records)
    # The parent checks the full record schema, binding, expiry and revisions.
    # Never remove a row before checking it, even if its parent is already gone.
    packet = _replay(binding, rows, now)
    if not any(links.values()):
        return packet
    active = {n for case in packet["comparisons"] for n in case["observations"]}
    live, blocked = _lineage(rows, links, active)
    comparisons = []
    for case in packet["comparisons"]:
        kept = [n for n in case["observations"] if n in live]
        if not kept:
            continue
        entries = [(rows[n - 1], _reading(rows[n - 1])) for n in kept]
        status, sources = _compare(case["error_type"], entries, blocked)
        comparisons.append(dict(case, observations=kept, sources=sources, status=status))
    return _freeze(dict(packet, comparisons=comparisons))


class LineageReflection(StageReflection):
    """One volatile, read-only session for a complete private stream."""

    def project(self, records, *, through, now_utc):
        with self._lock:
            return self._prefix.read(records, through=through, now_utc=now_utc,
                                     replay=lambda rows: _project(self._binding, rows, now_utc))
