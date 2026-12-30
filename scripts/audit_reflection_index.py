"""Cross-check rejection, dense links and an independent fixed-point oracle."""
from collections import Counter
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.reflection_index import IndexedReflection
from s90_lanes.reflection_lineage import LineageReflection
from s90_lanes.test_reflection_lineage import direct, event
from s90_lanes.test_reflection_stages import BINDING, row
from scripts import audit_reflection_lineage as oracle
from scripts.paired_projection import digest, require
from scripts.replay_reflection_lineage import cases


def outcome(entry, rows, now):
    try:
        return entry(**BINDING).project(rows, through=len(rows), now_utc=now)
    except ContractError:
        return None


def corruptions(rows):
    for i, item in enumerate(rows):
        for field in item:
            broken = item.copy()
            del broken[field]
            yield i, field, "drop", rows[:i] + [broken] + rows[i+1:]
            alias = dict(item, **{field: False})
            yield i, field, "bool", rows[:i] + [alias] + rows[i+1:]
        yield i, "extra", "add", rows[:i] + [dict(item, extra=True)] + rows[i+1:]


def differential():
    stats = Counter()
    for series, stage, kind, rows in cases(False):
        for i, field, mode, mutation in corruptions(rows):
            old = outcome(LineageReflection, mutation, 40)
            new = outcome(IndexedReflection, mutation, 40)
            if old != new:
                raise ValueError((series, stage, kind, i, field, mode))
            # An optional expiry can be absent on a new stream.
            if old is not None:
                require((field, mode) == ("expires_utc", "drop"), "accepted corrupt field")
            stats[mode, old is None] += 1
    return stats


def dense():
    rows = direct()
    rows.extend(row(n, "recalled_fact", root=f"derived-{n}", parents=tuple(range(1, n)))
                for n in range(3, 256))
    for lost in (1, 2, 3, 64, 128, 255):
        records = rows + [event(256, "withdraw", source=lost)]
        result = outcome(IndexedReflection, records, 300)
        require(result is not None and result == outcome(LineageReflection, records, 300),
                "dense disagreement")
        group, = result["comparisons"]
        expected = [2] if lost == 1 else list(range(1, lost))
        require(group["observations"] == expected, "dense propagation")
        yield lost, digest(result)


def audit():
    with patch.object(oracle, "LineageReflection", IndexedReflection):
        graph = oracle.audit()
    delta = differential()
    return dict(graph=sorted(graph.items()), changes=sorted(delta.items()), dense=list(dense()))


if __name__ == "__main__":
    data = audit()
    print("oracle", sum(count for _, count in data["graph"]), "fields", data["changes"],
          "dense", len(data["dense"]), "proof", digest(data)[:12])
