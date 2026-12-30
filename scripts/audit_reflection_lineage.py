"""Independent enumeration of four-observation private stage histories."""
from collections import Counter
from itertools import combinations, product

from s90_lanes.reflection_lineage import LineageReflection
from s90_lanes.test_reflection_stages import BINDING, PAIRS, row


def histories():
    for stage, roles in PAIRS.items():
        slots = (*roles, roles[1], roles[0])[:4]
        for flags in range(64):
            parents = [[] for _ in slots]
            for bit, (i, j) in enumerate(combinations(range(4), 2)):
                if flags & (1 << bit):
                    parents[j].append(i + 1)
            for duplicate, conflict in product((False, True), repeat=2):
                records = [row(i, role, parents=tuple(parents[i-1]), root=f"r{i}", issuer=f"a{i}")
                           for i, role in enumerate(slots, 1)]
                if duplicate:
                    records[1]["issuer"] = records[0]["issuer"]
                for r in records:
                    if stage == "timing":
                        if r["role"] == "occurrence" and conflict and r["seq"] == 3:
                            r["value"] = 12
                    elif r["role"] == roles[0]:
                        r["value"] = "left"
                    elif r["role"] == roles[1]:
                        r["value"] = "left" if conflict and r["seq"] in (3, 4) else "right"
                yield stage, records


def oracle(stage, rows, lost):
    # Start with all rows and repeatedly eliminate children of missing receipts.
    live = {r["seq"] for r in rows} - {lost}
    while True:
        remaining = {r["seq"] for r in rows if r["seq"] in live and live.issuperset(r["parents"])}
        if remaining == live:
            break
        live = remaining
    groups = [[r for r in rows if r["seq"] in live and r["role"] == role] for role in PAIRS[stage]]
    if not live:
        return "absent", live, set()
    if any(len({r.get("value") for r in group}) > 1 for group in groups):
        return "disputed", live, set()
    if not all(groups):
        return "missing", live, set()
    assignments = {tuple(r["seq"] for r in choice) for choice in product(*groups)
                   if not any(r["parents"] for r in choice)
                   and len(set(r["issuer"] for r in choice)) == len(choice)}
    if not assignments:
        return "ambiguous", live, set()
    reference, observed = groups[0][0], groups[1][0]["value"]
    if stage == "timing":
        equal = observed in range(reference["start_utc"], reference["end_utc"] + 1)
    else:
        equal = reference["value"] == observed
    status = "match" if equal else "mismatch"
    return status, live, assignments


def audit():
    results = Counter()
    for stage, rows in histories():
        for lost in range(5):
            expected, live, assignments = oracle(stage, rows, lost)
            for mode in (("plain",) if not lost else ("withdraw", "expiry")):
                data = [r.copy() for r in rows]
                if mode == "withdraw":
                    data.append(dict(BINDING, action="withdraw", seq=5, source=lost, at_utc=25))
                if mode == "expiry":
                    data[lost - 1]["expires_utc"] = 40
                book = LineageReflection(**BINDING)
                if lost:
                    book.project(data[:4], through=4, now_utc=39)
                cases = book.project(data, through=len(data), now_utc=40)["comparisons"]
                actual, = cases or [dict(status="absent", observations=[], sources=[])]
                if (actual["status"] != expected or actual["observations"] != sorted(live)
                        or tuple(actual["sources"]) not in (assignments or {()})):
                    raise ValueError((stage, mode, lost, expected, sorted(live), actual["status"]))
                results[stage, expected] += 1
    if sum(results.values()) != 6 * 64 * 4 * 9:
        raise ValueError("incomplete stage comparison")
    return results


if __name__ == "__main__":
    results = audit()
    print(sum(results.values()), sorted(results.items()))
