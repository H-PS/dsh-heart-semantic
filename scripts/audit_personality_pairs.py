"""Independently recompute R59 clock recovery costs from the per-prefix samples."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"
ARMS = ("legacy", "lower", "higher", "json_lower", "json_higher")
DIRECTIONS = ("lower", "higher")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def recount(samples, order):
    """Compare each arm's percentile, then pair individual savings by ordinal."""
    require(set(samples) == set(ARMS) and len({canonical(v) for v in samples.values()}) == 5,
            "missing or reused samples")
    n = len(order)
    require(n and sorted(order) == list(range(n)), "bad prefix order")
    costs = {}
    for arm, rows in samples.items():
        require(type(rows) is list and len(rows) == n, "incomplete series")
        for i, row in zip(order, rows, strict=True):
            require(type(row) is list and len(row) == 3 and all(type(x) is int for x in row)
                    and row[0] == i and row[1] > 0 and row[2] > 0, "invalid paired observation")
        costs[arm] = {"samples": n}
        for index, metric in enumerate(("wall", "cpu"), 1):
            values = sorted(row[index] for row in rows)
            for p in (50, 95, 99):
                costs[arm][f"{metric}_p{p}_ms"] = values[(p*n-1)//100] / 1_000_000
    result = {"costs": costs}
    for key in DIRECTIONS:
        parent = "json_" + key
        delta = [old[2] - new[2] for old, new in zip(samples[parent], samples[key], strict=True)]
        p95 = costs[key]["cpu_p95_ms"]
        p99 = costs[key]["cpu_p99_ms"]
        base = costs["legacy"]
        result[key] = dict(faster=sum(d > 0 for d in delta), median_saved_ns=median(delta),
                           p95_over_parent=p95 / costs[parent]["cpu_p95_ms"],
                           p95_over_legacy=p95 / base["cpu_p95_ms"],
                           p99_over_legacy=p99 / base["cpu_p99_ms"],
                           within_reference=(p95 <= 1.5 * base["cpu_p95_ms"]
                                             and p99 <= 2 * base["cpu_p99_ms"]))
    return result


def verdict(runs):
    require(len(runs) == 3, "expected three process pairs")
    wins = {key: sum(r[key]["p95_over_parent"] < 1 for r in runs) for key in DIRECTIONS}
    return dict(wins=wins, keep=min(wins.values()) >= 2,
                all_within_reference=all(r[k]["within_reference"] for k in DIRECTIONS for r in runs))


def audit():
    raw = (ROOT / "PERSON-EPOCH-r59.json").read_bytes()
    doc = json.loads(raw)
    old = json.loads((ROOT / "PERSON-EPOCH-r47.json").read_bytes())
    require(doc["schema"] == "s90.personality.epoch.paired.v1"
            and doc["source_commit"].startswith("bd084a8")
            and doc["columns"] == ["ordinal", "wall_ns", "cpu_ns"]
            and doc["clocks"] == dict(zip(ARMS, (32, 4, 32, 4, 32), strict=True))
            and canonical(doc["controls"]) == canonical(old["controls"]), "panel drift")
    n = doc["controls"]["prefixes"]
    require(n == 360 and len(doc["runs"]) == len(old["runs"]) == 3, "missing measurements")
    runs = []
    for seed, prior, run in zip((11, 23, 47), old["runs"], doc["runs"], strict=True):
        order = list(range(n))
        if seed == 23:
            order.reverse()
        elif seed == 47:
            order = order[1::2] + order[::2]
        require(run["seed"] == prior["seed"] == seed
                and sha256(canonical(order)).hexdigest() == prior["order_sha256"] == run["order_sha256"],
                "order drift")
        evidence = prior["evidence"]
        for direction in DIRECTIONS:
            evidence["arms"]["json_" + direction] = evidence["arms"][direction]
        require(canonical(evidence) == canonical(run["evidence"]), "changed outcome")
        result = recount(run["samples"], order)
        require(canonical(result.pop("costs")) == canonical(run["costs"]), "bad percentile")
        runs.append(dict(seed=seed, **result))
    return dict(record=sha256(raw).hexdigest()[:12], observations=n*len(ARMS)*len(runs),
                runs=runs, **verdict(runs))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
