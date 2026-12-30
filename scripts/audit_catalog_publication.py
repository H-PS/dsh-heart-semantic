"""Independently match lifecycle cells and recompute recorded writer costs offline."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/s90-final/v3"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def index(cases, keys):
    table = {}
    for row in cases:
        triple = row["change"], row["mask"], row["immediate"]
        check(type(triple[0]) is str and type(triple[1]) is int and type(triple[2]) is bool
              and triple not in table, "ambiguous case")
        table[triple] = row
    check(table.keys() == keys, "missing or extra scenario")
    return table


def compare(old, new, keys):
    previous, current = index(old, keys), index(new, keys)
    counts = Counter()
    steps = {"valid": [0]*3, "stale": [0]*3}
    for key, trial in current.items():
        action, mask, immediate = key
        changed = action != "none"
        back = mask == 7
        baseline = 2 if not changed or back else 0
        expected = [baseline, 0 if changed else 2, baseline]
        # R56 compares the three-store reader, current host and old host.
        # R57 compares unconfirmed, pending, and independently restored old host.
        # Their expected counts coincide here despite different interventions.
        for row in (previous[key], trial):
            check(canonical(row["steps"]) == canonical(expected), "dispatch drift")
        check(previous[key]["restart"] is (not changed or mask == 0), "restart drift")
        recovery = ("unchanged" if not changed else
                    "replay" if back else "blocked" if mask else "confirm")
        check(canonical(trial["exit"]) == canonical([83 if changed else 0]*2)
              and trial["recovery"] == recovery, "exit or recovery drift")
        counts[recovery] += 1
        result = steps["stale" if changed else "valid"]
        for i, n in enumerate(trial["steps"]):
            result[i] += n
    return dict(recoveries=dict(counts), steps=steps)


def costs(runs, proof):
    check([run["seed"] for run in runs] == [11, 23, 47], "process identity")
    digest = sha256(canonical(proof)).hexdigest()
    pairs = []
    keys = {a+":"+k for a, k in product(("late", "intent"), ("install", "uninstall"))}
    observations = 0
    for run in runs:
        check(run["proof_sha256"] == digest and run["costs"].keys() == keys, "missing proof or profile")
        for sample in run["costs"].values():
            for name in ("cpu", "wall"):
                times = sample[name+"_ms"]
                check(len(times) == 100 and all(type(x) in (int, float)
                      and 0 < x and math.isfinite(x) for x in times), "invalid raw timing")
                expected = [sorted(times)[n] for n in (49, 94, 98)]
                check(expected == sample["p_"+name], "percentile drift")
            check(100000/sum(sample["wall_ms"]) == sample["per_second"], "throughput drift")
            observations += len(sample["cpu_ms"])
        for action in ("install", "uninstall"):
            late, intent = [run["costs"][a+":"+action] for a in ("late", "intent")]
            pairs.append(dict(seed=run["seed"], action=action,
                              cpu=[i/j for i, j in zip(intent["p_cpu"], late["p_cpu"], strict=True)],
                              wall=[i/j for i, j in zip(intent["p_wall"], late["p_wall"], strict=True)]))
    return dict(profiles=len(pairs), observations=observations, pairs=pairs)


def audit():
    documents = []
    for revision, prefix, count in ((56, "147e220", 21), (57, "7c5f0a1", 25)):
        doc = json.loads((REPORTS/f"CATALOG-ANCHOR-r{revision}.json").read_bytes())
        check(doc["source_commit"].startswith(prefix) and len(doc["inputs"]) == count,
              "unexpected measurement source")
        for path, expected in doc["inputs"].items():
            source = ROOT/path
            check(source.resolve() == source and source.is_relative_to(ROOT)
                  and path.startswith(("scripts/", "s90_integrated/", "s90_lanes/"))
                  and source.suffix == ".py" and not any(k in path.lower() for k in
                      ("license", "copying", "notice", "holdout", "/cal/", "/source/"))
                  and sha256(source.read_bytes()).hexdigest() == expected, "input drift")
        documents.append(doc)
    old, new = documents
    check(old["inputs"].items() <= new["inputs"].items(), "different reader versions")
    current = new["proof"]
    keys = set(product(("none", "uninstall", "upgrade", "revoke"), range(8), (False, True)))
    result = compare(old["proof"]["cases"], current["cases"], keys)
    cuts = [dict(code=81+i, steps=2 if i == 0 else 0, changed=i >= 2, recovery=state)
            for i, state in enumerate(("initial", "replay", "confirm", "current"))]
    check(canonical(cuts) == canonical(current["exits"]), "cut point mismatch")
    check(canonical(current["locks"]) == canonical([[True]*3, [True]*3, [False]*3])
          and canonical(current["overlap"]) == canonical(dict(pending_blocked=True, completed=True,
                                                              advanced=True, late_blocked=True)),
          "lock or overlap evidence drift")
    check(current["changes"] == {arm: dict(install=100, uninstall=100) for arm in ("late", "intent")},
          "write count drift")
    return dict(result, **costs(new["runs"], current))


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
