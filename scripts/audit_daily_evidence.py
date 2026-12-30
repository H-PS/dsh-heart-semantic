"""Record a paired daily run or verify its membership and inputs against today's suite."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from checks import s90_daily as daily
from checks import s90_suite as suite
from checks.s90_suite import require
from scripts import audit_slots_continuity as slots
from scripts.audit_slots_rotation import encoded
from scripts.export_s90_matrix import ROOT as REPORTS, publish_json


def validate(doc, measured):
    groups = doc["groups"]
    tests = sorted(t for g in groups.values() for t in g["runs"][0]["tests_ms"])
    paths = sorted({p for g in groups.values() for p in g["read_paths"]})
    require(len(tests) == len(set(tests)) == doc["counts"]["core"] + doc["counts"]["affected"],
            "manifest method count")
    evidence = dict(groups=len(groups), tests=len(tests), files=len(paths),
                    tests_sha256=suite.digest(json.dumps(tests).encode()),
                    read_sha256=suite.read_digest(paths, doc["inputs"]))
    require(type(measured) is list and len(measured) == len(suite.SEEDS), "seed count")
    for index, (pair, seed) in enumerate(zip(measured, suite.SEEDS, strict=True)):
        require(type(pair) is list and len(pair) == 2, "missing mode")
        for row, workers in zip(pair, ((3, 1) if index % 2 else (1, 3)), strict=True):
            require(type(row) is dict and set(row) == {"seed", "evidence", "wall_ms", "workers_ms"}
                    and type(row["seed"]) is int and row["seed"] == seed
                    and type(row["workers_ms"]) is list and len(row["workers_ms"]) == workers,
                    "seed or worker order")
            require(all(type(t) in (int, float) and isfinite(t) and t > 0
                        for t in [row["wall_ms"], *row["workers_ms"]]), "invalid cost")
            require(encoded(row["evidence"]) == encoded(evidence), "wrong evidence")
    return evidence


def inputs(doc):
    archive = REPORTS / "v3" / f'S08-slots16-{doc["commit"][:12]}.json'
    expected = slots.measure()
    raw = archive.read_bytes()
    require(expected["suite_commit"] == doc["commit"] and raw == encoded(expected),
            "stale SLOTS16 comparison")
    paths = [suite.STEM.with_suffix(s) for s in (".txt", ".json")]
    paths += [*(Path(m.__file__) for m in (suite, daily, slots)), Path(__file__)]
    pinned = {p.relative_to(suite.ROOT).as_posix(): suite.digest(p.read_bytes()) for p in paths}
    pinned[archive.relative_to(suite.ROOT).as_posix()] = suite.digest(raw)
    return pinned


def audit(write):
    doc = suite.current()
    path = REPORTS / "v3" / f'S08-daily-{doc["commit"][:12]}.json'
    pinned = inputs(doc)
    if write:
        require(not path.exists(), "daily comparison already recorded")
        measured = daily.compare(doc)
    else:
        raw = path.read_bytes()
        measured = json.loads(raw)["measured"]
    evidence = validate(doc, measured)
    data = encoded(dict(suite_commit=doc["commit"], measured=measured, inputs=pinned))
    require(suite.current() == doc and all(suite.digest((suite.ROOT/name).read_bytes()) == value
                                           for name, value in pinned.items()), "late input drift")
    if write:
        publish_json(path, data, create_only=True)
    else:
        require(raw == data, "changed record or inputs")
    require(path.read_bytes() == data, "daily publication drift")
    times = [median(r["wall_ms"] for pair in measured for r in pair if len(r["workers_ms"]) == k)
             for k in (1, 3)]
    print(path.name, evidence["groups"], evidence["tests"], evidence["files"], times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="execute the six runs, then archive")
    mode.add_argument("--check", action="store_true", help="verify recorded measurements without retiming")
    audit(parser.parse_args().write)
