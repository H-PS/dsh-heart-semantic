"""Recompute the public SLOTS16 dev assertions per row, leaving the 1.4.0 pin in force."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from scripts import research_support16 as replay
from s90_lanes.eval.dataset import read_rows

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/S08-slots16-r38.json"
PIN = "scripts/test_research_slots16.py"
WITNESS = "scripts.test_research_slots16.SlotTests.test_full_route_replay_and_unmatched_pool"
CURRENT = "s90-engine/1.12.0"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def misses(row, result):
    # Count gold roles on proposed but absent predicates without using the scorer.
    proposed = {tuple(e["predicate"]) for e in result["candidates"]}
    selected = {tuple(e["predicate"]) for e in result["events"]}
    return sum(len(e["roles"]) for e in row["gold"]["events"]
               if tuple(e["predicate"]) in proposed - selected)


def reconcile(rows, before, after, actual):
    check(all(type(pair) is tuple and len(pair) == 2 and
              all(type(n) is int and n >= 0 for n in pair) for pair in actual), "invalid counts")
    counts = []
    for row, a, b in zip(rows, before, after, strict=True):
        direct = (misses(row, a), misses(row, b))
        scored = tuple(replay.summary([row], [out])["role_misses"]["not_selected"] for out in (a, b))
        check(direct == scored, "scorer drift")
        counts.append(direct)
    check(counts == actual, "row attribution drift")
    return [sum(column) for column in zip(*counts, strict=True)]


def reject(row, a, b, candidates):
    try:
        replay.inspect([row], [a], [dict(b, candidates=candidates)])
    except RuntimeError as exc:
        if str(exc) == "predicate pool drift":
            return
        raise
    raise AssertionError("unmatched predicate pool admitted")


def audit(rows):
    before, after, per_row = [], [], []
    faults = Counter()
    for row in rows:
        a = replay.competition_only(row["turns"])
        b = replay.analyze_dialogue(row["turns"], {"mode": "candidate"})
        for out in (a, b):
            replay.check_route(out)
            check(out["engine_version"] == CURRENT and out["diagnostics"]["segment_decoder"]
                  == "rank:segment-empty", "unexpected version or decoder")
        before.append(a)
        after.append(b)
        study = replay.inspect([row], [a], [b])
        per_row.append((sum(study["old_not_selected"].values()), study["total"]["roles"]))
        choices = b["candidates"]
        for i in range(len(choices)):
            reject(row, a, b, choices[:i] + choices[i+1:])
            faults["drop"] += 1
        for i in range(1, len(choices)):
            if choices[i-1]["predicate"] != choices[i]["predicate"]:
                swapped = list(choices)
                swapped[i-1], swapped[i] = swapped[i], swapped[i-1]
                reject(row, a, b, swapped)
                faults["adjacent_swap"] += 1
    total = reconcile(rows, before, after, per_row)
    if per_row[0] == (0, 0):
        try:
            reconcile(rows, before, after, [(False, False), *per_row[1:]])
        except ValueError as exc:
            if str(exc) != "invalid counts":
                raise
            faults["boolean_pair"] += 1
        else:
            raise AssertionError("Boolean counters treated as zero")
    # Move one miss to a different dialogue without changing the aggregate.
    for arm in range(2):
        source = next((i for i, pair in enumerate(per_row) if pair[arm] > 0), None)
        if source is None:
            continue
        shifted = [list(pair) for pair in per_row]
        shifted[source][arm] -= 1
        shifted[(source + 1) % len(rows)][arm] += 1
        check([sum(column) for column in zip(*shifted, strict=True)] == total, "unbalanced fixture")
        try:
            reconcile(rows, before, after, list(map(tuple, shifted)))
        except ValueError as exc:
            if str(exc) != "row attribution drift":
                raise
            faults["balanced_shift"] += 1
        else:
            raise AssertionError("compensating row errors missed")
    return dict(rows=len(rows), not_selected=total, rejected=dict(faults),
                nonzero=[sum(n > 0 for n in column) for column in zip(*per_row, strict=True)],
                attribution_sha256=sha256(json.dumps(per_row).encode()).hexdigest())


def measure():
    from checks import s90_suite as suite

    manifest = suite.current()
    group = manifest["groups"]["slots"]
    paths = group["read_paths"]
    observed = suite.read_digest(paths, suite.file_hashes(paths))
    check([run["seed"] for run in group["runs"]] == list(suite.SEEDS)
          and all(run["read_sha256"] == observed for run in group["runs"]), "changed candidate inputs")
    check(group["target"] == "checks.test_s90_slots" and "scripts/research_support16.py" in paths
          and "checks/test_s90_slots.py" in paths and "s90_lanes/eval/data/dev/rows.jsonl" in paths,
          "missing current replay")
    sources = suite.file_hashes([PIN, "scripts/audit_slots_pin16.py", "scripts/research_slots16.py",
                                 "checks/s90_suite.py"])
    check(sources[PIN] == "7749bb7aa5d87a31e91507be7877fb0c5c7f29c6ab462551422290801f838c91",
          "legacy test changed")
    rows = read_rows("dev")
    try:
        replay.live(rows[0]["turns"])
    except RuntimeError as exc:
        if str(exc) != "expected 1.4.0 empty route":
            raise
    else:
        raise AssertionError("reassess legacy version gate")
    calibration = audit(rows[:3])
    full = audit(rows)
    check(calibration["not_selected"] == [0, 0] and calibration["rejected"]
          == dict(drop=36, adjacent_swap=33, boolean_pair=1),
          "calibration drift")
    check(full["rows"] == 80 and full["not_selected"] == [122, 91]
          and full["rejected"] == dict(drop=878, adjacent_swap=802, balanced_shift=2, boolean_pair=1),
          "dev drift")
    return dict(schema="s90.slots16.diagnostic.v1", scope="dev only", legacy=WITNESS,
                original_status="BLOCKED_VERSION", retired=False, checked_version=CURRENT,
                current_group=group["target"], observed_sha256=observed, source_sha256=sources,
                calibration=calibration, full=full)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    document = measure()
    raw = (json.dumps(document, sort_keys=True, indent=2) + "\n").encode()
    if args.check:
        check(OUTPUT.read_bytes() == raw, "archived pin evidence changed")
        print(document["original_status"], document["full"])
    else:
        sys.stdout.buffer.write(raw)
