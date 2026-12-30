"""Run frozen WINDOW83 stress first, then short dev, in one fresh process per arm."""
from collections import Counter
from functools import partial
import json
import os
from resource import RUSAGE_SELF, getrusage
import subprocess
import sys
from unittest.mock import patch

from scripts import audit_window83 as audit, simulate_window85 as simulation
from s90_integrated.schema import validate_turns
from s90_lanes.eval.dataset import read_rows
from s90_lanes.predicate import api, fusion, retention, window

ARMS = ("C", "T", "credit", "context", "clipped", "budget", *retention.ORDERS, "heap", "reserve")


_credit = window.predict
_pool = window._pool


def isolated_pool(turns, index):
    """Remove only the cross-boundary feature; keep absolute credits and replay."""
    if index > 0 and index == len(turns) - window.HORIZON:
        return _pool(turns[index:], 0)
    return _pool(turns, index)


def clipped(turns):
    offset = max(0, len(turns) - window.HORIZON)
    if offset:
        validate_turns(turns[:offset])
    rows, info = _credit(turns[offset:])
    return ([dict(row, span=[row["span"][0] + offset, *row["span"][1:]]) for row in rows],
            dict(info, first_turn=offset))


def budget_only(turns):
    clean = validate_turns(turns)
    first = max(0, len(clean) - window.HORIZON)
    groups = retention._rank_groups(clean, first)
    return retention._retain(groups, retention.allocate(groups), first, "budget")


def global_score(turns, *, order):
    clean = validate_turns(turns)
    suffix = clean[-window.HORIZON:]
    groups = retention._rank_groups(suffix)
    for group in groups:
        group.sort(key=lambda item: (-item["score"], item["span"]))
    counts = simulation.allocate(order, [[item["score"] for item in group] for group in groups])
    return retention._retain(groups, counts, len(clean) - len(suffix), order)


def development(arm, method):
    rows = read_rows("dev")
    totals, domains, families, timings, geometries = Counter(), {}, {}, [], []
    for row in rows:
        lines = [audit.Line(turn["speaker"], turn["text"], "dev", ()) for turn in row["turns"]]
        if len(lines) > window.HORIZON:
            raise ValueError("short dev protocol changed")
        snapshot, elapsed, errors = audit.query(arm, method, lines)
        if errors:
            raise RuntimeError(dict(errors))
        timings.append(elapsed)
        geometries.append(sorted(snapshot))
        expected = {tuple(event["predicate"]) for event in row["gold"]["events"]}
        hits = len(expected.intersection(snapshot))
        counts = dict(dialogues=1, probes=len(expected), hits=hits, unique=len(snapshot),
                      candidates=sum(map(len, snapshot.values())), empty=int(not expected),
                      empty_with_candidates=int(not expected and bool(snapshot)))
        totals.update(counts)
        domains.setdefault(row["domain"], Counter()).update(counts)
        families.setdefault(row["family"], Counter()).update(counts)
    return dict(split="dev", sha256=audit.digest(rows), geometry_sha256=audit.digest(geometries),
                totals=totals, domains=domains, families=families, timing=audit.costs(timings),
                peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)


def supply(observations):
    """Decompose losses outside the timed path, verifying the exact retained set."""
    totals, feasible, by_size = Counter(), Counter(), {}
    for name, lines in audit.corpus().items():
        for size in audit.MAIN:
            first = max(0, size - window.HORIZON)
            groups = retention._rank_groups(audit.inputs(lines[first:size]))
            available = {(index, *item["span"][1:]) for index, group in enumerate(groups, first)
                         for item in group}
            selected, info = retention._retain(groups, retention.allocate(groups), first, "oldest")
            kept = set(audit.geometry(selected, lines[:size]))
            record = observations[name][size]
            if audit.digest(sorted(kept)) != record["geometry_sha256"]:
                raise RuntimeError("diagnostic differs from measured geometry")
            expected = audit.probes(lines, size)
            per_turn = sum(min(len(entry.targets), fusion._PER_TURN) for entry in lines[first:size])
            counts = dict(sections=1, probes=len(expected), hits=len(kept & expected),
                          missing=len(expected - available), quota_loss=len((expected & available) - kept),
                          ceiling=min(window.CAPACITY, per_turn), oracle=min(window.CAPACITY, len(expected & available)),
                          trimmed=info["trimmed"], active_trimmed=info["active_trimmed"])
            totals.update(counts)
            if record["quality"]["feasible_sections"]:
                feasible.update(counts)
            by_size.setdefault(size, Counter()).update(counts)
    return dict(totals=totals, feasible=feasible, by_size=by_size)


def measure(arm):
    if arm in ("C", "T"):
        result = audit.worker(arm)
        dev = development(arm, api.predict_consensus_candidates)
    else:
        methods = dict(credit=_credit, context=_credit, budget=budget_only, clipped=clipped,
                       heap=partial(global_score, order="heap"), reserve=partial(global_score, order="reserve"))
        methods.update({order: partial(retention.predict, order=order) for order in retention.ORDERS})
        method = methods[arm]
        pool = isolated_pool if arm == "context" else _pool
        with patch.object(window, "predict", method), patch.object(window, "_pool", pool):
            result = audit.worker("W")
            dev = development("W", method)
        if arm == "oldest":
            result["supply"] = supply(result["observations"])
    result.update(arm=arm, dev=dev)
    return result


def study():
    if (window.CAPACITY, window.HORIZON) != (audit.CAP, audit.HORIZON) or (
            simulation.CAP, simulation.WIDTH, simulation.PER_TURN) != (audit.CAP, audit.HORIZON, fusion._PER_TURN):
        raise RuntimeError("incompatible window protocol")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="0")
    groups = {}
    for arm in ARMS:
        command = [sys.executable, "-B", "-m", "scripts.study_retention85", arm]
        groups[arm] = json.loads(subprocess.check_output(command, cwd=audit.ROOT, env=env))
    return summarize(groups)


def family_counts(records):
    """Each trajectory stays intact across overlapping prefixes."""
    families = {}
    for name, sections in records.items():
        counts = Counter()
        for record in sections.values():
            counts.update(record.get("quality", {}))
        families[name] = counts
    return families


def leave_one_out(families, reference):
    """Recompute pooled probe recall gaps, never average family percentages."""
    if families.keys() != reference.keys() or any(
            item["probes"] != reference[name]["probes"] for name, item in families.items()):
        raise ValueError("unaligned family probes")
    probes = sum(item["probes"] for item in families.values())
    gains = {name: item["hits"] - reference[name]["hits"] for name, item in families.items()}
    net = sum(gains.values())
    folds = {}
    for name, item in families.items():
        n, delta = probes - item["probes"], net - gains[name]
        folds[name] = dict(probes=n, hit_delta=delta, recall_delta=delta / n if n else None)
    return dict(by_family_hit_delta=gains, hit_delta=net, without=folds)


def summarize(groups):
    """Reduce worker observations without mutating the independent input records."""
    groups = {key: dict(group) for key, group in groups.items()}
    if set(groups) != set(ARMS) or any(group["arm"] != key for key, group in groups.items()):
        raise RuntimeError("missing or mislabeled arm")
    if len({group["dev"]["sha256"] for group in groups.values()}) != 1:
        raise RuntimeError("dev split changed between workers")
    gates = {name: audit.gates(dict(W=group, C=groups["C"], T=groups["T"]))
             for name, group in groups.items() if name not in ("C", "T")}
    for group in groups.values():
        records = group.pop("observations")
        if set(records) != set(audit.STORIES) or any(
                {int(i) for i, section in sections.items() if "quality" in section} != set(audit.MAIN)
                for sections in records.values()):
            raise RuntimeError("incomplete trajectory observations")
        group["families"] = family_counts(records)
        if sum(group["families"].values(), Counter()) != Counter(group["totals"]):
            raise RuntimeError("family counts disagree with totals")
        group["geometry_sha256"] = audit.digest({name: {size: record["geometry_sha256"]
                                                        for size, record in sections.items()}
                                                 for name, sections in records.items()})
    for group in groups.values():
        for name in ("credit", "T"):
            reference = groups[name]
            group["vs_" + name] = dict(
                dev=leave_one_out(group["dev"]["families"], reference["dev"]["families"]),
                stress=leave_one_out(group["families"], reference["families"]),
                stress_by_load=leave_one_out(group["by_load"], reference["by_load"]))
    return dict(fixture=audit.manifest(audit.corpus()), policy=retention.POLICY, arms=groups,
                gates=gates, python=sys.version.split()[0], generative_calls=0, threads=1, order=ARMS)


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1:] not in ([arm] for arm in ARMS):
        raise SystemExit("unknown arm")
    print(json.dumps(measure(sys.argv[1]) if sys.argv[1:] else study(),
                     sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
