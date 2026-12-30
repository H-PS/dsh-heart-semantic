"""Replay train/dev only. Test the history ceiling before permitting a fit."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from tempfile import NamedTemporaryFile
from time import perf_counter_ns, process_time_ns

from threadpoolctl import threadpool_limits

from s90_lanes.eval.api import score_all
from scripts.m3_graph import replay
from scripts.study_link84 import expected_roles, history, indexed, keys, recount
from scripts.study_supply93 import digest, inputs


ROOT = Path(__file__).resolve().parents[1]
PARENTS = {
    "smoke": "535eb6512f3f83219db2e8cfe2c79f711c8c4c4f5e76dd8214021b81f5bab9f8",
    "train": "8e505d2a1dc1fab69021488bf7bc0d1ac11bb7075aa090046f286f28a5fa8a80",
    "dev": "88e30857be0a8054028296c611f2d16d3d2af187062762ad0df0735cb1e44ac9",
}


def quantiles(values):
    ordered = sorted(values)
    return {f"p{pct}": ordered[ceil(pct * len(values) / 100) - 1] for pct in (50, 95, 99)}


def ceiling(rows, scenes):
    """Optimistic: ignore mutual exclusion between legal edges, but not hard source gates."""
    families = defaultdict(Counter)
    for row, scene in zip(rows, scenes, strict=True):
        parent = scene.parent
        truth = history(expected_roles(indexed(row["gold"]["events"])))
        actual = history(keys(parent["triples"]))
        pool = history(keys(parent["argument_candidates"]))
        events = indexed(parent["events"])
        legal = {edge.key for edge in scene.edges}
        if len(legal) != len(scene.edges) or any(pred not in events for pred, _, _ in legal):
            raise ValueError("duplicate edge or missing target")
        miss = truth - actual
        families[row["family"]].update(
            gold=len(truth), predicted=len(actual), hit=len(actual & truth),
            absent_predicate=sum(pred not in events for pred, _, _ in miss),
            absent_argument=sum(key[0] in events and key not in pool for key in miss),
            rejected_in_pool=sum(key[0] in events and key in pool for key in miss),
            correct_removed=len((actual & truth) - legal), false_removed=len((actual - truth) - legal),
            viable_existing=len(miss & pool & legal), viable_new=len((miss & legal) - pool),
            upper=len(truth & legal), gain=len(truth & legal) - len(truth & actual))
    totals = Counter()
    for counts in families.values():
        if (counts["gold"] != sum(counts[key] for key in (
                "absent_predicate", "absent_argument", "rejected_in_pool", "hit"))
                or counts["gain"] != counts["viable_existing"] + counts["viable_new"] - counts["correct_removed"]):
            raise ValueError("history conservation failure")
        totals.update(counts)
    positive = sum(counts["gain"] > 0 for counts in families.values())
    omit = {family: round((totals["gain"] - counts["gain"]) / (totals["gold"] - counts["gold"]), 8)
            for family, counts in families.items() if counts["gold"] < totals["gold"]}
    possible = (totals["gold"] > 0 and 50 * totals["gain"] >= totals["gold"] and positive >= 3
                and len(omit) == len(families) and min(omit.values()) >= 0)
    return dict(totals=totals, families=families, gaining_families=positive, omit_delta_recall=omit,
                optimistic_history_gate=possible)


def observe(split, rows):
    scenes, times, gates, records = [], [], Counter(), []
    start = perf_counter_ns()
    for row in rows:
        before = process_time_ns()
        scene = replay(row["turns"])
        times.append(round((process_time_ns() - before) / 1e6, 6))
        scenes.append(scene)
        gates.update(scene.counts)
        records.append([(edge.key, edge.origin.source.fingerprint, edge.target.source.fingerprint,
                         edge.origin.topic, edge.target.topic, edge.introduced) for edge in scene.edges])
    elapsed = (perf_counter_ns() - start) / 1e9
    parents = [scene.parent for scene in scenes]
    fingerprint = digest(parents)
    if fingerprint["sha256"] != PARENTS[split]:
        raise ValueError(f"prefix parent drift: {split}")
    score = score_all(rows, parents)
    counts = recount(rows, parents, score)
    bound = ceiling(rows, scenes)
    for field in ("gold", "predicted", "hit"):
        if bound["totals"][field] != counts["historical_role_" + field]:
            raise ValueError("scorer and reachability disagree")
    summary = dict(input=digest(rows), parent=fingerprint, graph=digest(records), gates=gates,
                   ceiling=bound, score=score, counts=counts,
                   measurement=dict(dialogues=len(rows), prefixes=sum(len(row["turns"]) for row in rows),
                                    cpu_ms=quantiles(times), first_dialogue_cpu_ms=times[0],
                                    wall_s=round(elapsed, 6), dialogues_per_s=round(len(rows) / elapsed, 4)))
    return summary, scenes


def run(smoke):
    train, dev, _ = inputs()
    splits = {"smoke": [train[index] for index in (0, 60, 145)]} if smoke else {"train": train, "dev": dev}
    reports, scenes = {}, {}
    with threadpool_limits(limits=1):
        for split, rows in splits.items():
            reports[split], scenes[split] = observe(split, rows)
    paths = ["scripts/m3_graph.py", "scripts/study_m3_105.py", "s90_lanes/eval/api.py",
             "s90_lanes/argument/link.py", "s90_lanes/argument/transfer57.py", "s90_lanes/joint/api.py",
             "s90_lanes/eval/data/train/rows.jsonl", "s90_lanes/eval/data/dev/rows.jsonl"]
    decision = "smoke" if smoke else ("fit_allowed" if reports["dev"]["ceiling"]["optimistic_history_gate"]
                                      else "structural_stop")
    return dict(mechanism="M3-105", decision=decision, parent="b5b54cf:s90-engine-modal:last-turn-per-prefix",
                raw_sha256={path: sha256((ROOT / path).read_bytes()).hexdigest() for path in paths},
                splits=reports, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, generation_calls=0)


def publish(result, path):
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    temp = Path(handle.name)
    check = json.loads(temp.read_bytes())
    if not check["splits"] or digest(check) != digest(result):
        raise ValueError("report round trip failed")
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = run(args.smoke)
    if args.out:
        publish(report, args.out)
    print(report["decision"], report["peak_rss_kib"])
    for name, data in report["splits"].items():
        print(name, data["ceiling"]["totals"], data["ceiling"]["gaining_families"], data["gates"], data["measurement"])
