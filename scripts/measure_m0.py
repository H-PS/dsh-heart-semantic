"""M0 train/dev measurement of the unchanged B route.

The script observes B's real proposal, slot extraction, selected pool and event
stages without changing decoder weights, thresholds or route behavior. It never
reads HOLDOUT and refuses to use final triples as candidate evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scripts.m0_trace import capture, observe_scene
from baselines.s89_b.ranker import Ranker
from s90_integrated import decoder
from s90_integrated.schema import ROLES, span_key
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.api import score_all
from s90_lanes.eval.worker import project

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEV_PREDICTIONS = ROOT / "reports/s90-final/v3/baselines-dev/external_b.jsonl"
DEFAULT_BASELINES = ROOT / "reports/s90-final/v3/BASELINES-4WAY.json"
COMPAT_ROLES = ("actor", "theme", "experiencer", "time", "result")
TRAIN_SHA = "5ed2c489721d23a5f42300fc4e8d07f9ca2906b79517b4f8e1ec709d7ce4dbc8"
STAGES = (
    "predicate_proposal", "untrimmed_argument", "fixed_slot", "source_filter",
    "cropped_pool", "winning_event", "final_triple",
)


def _triple(predicate, role, span):
    return span_key(predicate), str(role), span_key(span)


def _jsonl_digest(records):
    raw = b"".join(
        (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        for record in records
    )
    return sha256(raw).hexdigest(), raw


def _file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _family_digest(rows):
    values = sorted((row["id"], row["family"]) for row in rows)
    return sha256(json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _read_predictions(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("duplicate prediction id")
    return records, {record["id"]: record["result"] for record in records}


def _normalise(turns, raw, pools):
    return decoder._normalise_b(raw, pools, turns, mode="primary")


def _gold_triples(row):
    return {
        _triple(event["predicate"], role, span)
        for event in row["gold"]["events"]
        for role, span in event["roles"].items()
    }


def _coverage(scenes, roles, condition="all_gold"):
    counts = Counter()
    for gold, scene in scenes:
        subset = {t for t in gold if t[1] in roles}
        if condition in ("predicate_offered", "winning_event"):
            predicates = scene["offered" if condition == "predicate_offered" else "selected"]
            subset = {t for t in subset if t[0] in predicates}
        elif condition == "cropped_pool":
            subset &= scene["pool"]
        counts["gold"] += len(subset)
        for key in ("pool", "observed", "all_branches", "final"):
            counts[key] += len(subset.intersection(scene[key]))
    size = counts["gold"]

    def rate(key):
        return round(counts[key] / size, 6) if size else None

    return dict(gold=size, pool_hit=counts["pool"], pool_coverage=rate("pool"),
                winning_with_fixed_hit=counts["observed"], winning_with_fixed_coverage=rate("observed"),
                any_path_hit=counts["all_branches"], any_path_coverage=rate("all_branches"),
                final_hit=counts["final"], final_recall=rate("final"))


def _fingerprint(split, records, stored):
    generated_sha, _ = _jsonl_digest(records)
    if stored is not None:
        stored_records, _ = _read_predictions(stored)
        expected = {arm["key"]: arm["predictions_sha256"]
                    for arm in json.loads(DEFAULT_BASELINES.read_text())["arms"]}
        if _file_digest(stored) != expected["external_b"] or expected["external_b"] != expected["s90-integrated"]:
            raise ValueError("stored default prediction digest differs from BASELINES-4WAY")
        if stored_records != records or expected["external_b"] != generated_sha:
            raise ValueError("generated default prediction fingerprint changed")
        return dict(stored_sha=expected["external_b"], generated_sha=generated_sha, unchanged=True)
    if split == "train":
        if generated_sha != TRAIN_SHA:
            raise ValueError("train projection differs from M0 v1")
        return dict(stored_sha=TRAIN_SHA, generated_sha=generated_sha, unchanged=True)
    return None


def measure(split, rows, ranker, limit=None, stored=None):
    if split not in ("train", "dev") or (limit is not None and limit < 1):
        raise ValueError("expected train/dev and a positive optional limit")
    selected = rows[:limit] if limit else rows
    records, scenes, trace_rows, miss_records = [], [], [], []
    misses, totals, outside, outside_correct = Counter(), Counter(), Counter(), Counter()
    for row in selected:
        turns = row["turns"]
        raw, pools, captures = capture(turns, ranker)
        result = project(_normalise(turns, raw, pools))
        scene = observe_scene(turns, result, raw, captures)
        records.append(dict(id=row["id"], result=result))
        gold = _gold_triples(row)
        scenes.append((gold, scene))
        pool, final = scene["pool"], scene["final"]
        totals.update(predicate_proposals=len(scene["offered"]), untrimmed_inputs=len(scene["pre"]),
                      source_gates=2 * len(captures),
                      blocked_gates=sum(g["blocked"] for item in captures for g in item["source_filter"].values()),
                      fixed_slots=sum(len(item["fixed"]) for item in captures),
                      winning_fixed_slots=len(scene["observed"]) - len(pool),
                      cropped_pool=len(pool), winning_events=len(scene["selected"]), final_triples=len(final))
        for triple in sorted(gold - final):
            if triple[0] not in scene["offered"]:
                reason = "no_candidate"
            elif triple[0] not in scene["selected"]:
                reason = "not_selected"
            elif triple not in pool:
                reason = "no_argument"
            else:
                reason = "wrong_choice"
            misses[reason] += 1
            miss_records.append(dict(id=row["id"], triple=triple, reason=reason,
                                     any_path=triple in scene["all_branches"],
                                     winning_with_fixed=triple in scene["observed"]))
        for triple in final - pool:
            if scene["observed"][triple]["origin"] != "fixed":
                raise ValueError("non-fixed role outside pool")
            outside[triple[1]] += 1
            if triple in gold:
                outside_correct[triple[1]] += 1
        trace_rows.append(dict(
            id=row["id"], family=row["family"], turns_sha256=_jsonl_digest(turns)[0],
            speakers=[turn["speaker"] for turn in turns], proposals=sorted(scene["offered"]),
            branches=captures, winning_events=sorted(scene["selected"]), cropped_pool=sorted(pool),
            final=[dict(triple=t, **scene["observed"][t]) for t in sorted(final)]))
    generated_sha, _ = _jsonl_digest(records)
    fingerprint = _fingerprint(split, records, stored) if limit is None else None
    score = score_all(selected, [record["result"] for record in records])
    fn = score["role_gold"] - score["role_hit"]
    if sum(misses.values()) != fn or misses != Counter(score["role_misses"]):
        raise ValueError(f"four miss buckets disagree with scorer: {misses} vs {score['role_misses']}")
    table = {role: _coverage(scenes, {role}) for role in sorted(ROLES)}
    conditional = {name: _coverage(scenes, ROLES, name) for name in
                   ("all_gold", "predicate_offered", "winning_event", "cropped_pool")}
    if conditional["all_gold"]["pool_hit"] != score["argument_oracle_hit"]:
        raise ValueError("legacy oracle disagrees with scorer")
    return dict(
        split=split, samples=len(selected), generated_prediction_sha256=generated_sha,
        fingerprint=fingerprint, score={key: score[key] for key in
                                        ("predicate_candidates_hit", "predicate_candidates_gold", "argument_oracle_hit",
                                         "argument_oracle_gold", "argument_oracle_coverage", "role_hit", "role_gold",
                                         "role_predicted", "role_f1", "role_misses")},
        miss_buckets=dict(misses), fn=fn, unexplained_difference=fn - sum(misses.values()),
        outside_pool=dict(total=sum(outside.values()), by_role=dict(sorted(outside.items())),
                          correct_total=sum(outside_correct.values()),
                          correct_by_role=dict(sorted(outside_correct.items())), fixed_slot_total=sum(outside.values())),
        stages=dict(totals=dict(totals), final_untraced=[], names=list(STAGES),
                    source_filter_status="argument_options inputs, blocked flag and retained options per branch",
                    individual_rejection_reason=None, before_noun_extraction="unsupported"),
        traces=trace_rows, miss_records=miss_records,
        roles={"compatibility_5": {role: table[role] for role in COMPAT_ROLES}, "schema_9": table},
        coverage={"compatibility_5": _coverage(scenes, COMPAT_ROLES), "schema_9": conditional["all_gold"]},
        conditional=conditional,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "dev"), action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    splits = args.split or ["train", "dev"]
    ranker = Ranker.load()
    report = dict(schema="s90.m0.measurement.v2", route="external_b", mode="primary",
                  source_version=dict(commit=decoder.EXTERNAL_B_COMMIT, artifact="baselines/s89_b"),
                  model="baselines/s89_b/models/B.json", scorer="s90_lanes.eval.api.score_all",
                  generation_calls=0, roles=list(sorted(ROLES)),
                  binding=dict(encoding="UTF-16", span="half-open", scope="dialogue row and family",
                               code={name: _file_digest(ROOT / name) for name in (
                                   "scripts/measure_m0.py", "scripts/m0_trace.py", "s90_integrated/decoder.py",
                                   "s90_integrated/schema.py", "s90_lanes/eval/api.py", "s90_lanes/eval/worker.py",
                                   "baselines/s89_b/scope.py",
                                   "baselines/s89_b/engine.py", "baselines/s89_b/lattice.py",
                                   "baselines/s89_b/memory.py", "baselines/s89_b/ranker.py")},
                               model_sha256=_file_digest(ROOT / "baselines/s89_b/models/B.json"),
                               scorer_sha256=_file_digest(ROOT / "s90_lanes/eval/api.py")),
                  inputs={})
    for split in splits:
        rows = read_rows(split)
        report["inputs"][split] = dict(rows=len(rows), families=len({r["family"] for r in rows}),
                                        rows_sha256=_file_digest(ROOT / "s90_lanes/eval/data" / split / "rows.jsonl"),
                                        family_sha256=_family_digest(rows))
        report[split] = measure(split, rows, ranker, args.limit,
                                DEFAULT_DEV_PREDICTIONS if split == "dev" else None)
    text = json.dumps(report, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        check = json.loads(temporary.read_text(encoding="utf-8"))
        for split in splits:
            data = check[split]
            if not data["samples"] or len(data["traces"]) != data["samples"] or len(data["miss_records"]) != data["fn"]:
                raise RuntimeError("incomplete M0 report")
        temporary.replace(args.output)
    print(text, end="")


if __name__ == "__main__":
    main()
