"""Reconcile two pinned *prediction* projections with the published M0 audit.

No input reader, gold, scorer, model execution or selectable dataset path.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "reports/s90-final/v3/holdout-20261228-0559-9877967/predictions"
PREDICTION_SHA = "596038c0c45edc9416cda39855aa86ffb51e194338741f2a8fa5f403d64e2778"
# Algorithm identity in the external audit, including both slot assignment and projection.
SOURCE = {
    "baselines/s89_b/engine.py": "c1c6394add67b3f8053d9018b0fa80d8851ea40a735c30143553dfe6cc1447e7",
    "baselines/s89_b/memory.py": "35df959843bef171b7c655c8f28098765463d9f0152c6ce9a6c78d1d4f5fc14e",
    "s90_integrated/decoder.py": "37e03556bb0e974f338117f0d2fdb67db21fbcf586271c95836025bda2b91667",
}


def _coordinates(item):
    return tuple(item["predicate"]), item["role"], tuple(item["span"])


def summarize(records):
    seen = set()
    outside = Counter()
    outside_source = Counter()
    outputs = candidates = 0
    for row in records:
        if row["id"] in seen:
            raise ValueError("duplicate scene")
        seen.add(row["id"])
        result = row["result"]
        triples = {_coordinates(t) for t in result["triples"]}
        pool = {_coordinates(t) for t in result["argument_candidates"]}
        arguments = {(tuple(e["predicate"]), a["role"], tuple(a["span"]))
                     for e in result["events"] for a in e["arguments"]}
        if arguments != triples:
            raise ValueError("event arguments differ from projection")
        if any(role not in {"actor", "theme", "experiencer"} for _, role, _ in pool):
            raise ValueError("unexpected B option role")
        for pred, role, span in triples - pool:
            if role not in {"time", "result"} or pred[0] != span[0]:
                raise ValueError("outside role is not a local fixed slot")
            if role == "time":
                if span[2] > pred[1]:
                    raise ValueError("time fixed slot is not before its predicate")
                outside_source["fixed_slot.time_before_predicate"] += 1
            else:
                if span[1] != pred[2]:
                    raise ValueError("result fixed slot is not after its predicate")
                outside_source["fixed_slot.result_after_predicate"] += 1
            outside[role] += 1
        outputs += len(triples)
        candidates += len(pool)
    unexplained = sum(outside.values()) - sum(outside_source.values())
    return dict(scenes=len(seen), predicted_distinct_per_scene_sum=outputs,
                pool_distinct_per_scene_sum=candidates, predicted_outside_reported_pool=sum(outside.values()),
                outside_by_role=dict(outside), outside_source=dict(outside_source),
                unexplained_outside=unexplained)


def audit():
    for file, digest in SOURCE.items():
        if sha256((ROOT / file).read_bytes()).hexdigest() != digest:
            raise ValueError("historical implementation differs: " + file)
    arms = {}
    for key in ("external_b", "s90-integrated"):
        data = (BASE / (key + ".jsonl")).read_bytes()
        if sha256(data).hexdigest() != PREDICTION_SHA:
            raise ValueError("archive projection differs: " + key)
        arms[key] = dict(sha256=PREDICTION_SHA, **summarize(json.loads(line) for line in data.splitlines()))
    return dict(schema="s90.m0.archive.v1", directory=str(BASE.relative_to(ROOT)), source_sha256=SOURCE,
                scope="archived projections only; fixed origin by exhaustive code paths, not runtime traces",
                holdout_archived_prediction_consistency=arms)


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, indent=2, sort_keys=True))
