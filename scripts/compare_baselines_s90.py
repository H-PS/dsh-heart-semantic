"""One dev-only comparison of original and train-refitted legacy controls.

The default command rechecks predictions without running models. An explicit
--run directory must be new. The production decoder and frozen scorer stay intact.
"""
import argparse
import json
from pathlib import Path

from s90_lanes.eval.dataset import DATA, read_rows
from s90_lanes.eval.recompute import cross_check, diagnostics, read_predictions
from s90_lanes.eval.run import DECODER, MODEL_B, digest, evaluate, protocol
from scripts.fit_baselines_s90 import MODELS, ROOT, TRAIN, write_json

REPORT = "BASELINES-4WAY.json"
PREDICTIONS = "baselines-dev"
DEFAULT = ROOT / "reports/s90-final/v3"
ORIGINAL = MODEL_B.parent
ARMS = {
    "s87": ("S87", [ORIGINAL / "S87.json"]),
    "s88": ("S88", [ORIGINAL / "S88.json"]),
    "s87_fit": ("S87-train", [MODELS / "link87.json"]),
    "s88_fit": ("S88-train", [MODELS / "fit88.json"]),
    "local_s89": ("local S89-train", [MODELS / "fit88.json", MODELS / "pred89/model.json"]),
    "external_b": ("S89-B", [MODEL_B]),
    "s90-integrated": ("S90-integrated", [MODEL_B]),
}
DEV = "e3eae4c6eee5803fb1cdbdc7fa255bc7958d272e9a9406e24647f89d511f6c72"
SCORER = "5dd46ce4cd9423f4061c03e5f36a3b63b84e8f581a663caffca8c2ba4ac639b6"


def inputs():
    rows = read_rows("dev")
    train = read_rows("train")
    meta = protocol("dev", rows)
    if (digest(DATA / "train/rows.jsonl"), meta["split_sha256"], meta["scorer_sha256"]) != (TRAIN, DEV, SCORER):
        raise ValueError("changed split or scorer")
    if ({r["family"] for r in rows} & {r["family"] for r in train}
            or {t["text"] for r in rows for t in r["turns"]} & {t["text"] for r in train for t in r["turns"]}):
        raise ValueError("shared family or turn")
    training = json.loads((MODELS / "training.json").read_text())
    if training["train_sha256"] != TRAIN:
        raise ValueError("different training split")
    original = json.loads((ORIGINAL.parent / "PROVENANCE.json").read_text())["files"]
    hashes = {}
    for _, paths in ARMS.values():
        for path in paths:
            expected = (original["models/" + path.name] if path.parent == ORIGINAL
                        else training["models"][path.relative_to(MODELS).as_posix()])
            if digest(path) != expected:
                raise ValueError("changed model")
            hashes[path.relative_to(ROOT).as_posix()] = expected
    return rows, dict(protocol=meta, train_sha256=TRAIN, models=hashes, extra_generation_calls=0)


def spec(key):
    if key in ("external_b", "s90-integrated"):
        return DECODER, key
    return "scripts.baseline_predictors:" + key, None


def run(folder):
    rows, report = inputs()
    folder.mkdir(exist_ok=False, parents=True)
    report["arms"] = []
    for key, (name, paths) in ARMS.items():
        predictor, route = spec(key)
        arm = evaluate(rows, name, predictor, route=route, models=paths,
                       predictions=folder / PREDICTIONS / (key + ".jsonl"))
        if arm["status"] != "RUN":
            raise ValueError("legacy comparison incomplete")
        arm["key"] = key
        report["arms"].append(arm)
    if inputs()[1]["models"] != report["models"]:
        raise ValueError("weights changed during measurement")
    write_json(folder / REPORT, report)


def verify(folder):
    rows, expected = inputs()
    report = json.loads((folder / REPORT).read_text())
    arms = report.pop("arms")
    for key in ("processor", "python", "platform"):
        expected["protocol"][key] = report["protocol"][key]
    if report != expected or [arm["key"] for arm in arms] != list(ARMS):
        raise ValueError("protocol or inventory mismatch")
    for arm in arms:
        key = arm["key"]
        name, paths = ARMS[key]
        predictor, route = spec(key)
        path = folder / PREDICTIONS / (key + ".jsonl")
        if (arm["status"] != "RUN" or arm["arm"] != name or arm["predictor"] != predictor
                or arm["route"] != (route or name) or digest(path) != arm["predictions_sha256"]):
            raise ValueError("mismatched prediction record")
        outputs = read_predictions(path)
        metrics = cross_check(rows, outputs)
        metrics["model_bytes"] = sum(p.stat().st_size for p in paths)
        if any(arm["metrics"][k] != v for k, v in metrics.items()):
            raise ValueError("independent count mismatch")
        pool_hits = 0
        for row in rows:
            result = outputs[row["id"]]
            pool = {(tuple(t["predicate"]), t["role"], tuple(t["span"])) for t in result["argument_candidates"]}
            pool_hits += sum((tuple(e["predicate"]), role, tuple(span)) in pool
                             for e in row["gold"]["events"] for role, span in e["roles"].items())
        if pool_hits != metrics["argument_oracle_hit"]:
            raise ValueError("oracle count mismatch")
        print(name, "VERIFIED", metrics["role_f1"], diagnostics(rows, outputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=Path)
    group.add_argument("--check", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.run:
        run(args.run)
    verify(args.run or args.check)
