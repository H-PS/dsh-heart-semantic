"""Build isolated legacy controls from the project train split only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from baselines.s89_b.engine import Engine, triples_for
from s90_lanes.eval.dataset import DATA, read_rows, stats
from s90_lanes.eval.run import digest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "artifacts/baselines_s90"
TRAIN = "9d577eecdd94c6c64d97dcc4ce9c0f1501ccc66361ce981daa41c9e9e7bb0c07"


def prepare(rows):
    """Align the original triples protocol to UTF-16 project training dialogues."""
    frontend = Engine(raw=True)
    data = dict(input=[], gold=[], base=[])
    for row in rows:
        turns = row["turns"]
        events = [dict(e, confidence=1) for e in row["gold"]["events"]]
        data["input"].append(dict(turns=turns))
        data["gold"].append(dict(triples=triples_for(events, legacy=True)))
        data["base"].append(dict(triples=frontend.run(turns)[0]["triples"]))
    return data


def fit88(data, dest):
    """Reuse fit88's extractor and objective without padding to its old CLI sizes."""
    from fit88 import train
    joint = train.load_joint_module()
    deps = joint.load_dependencies(ROOT)
    model = train.load_json(dest / "link87.json")
    slots, names = train.collect_slots(data["input"], data["gold"], data["base"], joint,
                                       deps, joint.JointModel(model), rows=range(len(data["input"])))
    pairs = train.build_pairs(slots, names)
    if not pairs["counts"]["hist_pairs"]:
        raise ValueError("no historical training pairs")
    weights = train.fit_pairwise_logistic(pairs["margins"], pairs["diffs"], pairs["weights"])
    learned = {k: 0.0 if abs(w) < 1e-15 else float(w) for k, w in zip(names, weights, strict=True)}
    model["joint"] = dict(m88_bias=0.0, m88_fallback_weight=0.0, m88_weights=learned)
    write_json(dest / "fit88.json", model)
    return dict(slots=len(slots), features=len(names), pairs=pairs["counts"])


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        print(json.dumps(value, sort_keys=True, indent=2, allow_nan=False), file=stream)


def fit(dest):
    if digest(DATA / "train/rows.jsonl") != TRAIN:
        raise ValueError("changed train split")
    rows = read_rows("train")
    data = prepare(rows)
    dest.mkdir(exist_ok=False, parents=True)
    meta = dict(train_sha256=digest(DATA / "train/rows.jsonl"), counts=stats(rows),
                input_protocol="raw A triples, actor and theme", inputs={})
    with TemporaryDirectory() as temp:
        paths = {}
        for key, records in data.items():
            path = Path(temp) / f"{key}.jsonl"
            with path.open("x", encoding="utf-8") as out:
                for record in records:
                    print(json.dumps(record, ensure_ascii=False), file=out)
            meta["inputs"][key] = digest(path)
            paths[key] = path
        shared = ["--input", paths["input"], "--gold", paths["gold"]]
        env = dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        for script, args in (
                ("link87", ["--base", paths["base"], "--out", dest / "link87.json"]),
                ("pred89", ["--output-dir", dest / "pred89"])):
            subprocess.run([sys.executable, "-B", ROOT / script / "train.py", *shared, *args],
                           check=True, env=env)
    meta["fit88"] = fit88(data, dest)
    meta["models"] = {name: digest(dest / name)
                      for name in ("link87.json", "fit88.json", "pred89/model.json")}
    write_json(dest / "training.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=MODELS, help="must be a new directory")
    print(json.dumps(fit(parser.parse_args().dest.resolve()), indent=2))
