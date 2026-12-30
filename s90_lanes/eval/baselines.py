"""Run the reviewed controls on dev only. The fifth arm is a weight ablation."""
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from s90_integrated import baselines as adapters

from .dataset import read_rows
from .recompute import cross_check, read_predictions
from .run import DECODER, MODEL_B, check_destination, digest, evaluate, markdown, protocol
from .worker import check_projection

ARMS = {
    "s88_original": "S88 original",
    "local_s89_fit88": "local S89 train (fit88)",
    "external_b": "S89-B",
    "s90-integrated": "S90-integrated",
    "local_s89_link87": "local S89 train (link87 control)",
}
B_SHA = "43d057962c1c197e95cd1e9ce616d9065ccb8769488448e7a3c20e98888db78f"
LEDGER = "artifacts/baselines_s90/training.json"
TRAIN = "9d577eecdd94c6c64d97dcc4ce9c0f1501ccc66361ce981daa41c9e9e7bb0c07"
DEV = "e3eae4c6eee5803fb1cdbdc7fa255bc7958d272e9a9406e24647f89d511f6c72"
SCORER = "5dd46ce4cd9423f4061c03e5f36a3b63b84e8f581a663caffca8c2ba4ac639b6"


def spec(key):
    if key in adapters.MODELS:
        return ("s90_integrated.baselines:" + key, None,
                {name: adapters.WEIGHTS[name] for name in adapters.MODELS[key]})
    if key not in ("external_b", "s90-integrated"):
        raise ValueError("unknown baseline")
    return DECODER, key, {MODEL_B.relative_to(adapters.ROOT).as_posix(): B_SHA}


def _files(expected):
    paths = [adapters.ROOT / name for name in expected]
    for path, checksum in zip(paths, expected.values(), strict=True):
        if path.resolve() != path or not path.is_file() or digest(path) != checksum:
            raise ValueError(f"missing or changed input: {path.name}")
    return paths


def inputs():
    _files({LEDGER: "21d760028e4f2f116f8cdaf3c80b3bcdaf8e089a8827806842257a9864012956",
            "s90_lanes/eval/data/train/rows.jsonl": TRAIN, "s90_lanes/eval/data/dev/rows.jsonl": DEV,
            "s90_lanes/eval/api.py": SCORER,
            "s90_integrated/decoder.py": "37e03556bb0e974f338117f0d2fdb67db21fbcf586271c95836025bda2b91667"})
    ledger = json.loads((adapters.ROOT / LEDGER).read_bytes())
    if ledger["train_sha256"] != TRAIN or any(
            ledger["models"][name] != adapters.WEIGHTS["artifacts/baselines_s90/" + name]
            for name in ("fit88.json", "link87.json", "pred89/model.json")):
        raise ValueError("unreviewed training inputs")
    return read_rows("dev")


def measure(rows, folder):
    arms = []
    for key, label in ARMS.items():
        predictor, route, weights = spec(key)
        path = folder / (key + ".jsonl")
        arm = evaluate(rows, label, predictor, route=route, models=_files(weights), predictions=path)
        if arm["status"] != "RUN":
            raise ValueError(f"{key} NOT_RUN: {arm['reason']}")
        arm.update(key=key, inference_inputs_sha256=weights)
        arms.append(arm)
    return arms


def _measurements(rows, metrics):
    def positive(value):
        return type(value) in (float, int) and isfinite(value) and value > 0

    def ordered(values):
        return all(map(positive, values)) and values == sorted(values)

    lengths = [len(row["turns"]) for row in rows]
    groups = Counter("2-4" if n <= 4 else "5-19" if n < 20 else "20+" for n in lengths)
    bands = metrics["cpu_by_length"]
    if (any(type(metrics[k]) is not int or metrics[k] <= 0
            for k in ("predictor_calls", "model_bytes", "peak_rss_bytes"))
            or metrics["predictor_calls"] != len(rows) or set(bands) != set(groups)
            or not all(positive(metrics[k]) for k in
                       ("cold_first_call_ms", "resolve_ms", "dialogues_per_wall_second"))):
        raise ValueError("invalid measurement or call count")
    for key, count in groups.items():
        band = bands[key]
        if (type(band["calls"]) is not int or band["calls"] != count
                or not ordered([band["p50_ms"], band["p95_ms"]])):
            raise ValueError("invalid length measurements")
    for clock in ("cpu", "wall"):
        total = metrics[clock + "_total_ms"]
        avg = metrics[clock + "_ms_per_turn"]
        if (not ordered([metrics[clock + "_ms_p" + p] for p in ("50", "95", "99")] + [total])
                or not positive(avg) or abs(total / sum(lengths) - avg) > .000001):
            raise ValueError("invalid baseline times")


def verify(rows, folder, arms):
    if [a["key"] for a in arms] != list(ARMS):
        raise ValueError("incomplete or reordered baselines")
    for arm in arms:
        key = arm["key"]
        predictor, route, weights = spec(key)
        path = folder / (key + ".jsonl")
        metrics = arm["metrics"]
        _measurements(rows, metrics)
        if (arm["status"] != "RUN" or arm["arm"] != ARMS[key] or arm["predictor"] != predictor
                or arm["route"] != (route or ARMS[key]) or arm["inference_inputs_sha256"] != weights
                or arm["predictions_sha256"] != digest(path)
                or metrics["model_bytes"] != sum(p.stat().st_size for p in _files(weights))):
            raise ValueError("mismatched baseline evidence")
        outputs = read_predictions(path)
        if list(outputs) != [row["id"] for row in rows]:
            raise ValueError("changed dialogue order")
        for output in outputs.values():
            check_projection(output)
        calculated = cross_check(rows, outputs)
        observed = {field: metrics[field] for field in calculated}
        if json.dumps(observed, sort_keys=True) != json.dumps(calculated, sort_keys=True):
            raise ValueError("baseline score mismatch")
    if arms[2]["predictions_sha256"] != arms[3]["predictions_sha256"]:
        raise ValueError("default no longer identical to B")


def run(destination: Path):
    check_destination(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    rows = inputs()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "comparison"
        stage.mkdir()
        report = dict(protocol=protocol("dev", rows), train_sha256=TRAIN, extra_generation_calls=0,
                      arms=measure(rows, stage))
        result = stage / "report.json"
        result.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        saved = json.loads(result.read_bytes())
        if saved != report or inputs() != rows:
            raise ValueError("incomplete report or changed protocol")
        verify(rows, stage, saved["arms"])
        (stage / "report.md").write_text(markdown(saved), encoding="utf-8")
        stage.rename(destination)
    for arm in report["arms"]:
        print(arm["key"], arm["status"], arm["metrics"]["role_f1"], arm["predictions_sha256"])
