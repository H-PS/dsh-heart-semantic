"""Complete only the unsaved phase-four arms. See frozen67/RECOVERY.md."""
from __future__ import annotations

import json
import os
from pathlib import Path

from scripts import replay_s90 as replay
from s90_lanes.eval import compare_arms as compare, run
from s90_lanes.eval.dataset import DATA, HOLDOUT_SHA256, read_rows
from s90_lanes.eval.recompute import cross_check, read_predictions
from s90_lanes.eval.worker import check_projection

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/s90-final/v3/frozen67"
PINS = {
    "inputs.sha256": "0c0692f816ea281af7369db873b529553c0365109450051742c8359d105724c1",
    "dev.json": "8f0ca8c1079be128621114d6604e1c8d866c38fe08854b37c468bebcde94547a",
    "PROTOCOL.md": "5ad510e00112b7f55ff0145ec7dcfe519213ecbc52d935b850b3e0da33c04262",
}
SAVED = {
    "external_b": "596038c0c45edc9416cda39855aa86ffb51e194338741f2a8fa5f403d64e2778",
    "s90-integrated": "596038c0c45edc9416cda39855aa86ffb51e194338741f2a8fa5f403d64e2778",
    "s90-engine": "649909abc86555693076b23f5d90aeeb39281099d8ccccf0a7817b87fe324d89",
    "s90-engine-guard": "0db0df694365981d855703da14f9fc2de2c44edbe2980803d173c9ab44734bb4",
}


def check(path, expected):
    if path.is_symlink() or not path.is_file() or run.digest(path) != expected:
        raise ValueError("frozen input mismatch")


def pins():
    check(DATA / "HOLDOUT/rows.jsonl", HOLDOUT_SHA256)
    for name, expected in PINS.items():
        check(OUT / name, expected)
    for entry in (OUT / "inputs.sha256").read_text().splitlines():
        digest, name = entry.split("  ")
        check(ROOT / name, digest)
    for route, expected in SAVED.items():
        check(OUT / "predictions" / f"{route}.jsonl", expected)


def initial(directory):
    predictions = directory / "predictions"
    if (predictions.is_symlink() or not predictions.is_dir()
            or {x.name for x in predictions.iterdir()} != {r + ".jsonl" for r in SAVED}
            or any(p.exists() or p.is_symlink() for p in (
                directory / name for name in ("holdout.json", "holdout.md", "replay.json", "resume.json")))):
        raise ValueError("not the interrupted run")


def recover(rows, directory, reference):
    """Recount archived projections. No earlier arm's timings are available."""
    route = reference["route"]
    path = directory / f"{route}.jsonl"
    check(path, SAVED[route])
    outputs = read_predictions(path)
    if list(outputs) != [row["id"] for row in rows]:
        raise ValueError("missing or reordered projection")
    if route.startswith("s90-engine"):
        for value in outputs.values():
            check_projection(value)
        guard = (compare.GUARD_MODEL,) if route.endswith("-guard") else ()
        inputs = (*compare.ENGINE_INPUTS, *guard)
        models = (*compare.ENGINE_WEIGHTS, *guard)
    else:
        inputs = models = (run.MODEL_B,)
    # One output per call by the pinned worker. No time samples are inferred.
    bands = replay._bands(rows)
    metrics = cross_check(rows, outputs)
    metrics.update(model_bytes=sum(m.stat().st_size for m in models),
                   predictor_calls=len(outputs), predictor_calls_origin="derived_from_saved_outputs",
                   cpu_by_length={k: {"calls": len(v)} for k, v in bands.items() if v},
                   performance_status="NOT_RUN", performance_reason="worker timing lost on interruption")
    return dict(arm=reference["arm"], route=route, predictor=run.DECODER, status="RUN",
                inference_inputs_sha256=compare._inventory(inputs), metrics=metrics,
                predictions_sha256=SAVED[route])


def remainder(rows, directory):
    for label, route, extra in (*compare.HISTORY_CONTROLS, *compare.SCOPE_CONTROLS):
        yield compare._measure(rows, label, run.DECODER, route=route, inputs=(*compare.ENGINE_INPUTS, *extra),
                               models=(*compare.ENGINE_WEIGHTS, *extra), predictions=directory / f"{route}.jsonl")
    for variant in ("d", "e"):
        label = f"research-{variant}"
        yield compare._measure(rows, label, f"s90_lanes.research.api:decode_{variant}",
                               inputs=compare.RESEARCH_INPUTS, predictions=directory / f"{label}.jsonl")


def main():
    pins()
    initial(OUT)
    dev = json.loads((OUT / "dev.json").read_bytes())
    rows = read_rows("HOLDOUT")
    protocol = run.protocol("HOLDOUT", rows)
    if (os.environ.get("PYTHONHASHSEED") != "0"
            or any(protocol[k] != dev["protocol"][k] for k in ("python", "platform", "processor", "scorer_sha256"))
            or any((ROOT / name / "model.json").is_file() for name in ("fit88", "pred89", "link87"))):
        raise ValueError("protocol mismatch or changed legacy availability")
    # The first three have no executable adapter or assets in the pinned tree.
    arms = dev["arms"][:3]
    if {a["arm"] for a in arms if a["status"] == "NOT_RUN"} != replay.LEGACY:
        raise ValueError("unexpected legacy arm")
    directory = OUT / "predictions"
    arms.extend(recover(rows, directory, ref) for ref in dev["arms"][3:7])
    # A second launch must not run anything, even if the first worker failed.
    with (OUT / "resume.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(script_sha256=run.digest(Path(__file__)), saved=SAVED, pinned=PINS),
                  stream, sort_keys=True, indent=2)
        stream.write("\n")
    for arm in remainder(rows, directory):
        if arm["status"] != "RUN":
            raise ValueError("incomplete recovery")
        arms.append(arm)
        pins()
    fields = ("arm", "route", "predictor", "status", "inference_inputs_sha256")
    if any(a.get(field) != b.get(field) for a, b in zip(arms, dev["arms"], strict=True) for field in fields):
        raise ValueError("arm or inventory mismatch")
    report = dict(protocol=protocol, arms=arms, recovery="See RECOVERY.md and resume.json")
    run.publish(report, OUT / "holdout")
    pins()


if __name__ == "__main__":
    main()
