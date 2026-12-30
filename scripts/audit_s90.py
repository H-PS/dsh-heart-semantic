"""Audit archived predictions and measurements without invoking any predictor.

Run python -B -m scripts.audit_s90 reports/s90-final/v3 --save to create audit.json.
Only aggregate counters, experiment metadata, and model file digests are emitted.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from s90_lanes.eval.dataset import FLAGS, read_rows, surface
from s90_lanes.eval.recompute import _bindings, read_predictions
from s90_lanes.eval.run import MODEL_B, check_destination, digest
from scripts import replay_s90

ROOT = Path(__file__).resolve().parents[1]
# Only these two archives predate the learned role ranker. Renaming a report directory
# cannot suppress disk-weight checks for a new run.
UNRANKED = {
    "d86b7f692fa60f0b2c74de3ab4774bcf8e596989f62523dd3144cf757dc0bf11",
    "edb825b463d52e8d0dec38f82c0b10e1dd6eba6d9235cf6e5170dc435798f329",
}


def _ratio(num, den):
    return round(num / den, 6) if den else None


def _risk(event):
    return any(event.get(key) is True for key in FLAGS)


def _risk_groups(gold, predicted):
    """Use a union for the combined row, since multiple flags can co-occur."""
    for name in ("any", *FLAGS):
        for pred, ref in gold.items():
            if not (_risk(ref) if name == "any" else ref[name]):
                continue
            event = predicted.get(pred)
            yield name, "gold"
            if event is None:
                continue
            yield name, "aligned"
            if event.get("memory_eligible") is True:
                yield name, "permits"
            if event.get("factuality") == "asserted" and ref["factuality"] != "asserted":
                yield name, "false_assertions"
            if (event.get("factuality") == ref["factuality"]
                    and event.get("source") == ref["source"]
                    and event.get("source_span") == ref.get("source_span")
                    and event.get("memory_eligible") is ref["memory_eligible"]
                    and all(event.get(k) is ref[k] for k in FLAGS)):
                yield name, "exact_attribution"


def _strict(gold, event, arguments):
    # Even a match is only a diagnostic: this never checks host permissions.
    return (gold["memory_eligible"]
            and arguments == {(role, tuple(span)) for role, span in gold["roles"].items()}
            and event.get("factuality") == event.get("status") == gold["factuality"] == "asserted"
            and event.get("source") == gold["source"] == "speaker"
            and event.get("source_span") == gold.get("source_span")
            and all(event.get(key) is gold[key] is False for key in FLAGS))


def attribution(rows, outputs, metrics):
    """Partition all predicted permits, including ones with no matching gold event."""
    memory = Counter(gold=0, eligible_gold=0, risk_denied_gold=0, selected=0, present=0,
                     permits=0, eligible=0, strict=0, denied=0, unaligned=0, risk_denied=0,
                     self_conflict=0, aligned_present=0, correct=0)
    source = Counter(gold=0, present=0, correct=0, spans_gold=0, spans_predicted=0,
                     spans_exact=0, spans_wrong=0, spans_missing=0, spans_extra=0)
    risk = {key: Counter(gold=0, aligned=0, permits=0, false_assertions=0, exact_attribution=0)
            for key in ("any", *FLAGS)}
    for row in rows:
        turns = row["turns"]
        output = outputs[row["id"]]
        if any(arg["span"][0] > arg["predicate"][0] for arg in output.get("argument_candidates", [])):
            raise ValueError("future candidate")
        arguments = defaultdict(set)
        for pred, role, span in _bindings(output):
            if span[0] > pred[0]:
                raise ValueError("future argument")
            arguments[pred].add((role, span))
        gold = {tuple(e["predicate"]): e for e in row["gold"]["events"]}
        predicted = {tuple(e["predicate"]): e for e in output["events"]}
        for group, statistic in _risk_groups(gold, predicted):
            risk[group][statistic] += 1
        for ref in gold.values():
            memory.update(gold=1, eligible_gold=int(ref["memory_eligible"]),
                          risk_denied_gold=int(not ref["memory_eligible"] and _risk(ref)))
            source.update(gold=1, spans_gold=int("source_span" in ref))

        for event in output["events"]:
            pred = tuple(event["predicate"])
            ref = gold.get(pred)
            permit = event.get("memory_eligible")
            if any(event.get(k) is not None and type(event[k]) is not bool
                   for k in (*FLAGS, "memory_eligible")):
                raise ValueError("non-boolean flag")
            memory.update(selected=1, present=int(permit is not None))
            if ref is not None:
                source.update(present=int(event.get("source") is not None),
                              correct=int(ref["source"] == event.get("source")))
                memory.update(aligned_present=int(permit is not None),
                              correct=int(permit is ref["memory_eligible"]))

            span = event.get("source_span")
            if span is not None:
                # The frozen scorer checks only predictions with a gold source
                # span. Check every span, even when the predicate is spurious.
                anchor = surface(turns, span)
                if span[0] > pred[0]:
                    raise ValueError("future source")
                source["spans_predicted"] += 1
                if ref is None or "source_span" not in ref:
                    source["spans_extra"] += 1
                elif span == ref["source_span"] and anchor == ref["source_text"]:
                    source["spans_exact"] += 1
                else:
                    source["spans_wrong"] += 1

            if permit is not True:
                continue
            memory["permits"] += 1
            if (_risk(event) or event.get("source") != "speaker"
                    or event.get("factuality") != "asserted" or event.get("status") != "asserted"):
                memory["self_conflict"] += 1
            if ref is None:
                memory["unaligned"] += 1
            elif ref["memory_eligible"]:
                memory["eligible"] += 1
                memory["strict"] += int(_strict(ref, event, arguments[pred]))
            else:
                memory["denied"] += 1
                memory["risk_denied"] += int(_risk(ref))

    source["spans_missing"] = source["spans_gold"] - source["spans_exact"] - source["spans_wrong"]
    expected = {
        "predicate_predicted": memory["selected"],
        "predicate_gold": memory["gold"],
        "memory_eligible_accuracy": _ratio(memory["correct"], memory["gold"]),
        "memory_eligible_coverage": _ratio(memory["aligned_present"], memory["gold"]),
        "source_accuracy": _ratio(source["correct"], source["gold"]),
        "source_coverage": _ratio(source["present"], source["gold"]),
        "source_span_accuracy": _ratio(source["spans_exact"], source["spans_gold"]),
        **{key + "_gold": risk[key]["gold"] for key in FLAGS},
    }
    if (any(metrics[k] != v for k, v in expected.items())
            or memory["permits"] != memory["eligible"] + memory["denied"] + memory["unaligned"]
            or source["spans_predicted"] != source["spans_exact"] + source["spans_wrong"] + source["spans_extra"]
            or source["spans_missing"] < 0):
        raise ValueError("attribution denominator mismatch")
    return dict(memory=dict(memory), source=dict(source), risk={k: dict(v) for k, v in risk.items()},
                permit_precision=_ratio(memory["eligible"], memory["permits"]),
                permit_recall=_ratio(memory["eligible"], memory["eligible_gold"]),
                strict_permit_precision=_ratio(memory["strict"], memory["permits"]),
                source_span_precision=_ratio(source["spans_exact"], source["spans_predicted"]))


def _number(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("invalid measurement")
    return value


def _size(value):
    if type(value) is not int or value <= 0:
        raise ValueError("invalid byte count")
    return value


def _percentiles(values, total):
    values = [_number(value) for value in values]
    if values != sorted(values) or values[-1] > total:
        raise ValueError("inconsistent percentiles")


def resources(label, metrics, report_sha256):
    """Check reported arithmetic and current disk sizes, never reconstruct latency."""
    if (type(metrics["predictor_calls"]) is not int
            or any(type(band["calls"]) is not int for band in metrics["cpu_by_length"].values())):
        raise ValueError("invalid call counts")
    for clock in ("cpu", "wall"):
        total = _number(metrics[clock + "_total_ms"])
        per_turn = _number(metrics[clock + "_ms_per_turn"])
        if abs(total / metrics["turns"] - per_turn) > .000001:
            raise ValueError("inconsistent timing per turn")
        _percentiles((metrics[f"{clock}_ms_p{p}"] for p in (50, 95, 99)), total)
    for band in metrics["cpu_by_length"].values():
        _percentiles((band["p50_ms"], band["p95_ms"]), metrics["cpu_total_ms"])
    _number(metrics["resolve_ms"])
    wall = metrics["wall_total_ms"]
    rate = _number(metrics["dialogues_per_wall_second"])
    if (_number(metrics["cold_first_call_ms"]) > wall
            or abs(1000 * metrics["predictor_calls"] / wall - rate) > .00051):
        raise ValueError("inconsistent wall timing")
    runtime = metrics["runtime_fit_pickle_bytes"]
    files = []
    if label in {"S89-B", "S90-integrated"}:
        files = [MODEL_B]
        if runtime is not None:
            raise ValueError("unexpected runtime fit")
    elif label in {"S90-engine", "research-d", "research-e"}:
        _size(runtime)
        if label == "S90-engine":
            files = [ROOT / "s90_lanes/argument/weights.json"]
            if report_sha256 not in UNRANKED:
                files.append(ROOT / "s90_lanes/role_rank.json")
                files.append(ROOT / "s90_lanes/competition.json")
                files.append(ROOT / "s90_lanes/segments.json")
    else:
        raise ValueError("unknown weight inventory")
    inventory = {}
    for path in files:
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing model file")
        inventory[path.relative_to(ROOT).as_posix()] = dict(bytes=_size(path.stat().st_size), sha256=digest(path))
    expected = sum(item["bytes"] for item in inventory.values()) or None
    if metrics["model_bytes"] != expected or (expected and type(metrics["model_bytes"]) is not int):
        raise ValueError("model size mismatch")
    return dict(disk_files=inventory, model_bytes=expected, runtime_fit_pickle_bytes=runtime,
                peak_rss_bytes=_size(metrics["peak_rss_bytes"]), calls=metrics["predictor_calls"])


def verify_inputs(arm, measured, report_sha256):
    """Compare against the independent inventory, even when byte counts match."""
    if report_sha256 in UNRANKED:
        return None  # The two older reports never recorded inference-time file digests.
    expected = {name: item["sha256"] for name, item in measured["disk_files"].items()}
    fit = None
    if arm["arm"] == "S90-engine":
        fit = ROOT / "s90_lanes/predicate/data/synthetic_dialogues.py"
    elif arm["arm"] in {"research-d", "research-e"}:
        fit = ROOT / "s90_lanes/research/data/devset.jsonl"
    if fit is not None:
        if not fit.is_file() or fit.is_symlink():
            raise ValueError("missing runtime fitting data")
        expected[fit.relative_to(ROOT).as_posix()] = digest(fit)
    if arm.get("inference_inputs_sha256") != expected:
        raise ValueError("inference input digest mismatch")
    return expected


def audit(root):
    verified = replay_s90.audit(root)
    rows = read_rows("HOLDOUT")
    report = root / "holdout.json"
    measured = {item["arm"]: item for item in json.loads(report.read_bytes())["arms"]}
    arms = []
    for item in verified["arms"]:
        label = item["arm"]
        arm = dict(arm=label, status=item["status"])
        arms.append(arm)
        if item["status"] == "NOT_RUN":
            continue
        metrics = measured[label]["metrics"]
        path = root / "predictions" / (replay_s90.ARMS[label][0] + ".jsonl")
        outputs = read_predictions(path)
        if digest(path) != item["predictions_sha256"]:
            raise ValueError("predictions changed")
        arm.update(attribution(rows, outputs, metrics))
        arm["resources"] = resources(label, metrics, verified["report_sha256"])
        inputs = verify_inputs(measured[label], arm["resources"], verified["report_sha256"])
        if inputs is not None:
            arm["inference_inputs_sha256"] = inputs
    if digest(report) != verified["report_sha256"]:
        raise ValueError("report changed")
    return dict(report_sha256=verified["report_sha256"], protocol=verified["protocol"],
                performance_replayed=False, measurements_checked=True, arms=arms)


def publish(root, result):
    destination = root / "audit.json"
    check_destination(destination)
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise ValueError("invalid audit destination")
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(result, stream, allow_nan=False, sort_keys=True, indent=2)
            stream.write("\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    try:
        result = audit(args.directory)
        if args.save:
            publish(args.directory, result)
        print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        if str(exc) in {"frozen HOLDOUT SHA256 mismatch", "frozen input or scorer SHA mismatch",
                        "model size mismatch", "inference input digest mismatch",
                        "prediction file or SHA mismatch", "protocol mismatch"}:
            parser.error(str(exc))
        parser.error(f"archive audit failed ({type(exc).__name__})")
