"""Audit a frozen run with optional guard and history controls without running predictors.

Run python -B -m scripts.replay_s90 reports/s90-final/v1 from the repository root.
Timing is not reconstructed. We only verify the sample and call denominators.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from s90_lanes.eval.dataset import HOLDOUT_SHA256, read_rows
from s90_lanes.eval.recompute import _bindings, cross_check, read_predictions, replay
from s90_lanes.eval.run import DECODER, check_destination, digest, protocol

SCORER_SHA256 = "5dd46ce4cd9423f4061c03e5f36a3b63b84e8f581a663caffca8c2ba4ac639b6"
LEGACY = {"S87", "S88", "local S89"}
ARMS = {
    "S87": ("s87", DECODER),
    "S88": ("s88", DECODER),
    "local S89": ("local_s89", DECODER),
    "S89-B": ("external_b", DECODER),
    "S90-integrated": ("s90-integrated", DECODER),
    "S90-engine": ("s90-engine", DECODER),
    "research-d": ("research-d", "s90_lanes.research.api:decode_d"),
    "research-e": ("research-e", "s90_lanes.research.api:decode_e"),
}
FIELDS = (
    "samples", "turns", "predicate_gold", "predicate_hit", "predicate_candidate_recall",
    "argument_oracle_coverage", "role_hit", "role_gold", "role_predicted", "role_f1",
    "historical_role_hit", "historical_role_gold", "historical_role_predicted",
    "historical_role_precision", "historical_role_recall", "historical_wrong_reference_rate",
    "complete_event_accuracy", "strict_complete_event_accuracy", "factuality_accuracy",
)
GUARD = "S90-engine-guard"
GUARD_FILE = "s90_lanes/predicate/bio_guard.json"
GUARD_SHA256 = "1afd7c88dfb7723020f2e46031a20863bedbaf984668920ff08abaff39feba7b"
BASE_INVENTORY_SHA256 = "92adfa7ac1f536999aa008fec66eac0f041b08f096fbbd66338d1d5be5b67bd2"


HISTORY = {
    "S90-engine-consensus": ("s90-engine-consensus", DECODER),
    "S90-engine-slots": ("s90-engine-slots", DECODER),
    "S90-engine-transfer": ("s90-engine-transfer", DECODER),
}
SCOPE = {
    "S90-engine-contrast": ("s90-engine-contrast", DECODER),
    "S90-engine-modal": ("s90-engine-modal", DECODER),
}
# These fingerprints bind the *historical* model inventory, independently
# of any models present in the current checkout during an offline replay.
CONSENSUS_INPUTS = ("276303a6a24ab4d1cc3ccd47bd5ad9ba817e25efb5f64a6ccd32d15dd9a298a6", 157073)
TRANSFER_INPUTS = ("ed754169a46fe6ee23e4e1495209298ba02425a41501f935bcee1cff49bd2623", 158711)


B_INPUTS = ("da3e906333abd4ae17343a21db68d18ced5b47ac7d24bbf0c75d63dd7ee68dcc", 52533)
RESEARCH_INPUTS = ("bd6945a70d3b801ef554da889abaab88bc7a4ae4f9a61af81869975e7ff09ed7", None)


def _check_history(arms, *, scope=False):
    expected = {"S90-engine": (BASE_INVENTORY_SHA256, 79997), "S90-engine-consensus": CONSENSUS_INPUTS,
                "S90-engine-slots": TRANSFER_INPUTS, "S90-engine-transfer": TRANSFER_INPUTS,
                "S89-B": B_INPUTS, "S90-integrated": B_INPUTS,
                "research-d": RESEARCH_INPUTS, "research-e": RESEARCH_INPUTS}
    if scope:
        expected.update(dict.fromkeys(SCOPE, TRANSFER_INPUTS))
    for label, (fingerprint, size) in expected.items():
        arm = arms[label]
        inventory = json.dumps(arm.get("inference_inputs_sha256"), sort_keys=True, separators=(",", ":")).encode()
        if (sha256(inventory).hexdigest() != fingerprint or type(arm["metrics"]["model_bytes"]) is not type(size)
                or arm["metrics"]["model_bytes"] != size):
            raise ValueError("history input inventory mismatch")


def _scope_changes(before, after, *, modal):
    """Only operator decisions may change. Report identical predictions too."""
    if before.keys() != after.keys():
        raise ValueError("scope row mismatch")
    fields = ("factuality", "status", "memory_eligible", "negated", "quoted", "hypothetical", "source", "source_span")
    counts = dict.fromkeys(fields, 0)
    counts.update(events=0, changed=0, gained_eligibility=0, gained_assertion=0)
    required = {"predicate", "arguments", *fields} - {"source_span"}
    for key, base in before.items():
        current = after[key]
        if any(base[name] != current[name] for name in ("candidates", "argument_candidates", "triples")):
            raise ValueError("scope intervention changed pool or triples")
        for a, b in zip(base["events"], current["events"], strict=True):
            if (not required <= a.keys() or a.keys() != b.keys()
                    or (a.keys() - required) - {"source_span"}
                    or any(type(event[name]) is not bool for event in (a, b)
                           for name in ("memory_eligible", "negated", "quoted", "hypothetical"))):
                raise ValueError("invalid scope projection")
            if a["predicate"] != b["predicate"] or a["arguments"] != b["arguments"]:
                raise ValueError("scope frame mismatch")
            counts["events"] += 1
            counts["changed"] += a != b
            for field in fields:
                counts[field] += a.get(field) != b.get(field)
            counts["gained_eligibility"] += b["memory_eligible"] and not a["memory_eligible"]
            counts["gained_assertion"] += any(b[f] == "asserted" and a[f] != "asserted"
                                               for f in ("status", "factuality"))
    if (any(counts[k] for k in ("quoted", "hypothetical", "source", "source_span",
                                "gained_eligibility", "gained_assertion"))
            or (modal and counts["negated"])):
        raise ValueError("intervention exceeded scope")
    return counts


def _check_guard_pair(arms):
    base, guard = arms["S90-engine"], arms[GUARD]
    inputs = base.get("inference_inputs_sha256")
    inventory = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
    if (sha256(inventory).hexdigest() != BASE_INVENTORY_SHA256
            or guard.get("inference_inputs_sha256") != {**inputs, GUARD_FILE: GUARD_SHA256}
            or base["metrics"].get("model_bytes") != 79997
            or guard["metrics"].get("model_bytes") != 79997 + 322024):
        raise ValueError("guard input inventory mismatch")


def _bands(rows):
    bands = {"2-4": [], "5-19": [], "20+": []}
    for row in rows:
        n = len(row["turns"])
        bands["2-4" if n <= 4 else "5-19" if n < 20 else "20+"].append(row)
    return bands


def _errors(rows, outputs, metrics, diagnostics):
    facts = Counter(missed_predicate=0, missing_field=0, wrong_value=0, correct=0)
    # Complement the prediction-side history diagnostics with gold-side misses.
    history_gold = Counter(missed_predicate=0, missing_role=0, local_only=0,
                           wrong_history_span=0, exact=0)
    for row in rows:
        output = outputs[row["id"]]
        events = {tuple(e["predicate"]): e for e in output["events"]}
        slots = defaultdict(set)
        for pred, role, span in _bindings(output):
            slots[pred, role].add(span)
        for gold in row["gold"]["events"]:
            pred = tuple(gold["predicate"])
            event = events.get(pred)
            for role, span in gold["roles"].items():
                if span[0] >= pred[0]:
                    continue
                chosen = slots[pred, role]
                if tuple(span) in chosen:
                    history_gold["exact"] += 1
                elif event is None:
                    history_gold["missed_predicate"] += 1
                elif not chosen:
                    history_gold["missing_role"] += 1
                elif any(item[0] < pred[0] for item in chosen):
                    history_gold["wrong_history_span"] += 1
                else:
                    history_gold["local_only"] += 1
            if event is None:
                facts["missed_predicate"] += 1
                continue
            guess = event.get("factuality", event.get("status"))
            if guess is None:
                facts["missing_field"] += 1
            else:
                facts["correct" if guess == gold["factuality"] else "wrong_value"] += 1
    history = diagnostics["history"]
    if (facts.total() != metrics["predicate_gold"]
            or facts.total() - facts["correct"] != metrics["attribute_misses"]["factuality"]
            or history_gold.total() != metrics["historical_role_gold"]
            or history_gold["exact"] != metrics["historical_role_hit"]
            or sum(history.values()) != metrics["historical_role_predicted"]
            or history.get("exact", 0) != metrics["historical_role_hit"]):
        raise ValueError("diagnostic denominator mismatch")
    return dict(diagnostics, history_gold=dict(history_gold), factuality=dict(facts))


def _summary(metrics):
    return {name: metrics[name] for name in FIELDS}


def _audit_arm(arm, path, report, rows, bands, *, strict=False):
    label = arm["arm"]
    route, predictor = ("s90-engine-guard", DECODER) if label == GUARD else {**ARMS, **HISTORY, **SCOPE}[label]
    if (arm["route"], arm["predictor"]) != (route, predictor):
        raise ValueError("arm identity mismatch")
    if arm["status"] == "NOT_RUN":
        reason = arm.get("reason")
        if (label not in LEGACY or arm["metrics"] != {} or "predictions_sha256" in arm
                or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("invalid NOT_RUN record")
        return {"arm": label, "status": "NOT_RUN"}
    if arm["status"] != "RUN":
        raise ValueError("invalid arm status")
    if path.is_symlink() or not path.is_file() or digest(path) != arm["predictions_sha256"]:
        raise ValueError("prediction file or SHA mismatch")
    checked = replay("HOLDOUT", path, report)
    # B and its integrated wrapper may legitimately have identical predictions.
    if label not in checked["matched_arms"] or checked["predictions_sha256"] != arm["predictions_sha256"]:
        raise ValueError("prediction bound to wrong arm")
    metrics = checked["metrics"]
    measured = arm["metrics"]
    calls = {k: v["calls"] for k, v in measured["cpu_by_length"].items()}
    if (metrics["samples"] != len(rows) or measured["predictor_calls"] != len(rows)
            or calls != {name: len(group) for name, group in bands.items() if group}):
        raise ValueError("sample or call count mismatch")
    outputs = read_predictions(path)
    if strict and label.startswith("S90-engine"):
        from s90_lanes.eval.worker import check_projection
        for output in outputs.values():
            check_projection(output)
    by_length = {}
    for name, group in bands.items():
        if not group:
            by_length[name] = {"samples": 0, "metrics": None}
            continue
        subset = {row["id"]: outputs[row["id"]] for row in group}
        by_length[name] = {"samples": len(group), "metrics": _summary(cross_check(group, subset))}
    return dict(arm=label, status="VERIFIED", predictions_sha256=checked["predictions_sha256"],
                metrics=_summary(metrics), by_length=by_length,
                diagnostics=_errors(rows, outputs, metrics, checked["diagnostics"]))


def audit(root, *, guard=False, transfer=False, scope=False):
    if scope and not transfer:
        raise ValueError("scope replay requires transfer controls")
    rows = read_rows("HOLDOUT")
    meta = protocol("HOLDOUT", rows)
    if meta["split_sha256"] != HOLDOUT_SHA256 or meta["scorer_sha256"] != SCORER_SHA256:
        raise ValueError("frozen input or scorer SHA mismatch")
    report, predictions = root / "holdout.json", root / "predictions"
    if report.is_symlink() or not report.is_file() or predictions.is_symlink() or not predictions.is_dir():
        raise ValueError("invalid audit input paths")
    checksum = digest(report)
    data = json.loads(report.read_text(encoding="utf-8"))
    keys = ("split", "split_sha256", "scorer_sha256", "counts")
    if any(data["protocol"][key] != meta[key] for key in keys):
        raise ValueError("protocol mismatch")
    arms = {arm["arm"]: arm for arm in data["arms"]}
    required = dict(ARMS)
    if guard:
        required[GUARD] = ("s90-engine-guard", DECODER)
    if transfer:
        required.update(HISTORY)
    if scope:
        required.update(SCOPE)
    if len(data["arms"]) != len(required) or arms.keys() != required.keys():
        raise ValueError("missing, duplicate or unexpected arm")
    if guard:
        _check_guard_pair(arms)
    if transfer:
        _check_history(arms, scope=scope)
    files = {name: predictions / f"{route}.jsonl" for name, (route, _) in required.items()}
    expected = {files[name] for name in required if arms[name]["status"] == "RUN"}
    if set(predictions.glob("*.jsonl")) != expected:
        raise ValueError("unexpected prediction inventory")
    bands = _bands(rows)
    results = [_audit_arm(arms[name], files[name], report, rows, bands, strict=transfer) for name in required]
    extra = {}
    if scope:
        previous = read_predictions(files["S90-engine-transfer"])
        changes = {}
        for label in SCOPE:
            current = read_predictions(files[label])
            changes[label] = _scope_changes(previous, current, modal=label == "S90-engine-modal")
            previous = current
        extra["scope_changes"] = changes
    if digest(report) != checksum or any(digest(files[a["arm"]]) != a["predictions_sha256"]
                                         for a in results if a["status"] == "VERIFIED"):
        raise ValueError("inputs changed during replay")
    return dict(protocol={k: meta[k] for k in keys}, report_sha256=checksum, performance_replayed=False,
                arms=results, **extra)


def publish(root, *, guard=False, transfer=False, scope=False):
    destination = root / "replay.json"
    check_destination(destination)
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise ValueError("invalid replay destination")
    result = audit(root, guard=guard, transfer=transfer, scope=scope)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload + "\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return Counter(arm["status"] for arm in result["arms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--guard", action="store_true", help="require the ninth guarded arm")
    parser.add_argument("--transfer", action="store_true", help="require all three history controls")
    parser.add_argument("--scope", action="store_true", help="also require contrast and modality controls")
    args = parser.parse_args()
    try:
        print(json.dumps(publish(args.directory, guard=args.guard, transfer=args.transfer, scope=args.scope),
                         sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        # Never echo a failing row, prediction payload, ID or location.
        if str(exc) in {"frozen HOLDOUT SHA256 mismatch", "frozen input or scorer SHA mismatch",
                        "prediction file or SHA mismatch", "protocol mismatch"}:
            parser.error(str(exc))
        parser.error(f"frozen replay failed ({type(exc).__name__})")
