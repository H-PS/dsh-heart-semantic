"""Compare public dev controls with the prior archive, then replay all proper prefixes."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from s90_lanes.eval import baselines as suite
from s90_lanes.eval.recompute import diagnostics, read_predictions
from s90_lanes.eval.run import digest, infer, protocol
from s90_lanes.eval.worker import check_projection
from scripts.export_s90_matrix import publish_json

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "reports/s90-final/v3"
OUTPUT = ARCHIVE / "S06-r38.json"
SEEDS = (11, 23, 47)
OLD = {"s88_original": "s88", "local_s89_fit88": "local_s89",
       "external_b": "external_b", "s90-integrated": "s90-integrated"}
PERF = ("predictor_calls", "cpu_ms_p50", "cpu_ms_p95", "cpu_ms_p99", "cpu_total_ms",
        "cold_first_call_ms", "resolve_ms", "wall_total_ms", "peak_rss_bytes",
        "dialogues_per_wall_second", "cpu_by_length", "cpu_ms_per_turn", "wall_ms_per_turn",
        "wall_ms_p50", "wall_ms_p95", "wall_ms_p99")
QUALITY = ("role_hit", "role_predicted", "role_gold", "role_precision", "role_recall", "role_f1",
           "predicate_precision", "predicate_recall", "predicate_f1", "predicate_candidate_recall",
           "predicate_candidate_precision", "candidate_pool_per_turn", "argument_oracle_hit",
           "argument_oracle_coverage", "role_misses", "historical_role_predicted", "historical_role_hit",
           "historical_role_precision", "historical_role_recall", "historical_wrong_reference_rate",
           "complete_event_accuracy", "strict_complete_event_accuracy", "turn_accuracy",
           "factuality_accuracy", "negative_accuracy", "refusal_rate", "attribute_misses", "model_bytes")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def as_legacy(output):
    check_projection(output)
    result = dict(output, events=[])
    for event in output["events"]:
        item = event.copy()
        require(item.pop("status") == item["factuality"], "status drift")
        item["roles"] = {a["role"]: a["span"] for a in item.pop("arguments")}
        result["events"].append(item)
    return result


def truncate(output, length):
    return {key: [item for item in items if item["predicate"][0] < length] for key, items in output.items()}


def prefix_check(full, length, actual):
    require(canonical(truncate(full, length)) == canonical(actual), "prefix drift")


def prefixes(rows, key, full):
    tests = [(r["id"], n, dict(turns=r["turns"][:n])) for r in rows for n in range(1, len(r["turns"]))]
    predictor, route, _ = suite.spec(key)
    replay = infer([t for _, _, t in tests], predictor, route)
    require(replay["status"] == "RUN", "missing prefix worker")
    for (i, n, _), prefix in zip(tests, replay["outputs"], strict=True):
        prefix_check(full[i], n, prefix)
    return dict(calls=len(tests), sha256=sha256(canonical(replay["outputs"]).encode()).hexdigest())


def bindings(items):
    return {(tuple(a["predicate"]), a["role"], tuple(a["span"])) for a in items}


def differences(rows, parent, control):
    families = defaultdict(Counter)
    for row in rows:
        a, b = parent[row["id"]], control[row["id"]]
        gold = {(tuple(event["predicate"]), role, tuple(span)) for event in row["gold"]["events"]
                for role, span in event["roles"].items()}
        previous, current = bindings(a["triples"]), bindings(b["triples"])
        diff = families[row["family"]]
        diff.update(rows=1, gold=len(gold), previous=len(previous), current=len(current),
                    before=len(previous & gold), after=len(current & gold),
                    predicate_changes=int(a["candidates"] != b["candidates"]),
                    argument_pool_changes=int(a["argument_candidates"] != b["argument_candidates"]),
                    changed=int(previous != current))
        for name, items in (("added", current - previous), ("removed", previous - current)):
            for pred, role, span in items:
                history = "history" if span[0] < pred[0] else "local"
                correct = "hit" if (pred, role, span) in gold else "wrong"
                diff[f"{name}_{history}_{correct}"] += 1

    def f1(counts, hit, size):
        return 2 * counts[hit] / (counts[size] + counts["gold"])

    def delta(counts):
        if not counts["gold"] and not min(counts["current"], counts["previous"]):
            return None  # No denominator for at least one arm.
        return round(f1(counts, "after", "current") - f1(counts, "before", "previous"), 6)

    total = Counter()
    for counts in families.values():
        total.update(counts)
    return dict(counts=total, delta=delta(total), families={
        family: dict(counts=c, delta=delta(c), without=delta(total - c)) for family, c in families.items()})


def row_evidence(rows, key, outputs, scores):
    oracle = 0
    for row in rows:
        result = outputs[row["id"]]
        pool = bindings(result["argument_candidates"])
        proposals = {tuple(p["predicate"]) for p in result["candidates"]}
        selected = bindings(result["triples"])
        require(all(s[0] <= p[0] for p, _, s in pool | selected), "future argument")
        if key in suite.adapters.MODELS:
            require(all(p in proposals for p, _, _ in pool) and selected <= pool, "pool mismatch")
        oracle += sum((tuple(e["predicate"]), role, tuple(s)) in pool for e in row["gold"]["events"]
                      for role, s in e["roles"].items())
    require(oracle == scores["argument_oracle_hit"], "oracle disagreement")
    require(sum(scores["role_misses"].values()) == scores["role_gold"] - scores["role_hit"], "miss drift")
    return dict(diagnostics=diagnostics(rows, outputs), prefixes=prefixes(rows, key, outputs),
                daily_f1=scores["by_domain"]["daily"]["role_f1"], **{k: scores[k] for k in QUALITY})


def sources():
    paths = """s90_integrated/baselines.py s90_integrated/decoder.py s90_integrated/schema.py
        scripts/audit_s06_controls.py s90_lanes/eval/baselines.py s90_lanes/eval/compare_arms.py
        s90_lanes/eval/worker.py s90_lanes/eval/run.py s90_lanes/eval/recompute.py
        s90_lanes/eval/dataset.py s90_lanes/eval/api.py attribution87/annotate.py joint88/run.py
        joint89/run.py link87/core.py mention88/mentions.py pred89/features.py pred89/propose.py
        baselines/s89_b/engine.py baselines/s89_b/lattice.py baselines/s89_b/lexicon.txt
        baselines/s89_b/memory.py baselines/s89_b/ranker.py baselines/s89_b/scope.py""".split()
    return {name: digest(ROOT / name) for name in [*paths, suite.LEDGER]}


def archive_matches(key, actual, reference):
    path = ARCHIVE / "baselines-dev" / (OLD[key] + ".jsonl")
    require(digest(path) == reference[OLD[key]], "original archive changed")
    expected = read_predictions(path)
    require(list(actual) == list(expected), "archive order mismatch")
    for i, result in actual.items():
        aligned = as_legacy(result) if key in suite.adapters.MODELS else result
        require(canonical(aligned) == canonical(expected[i]), "archive field mismatch")
    return dict(matched=len(expected), original_sha256=reference[OLD[key]])


def audit(folders):
    rows, code = suite.inputs(), sources()
    previous = ARCHIVE / "BASELINES-4WAY.json"
    require(digest(previous) == "6078fac19bf0c8c14a34e7693243cccc047338c4a39c72e9d367690d2646392f",
            "reference report changed")
    reference = {a["key"]: a["predictions_sha256"] for a in json.loads(previous.read_bytes())["arms"]}
    counts = protocol("dev", rows)
    runs, table, data = [], {}, {}
    for folder in folders:
        report = json.loads((folder / "report.json").read_bytes())
        require(canonical(report["protocol"]) == canonical(counts) and report["train_sha256"] == suite.TRAIN
                and canonical(report["extra_generation_calls"]) == "0", "input protocol mismatch")
        suite.verify(rows, folder, report["arms"])
        cost = {}
        for arm in report["arms"]:
            key = arm["key"]
            metrics = arm["metrics"]
            cost[key] = {k: metrics[k] for k in PERF}
            if runs:
                require(arm["predictions_sha256"] == table[key]["predictions_sha256"], "seed drift")
                continue
            outputs = read_predictions(folder / (key + ".jsonl"))
            data[key] = outputs
            entry = row_evidence(rows, key, outputs, metrics)
            entry.update({k: arm[k] for k in ("route", "predictor", "inference_inputs_sha256", "predictions_sha256")})
            if key in OLD:
                entry.update(archive_matches(key, outputs, reference))
            table[key] = entry
        runs.append(dict(report_sha256=digest(folder / "report.json"), performance=cost))
    require(len({r["report_sha256"] for r in runs}) == len(runs), "duplicate performance record")
    delta = differences(rows, data["local_s89_fit88"], data["local_s89_link87"])
    require(code == sources() and suite.inputs() == rows, "input changed during audit")
    stable = dict(schema="s90.dev.baselines.r38.v1", protocol=counts, train_sha256=suite.TRAIN,
                  source_sha256=code, extra_generation_calls=0, arms=table, link87_vs_fit88=delta)
    return stable, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", type=Path, help="parent directory of dev-11, dev-23, dev-47")
    mode.add_argument("--check", action="store_true", help="repeat one functional replay including prefixes")
    args = parser.parse_args()
    if args.record:
        stable, runs = audit([args.record / f"dev-{seed}" for seed in SEEDS])
        rows = suite.inputs()
        for seed, record in zip(SEEDS, runs, strict=True):
            record["seed"] = seed
            for key, perf in record["performance"].items():
                suite._measurements(rows, dict(perf, model_bytes=stable["arms"][key]["model_bytes"]))
        raw = (json.dumps(dict(stable, runs=runs), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        publish_json(OUTPUT, raw, create_only=True)
    else:
        archived = json.loads(OUTPUT.read_bytes())
        runs = archived.pop("runs")
        require([r["seed"] for r in runs] == list(SEEDS)
                and len({r["report_sha256"] for r in runs}) == len(SEEDS), "invalid seed records")
        rows = suite.inputs()
        for run in runs:
            require(run["performance"].keys() == suite.ARMS.keys(), "missing performance record")
            for key, perf in run["performance"].items():
                require(perf.keys() == set(PERF), "missing performance metric")
                suite._measurements(rows, dict(perf, model_bytes=archived["arms"][key]["model_bytes"]))
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "replay"
            suite.run(path)
            stable, _ = audit([path])
        require(canonical(stable) == canonical(archived), "functional replay drift")
    print("Matched", {k: a.get("matched") for k, a in stable["arms"].items()})
    print("Proper prefixes", sum(a["prefixes"]["calls"] for a in stable["arms"].values()))
    print("Link control", stable["link87_vs_fit88"]["counts"])


if __name__ == "__main__":
    main()
