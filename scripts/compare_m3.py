"""Locked M3 comparison. Each timed dev arm recomputes every visible prefix."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns

from threadpoolctl import threadpool_limits

from s90_lanes.eval.api import score_all
from scripts.m3_graph import FIELDS, replay
from scripts.m3_rank import LEARNED, PROJECTIONS, fit, project
from scripts.study_link84 import delta, family_audit, indexed, keys, recount
from scripts.study_m3_105 import PARENTS, ROOT, publish, quantiles
from scripts.study_supply93 import digest, infer, inputs


CEILING = ROOT / "reports/s90-final/v3/M3-105-ceiling.json"
ARMS = ("default", "modal", *PROJECTIONS)


def parent(turns, arm):
    output = {key: [] for key in FIELDS}
    for end in range(1, len(turns) + 1):
        decoded, _ = infer(turns[:end], "B" if arm == "default" else "modal")
        for key in FIELDS:
            output[key].extend(item for item in decoded[key] if item["predicate"][0] == end - 1)
    return output


def summary(rows, outputs):
    metrics = score_all(rows, outputs)
    counts = recount(rows, outputs, metrics)
    if sum(metrics["role_misses"].values()) != counts["role_gold"] - counts["role_hit"]:
        raise ValueError("unexplained role misses")
    return dict(prediction=digest(outputs), metrics=metrics, counts=counts)


def crossfit(rows, scenes, arm):
    families = sorted({row["family"] for row in rows})
    if len(families) != 40:
        raise ValueError("expected all training families")
    predictions = [None] * len(rows)
    folds = []
    for index in range(4):
        held = set(families[index::4])
        train = [(row, scene) for row, scene in zip(rows, scenes, strict=True) if row["family"] not in held]
        fitted_rows, fitted_scenes = zip(*train)
        model, stats = fit(fitted_rows, fitted_scenes, arm)
        positions = [pos for pos, row in enumerate(rows) if row["family"] in held]
        for pos in positions:
            if predictions[pos] is not None:
                raise ValueError("duplicate out-of-fold prediction")
            predictions[pos], _ = project(rows[pos]["turns"], scenes[pos], arm, model)
        folds.append(dict(families=sorted(held), training=digest(fitted_rows), model=digest(model), stats=stats,
                          predicted=len(positions)))
    if any(item is None for item in predictions):
        raise ValueError("missing out-of-fold prediction")
    score = score_all(rows, predictions)
    return dict(folds=folds, prediction=digest(predictions), counts=recount(rows, predictions, score))


def decision_rows(output):
    return [[event["predicate"], event["factuality"], event["source"], event.get("memory_eligible"),
             event["status"], [[item["role"], item["span"]] for item in event["arguments"]]]
            for event in output["events"]]


def benchmark(rows, models):
    predictions, cpu, wall, widths = (defaultdict(list) for _ in range(4))
    trace = defaultdict(Counter)
    for index, row in enumerate(rows):
        turns = row["turns"]
        offset = index % len(ARMS)
        base = None
        for arm in ARMS[offset:] + ARMS[:offset]:
            start = perf_counter_ns()
            before = process_time_ns()
            if arm in PROJECTIONS:
                scene = replay(turns)
                output, counts = project(turns, scene, arm, models.get(arm))
                original = scene.parent
            else:
                output = original = parent(turns, arm)
                counts = {}
            cpu[arm].append(round((process_time_ns() - before) / 1e6, 6))
            wall[arm].append(round((perf_counter_ns() - start) / 1e6, 6))
            if arm != "default":
                if base is not None and original != base:
                    raise ValueError("mismatched causal inputs")
                base = original
            predictions[arm].append(output)
            widths[arm].append(len(output["argument_candidates"]))
            trace[arm].update(counts)
    costs = {arm: dict(calls=len(cpu[arm]), cpu_ms=quantiles(cpu[arm]), wall_ms=quantiles(wall[arm]),
                       argument_triples=quantiles(widths[arm]), per_second=round(1000 * len(rows) / sum(wall[arm]), 4))
             for arm in ARMS}
    return predictions, trace, costs


def comparison(rows, outputs, trace):
    baseline = outputs["modal"]
    result = {}
    for arm in ARMS:
        current = outputs[arm]
        item = summary(rows, current)
        if arm in PROJECTIONS:
            item["vs_parent"] = delta(rows, baseline, current)
            item["omissions"] = family_audit(rows, baseline, current)
            item["choices"] = trace[arm]
            for before, after in zip(baseline, current, strict=True):
                prior = indexed(before["events"])
                changes = {key[0] for key in keys(before["triples"]) ^ keys(after["triples"])}
                if prior.keys() != indexed(after["events"]).keys():
                    raise ValueError("predicate drift")
                for pred, event in indexed(after["events"]).items():
                    if any(event[key] != prior[pred][key] for key in (
                            "negated", "quoted", "hypothetical", "source", "factuality", "attribution")):
                        raise ValueError("attribution drift")
                    if pred in changes and (not event["unresolved"] or event["memory_eligible"]):
                        raise ValueError("unsafe projection")
        result[arm] = item
    return result


def run(smoke):
    train, dev, _ = inputs()
    reference = json.loads(CEILING.read_bytes())
    if reference["decision"] != "fit_allowed" or any(
            digest(rows) != reference["splits"][name]["input"] for name, rows in (("train", train), ("dev", dev))):
        raise ValueError("unregistered ceiling or dataset")
    if smoke:
        train = dev = [train[index] for index in (0, 60, 145)]
    timings, models, training = {}, {}, {}
    with threadpool_limits(limits=1):
        start = perf_counter_ns()
        first = replay(train[0]["turns"])
        timings["cold_first_train_replay_ms"] = (perf_counter_ns() - start) / 1e6
        scenes = [first] + [replay(row["turns"]) for row in train[1:]]
        timings["train_graph_s"] = (perf_counter_ns() - start) / 1e9
        if digest([scene.parent for scene in scenes])["sha256"] != PARENTS["smoke" if smoke else "train"]:
            raise ValueError("training parent drift")
        for arm in LEARNED:
            fold_results = None if smoke else crossfit(train, scenes, arm)
            start = process_time_ns()
            models[arm], stats = fit(train, scenes, arm)
            timings[arm + "_fit_cpu_ms"] = (process_time_ns() - start) / 1e6
            training[arm] = dict(model=digest(models[arm]), coefficients=models[arm], stats=stats, oof=fold_results)
        predictions, trace, costs = benchmark(dev, models)
    if digest(predictions["modal"])["sha256"] != PARENTS["smoke" if smoke else "dev"]:
        raise ValueError("evaluation parent drift")
    results = comparison(dev, predictions, trace)
    models_used = ("competition", "predicate_rank", "role_rank", "segments", "argument/state_path",
                   "argument/subject_type", "argument/weights", "argument/transfer57", "predicate/segments_aux")
    paths = [*reference["raw_sha256"], "scripts/m3_rank.py", "scripts/compare_m3.py", "scripts/research_slots16.py",
             "scripts/study_supply93.py", "s90_integrated/decoder.py", "baselines/s89_b/models/B.json",
             *("s90_lanes/" + name + ".json" for name in models_used)]
    timings.update(pid=os.getpid(), arms=costs, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, generation_calls=0)
    return dict(schema="m3-105.compare.v1", smoke=smoke, ceiling=digest(reference), training=training,
                raw_sha256={path: sha256((ROOT / path).read_bytes()).hexdigest() for path in paths},
                libraries={name: version(name) for name in ("scikit-learn", "scipy", "numpy", "threadpoolctl")},
                splits=dict(train=digest(train), evaluation=digest(dev)), results=results,
                decisions={arm: [decision_rows(output) for output in predictions[arm]] for arm in ARMS}, resources=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.smoke)
    publish(report, args.out)
    for name, entry in report["results"].items():
        print(name, entry["metrics"]["role_f1"], entry["counts"]["historical_role_hit"],
              entry["counts"]["historical_role_predicted"], entry["counts"]["strict_complete"],
              report["resources"]["arms"][name]["cpu_ms"])
