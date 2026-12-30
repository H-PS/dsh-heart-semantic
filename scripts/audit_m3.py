"""Recount M3-105 from emitted coordinates without importing the decoder or scorer."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
ARMS = {"default", "modal", "local", "guard", "flat", "graph"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(data):
    encoded = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return dict(sha256=sha256(encoded).hexdigest(), bytes=len(encoded))


def count(rows, predictions, parents):
    families = defaultdict(Counter)
    for row, events, baseline in zip(rows, predictions, parents, strict=True):
        targets = {tuple(event["predicate"]): event["roles"] for event in row["gold"]["events"]}
        truth = {(pred, role, tuple(span)) for pred, roles in targets.items() for role, span in roles.items()}
        selected = {tuple(event[0]): event for event in events}
        actual = {(tuple(event[0]), role, tuple(span)) for event in events for role, span in event[5]}
        previous = {(tuple(event[0]), role, tuple(span)) for event in baseline for role, span in event[5]}
        require(len(selected) == len(events) and len(actual) == sum(len(event[5]) for event in events),
                "duplicate predicate or argument")
        require(all(span[0] <= pred[0] for pred, _, span in actual), "future argument")
        added = actual - previous
        removed = previous - actual
        wrong = {key[0] for key in actual ^ truth}
        families[row["family"]].update(
            role_hit=len(actual & truth), role_gold=len(truth), role_predicted=len(actual),
            historical_role_hit=sum(span[0] < pred[0] for pred, _, span in actual & truth),
            historical_role_predicted=sum(span[0] < pred[0] for pred, _, span in actual),
            historical_role_gold=sum(span[0] < pred[0] for pred, _, span in truth),
            strict_complete=len((targets.keys() & selected.keys()) - wrong),
            added_correct=len(added & truth), lost_correct=len(removed & truth),
            added_wrong=len(added - truth), lost_wrong=len(removed - truth),
            new_wrong_on_asserted=sum(selected[pred][1] == "asserted" for pred, _, _ in added - truth),
            new_wrong_write_eligible=sum(selected[pred][3] is True for pred, _, _ in added - truth))
    total = Counter()
    for result in families.values():
        total.update(result)
    return total, families


def recount(study):
    smoke = study["smoke"]
    split = "train" if smoke else "dev"
    path = ROOT / f"s90_lanes/eval/data/{split}/rows.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if smoke:
        rows = [rows[index] for index in (0, 60, 145)]
    require(fingerprint(rows) == study["splits"]["evaluation"], "split drift")
    require(set(study["decisions"]) == set(study["results"]) == ARMS, "incomplete study")
    baseline = study["decisions"]["modal"]
    parent, by_family = count(rows, baseline, baseline)
    results = {}
    for arm, outputs in study["decisions"].items():
        total, families = count(rows, outputs, baseline)
        record = study["results"][arm]
        for key in ("role_hit", "role_gold", "role_predicted", "historical_role_hit", "historical_role_gold",
                    "historical_role_predicted", "strict_complete"):
            require(total[key] == record["counts"][key], f"mismatch: {arm}/{key}")
        if arm in ("default", "modal"):
            results[arm] = dict(totals=total)
            continue
        for outcome, field in (("correct", "true"), ("wrong", "false")):
            for change in ("added", "lost"):
                require(total[f"{change}_{outcome}"] == record["vs_parent"]["counts"][f"{change}_history_{field}"],
                        "non-history change or wrong delta")
        difference = total["historical_role_hit"] - parent["historical_role_hit"]
        gains = {name: counts["historical_role_hit"] - by_family[name]["historical_role_hit"]
                 for name, counts in families.items()}
        omissions = {}
        for name, gain in gains.items():
            require(record["omissions"]["omit_delta"][name]["history_hit"] == difference - gain,
                    "wrong family omission")
            denominator = parent["historical_role_gold"] - by_family[name]["historical_role_gold"]
            if denominator:
                omissions[name] = round((difference - gain) / denominator, 8)
        results[arm] = dict(totals=total, family_hit_changes=gains, positive=sum(value > 0 for value in gains.values()),
                            omit_recall=omissions, recall_delta=round(difference / parent["historical_role_gold"], 8))
    return results


def verify(study, runs):
    require(study["schema"] == "m3-105.compare.v1" and not study["smoke"], "not full runs")
    require(len(runs) == len({run["pid"] for run in runs}) == 3, "need three independent processes")
    ceiling = json.loads((ROOT / "reports/s90-final/v3/M3-105-ceiling.json").read_bytes())
    require(study["ceiling"] == fingerprint(ceiling) and ceiling["decision"] == "fit_allowed", "ceiling drift")
    require(study["results"]["modal"]["prediction"] == ceiling["splits"]["dev"]["parent"], "parent drift")
    pins = {"baselines/s89_b/models/B.json", "s90_integrated/decoder.py", "s90_lanes/eval/api.py",
            "s90_lanes/eval/data/dev/rows.jsonl", "s90_lanes/eval/data/train/rows.jsonl", "s90_lanes/joint/api.py",
            "s90_lanes/argument/link.py", "s90_lanes/argument/transfer57.py",
            *(f"scripts/{module}.py" for module in ("compare_m3", "m3_graph", "m3_rank", "research_slots16",
                                                    "study_m3_105", "study_supply93")),
            *(f"s90_lanes/{model}.json" for model in ("competition", "predicate_rank", "role_rank", "segments",
                "argument/state_path", "argument/subject_type", "argument/transfer57", "argument/weights",
                "predicate/segments_aux"))}
    require(study["raw_sha256"].keys() == pins and study["training"].keys() == {"flat", "graph"}, "pin set")
    for name, expected in study["raw_sha256"].items():
        path = ROOT / name
        require(path.resolve() == path, "unexpected symlink")
        require(sha256(path.read_bytes()).hexdigest() == expected, "implementation changed")
    for model in study["training"].values():
        require(fingerprint(model["coefficients"]) == model["model"], "coefficient drift")
        folds = model["oof"]["folds"]
        require(len(folds) == 4 and len({family for fold in folds for family in fold["families"]}) == 40
                and all(len(fold["families"]) == 10 and fold["predicted"] == 50 for fold in folds), "bad folds")
    ratios = []
    for run in runs:
        arms = run["arms"]
        require(set(arms) == ARMS and all(cost["calls"] == 80 for cost in arms.values()), "missing measurements")
        parent = arms["modal"]
        graph = arms["graph"]
        cpu95, cpu99, width = [round(graph[key][pct] / parent[key][pct], 6) for key, pct in (
            ("cpu_ms", "p95"), ("cpu_ms", "p99"), ("argument_triples", "p95"))]
        ratios.append(dict(cpu95=cpu95, cpu99=cpu99, width95=width,
                           within_limits=cpu95 <= 1.5 and cpu99 <= 2 and width <= 1.5
                           and 0 < run["peak_rss_kib"] <= 4194304 and run["generation_calls"] == 0))
    audit = recount(study)
    graph = audit["graph"]
    require(max(graph["omit_recall"].values()) < 0 and graph["totals"]["added_wrong"] > 0,
            "rejection evidence changed")
    return dict(recount=audit, resource_ratios=ratios, decision="reject_no_fusion")


def publish(data, path):
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)
        handle.write("\n")
    temp = Path(handle.name)
    restored = json.loads(temp.read_bytes())
    require(restored == data and restored["audit"] == verify(restored["study"], restored["runs"]), "bad bundle")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        studies = [json.loads(path.read_bytes()) for path in args.paths]
        runs = [entry.pop("resources") for entry in studies]
        require(all(entry == studies[0] for entry in studies), "non-timing drift")
        data = dict(study=studies[0], runs=runs, audit=verify(studies[0], runs))
        publish(data, args.out)
    else:
        path, = args.paths
        data = json.loads(path.read_bytes())
        require(data["audit"] == verify(data["study"], data["runs"]), "audit mismatch")
    print(data["audit"]["decision"], data["audit"]["resource_ratios"])
    print(data["audit"]["recount"]["graph"])


if __name__ == "__main__":
    main()
