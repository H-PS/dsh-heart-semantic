"""Bundle three independent locked runs. Never use a timing rerun to select an arm."""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import sys

from scripts.study_m2_101 import ARMS, CHART, ROOT, digest, f1


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ratios(resource, name):
    arms = resource["arms"]
    require(set(arms) == set(ARMS) and resource["generation_calls"] == 0, "unexpected arms or calls")
    for arm in arms.values():
        require(arm["calls"] == 80, "incomplete timing run")
        for metric in ("cpu_ms", "argument_triples"):
            q = [arm[metric][str(i)] for i in (50, 95, 99)]
            require(all(isfinite(x) for x in q) and 0 <= q[0] <= q[1] <= q[2], "invalid ordering")
    def ratio(key, quantile):
        return arms[name][key][quantile] / arms["pos"][key][quantile]
    cpu95, cpu99, width = ratio("cpu_ms", "95"), ratio("cpu_ms", "99"), ratio("argument_triples", "95")
    return dict(cpu95=cpu95, cpu99=cpu99, width95=width,
                within_limits=cpu95 <= 1.5 and cpu99 <= 2 and width <= 1.5
                and 0 < resource["rss_kib"] <= 4 * 1024**2)


def audit(ref, runs):
    require(ref["schema"] == "m2-101.study.v1" and ref["gate"] == digest(json.loads(CHART.read_bytes())),
            "different predicate gate")
    require(set(ref["files"]) == {
        "scripts/m2_frozen.py", "scripts/m2_predicate.py", "scripts/m2_frames.py",
        "scripts/study_m2_101.py", "baselines/s89_b/models/B.json", "s90_lanes/eval/api.py",
        "baselines/s89_b/engine.py", "baselines/s89_b/lattice.py", "s90_integrated/decoder.py"
    }, "different files")
    for path, expected in ref["files"].items():
        require(sha256((ROOT / path).read_bytes()).hexdigest() == expected, "changed implementation")
    require(len(runs) == 3 and len({digest(r)["sha256"] for r in runs}) == 3, "need three measurements")
    output = {}
    parent = ref["dev"]["pos"]["exact"]
    for name in ("predicate", "joint"):
        entry = ref["dev"][name]
        paired = entry["vs_pos"]
        counts = paired["counts"]
        require(len(paired["by_family"]) == 16 and
                sum(map(Counter, paired["by_family"].values()), Counter()) == Counter(counts),
                "bad family sums")
        require(all(round(f1(entry["exact"]) - f1(ref["dev"][arm]["exact"]), 8) == delta
                    for arm, delta in entry["primary_delta"].items()), "bad primary change")
        require(entry["exact"]["role_hit"] - parent["role_hit"] ==
                counts["added_role_hit"] - counts["lost_role_hit"], "bad role delta")
        # Locked rejection evidence only. No path from this audit to registration.
        require(counts["added_false_assertion"] > 0, "unexpected change in safety outcome")
        resource = [ratios(run, name) for run in runs]
        output[name] = dict(decision="reject_new_false_assertions",
                            primary_pass=min(entry["primary_delta"].values()) >= .010,
                            resource_pass=all(x["within_limits"] for x in resource), vs_pos=resource)
    return output


def bundle(paths):
    baseline = None
    runs = []
    for path in paths:
        run = json.loads(Path(path).read_bytes())
        runs.append(run.pop("resources"))
        if baseline is not None:
            require(baseline == run, "non-reproducible comparison")
        baseline = run
    return dict(schema="m2-101.rejection.v1", study=baseline, resources=runs, audit=audit(baseline, runs))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("supply three locked study runs")
    print(json.dumps(bundle(sys.argv[1:]), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
