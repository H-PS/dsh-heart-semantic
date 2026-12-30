"""Cross-check BLIND42 aggregate arithmetic without opening its cases or calling an engine."""
from __future__ import annotations

import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "reports/s90-final/v3/BLIND42-freeze.json"
FREEZE = "ad1c805f86e8f20e31e578216a3129287e56296595e226a2557e015e6dc0815f"


def require(condition, field):
    if not condition:
        raise ValueError(f"BLIND42 mismatch at {field}")


def check_pin():
    manifest = PIN.read_bytes()
    require(sha256(manifest).hexdigest() == FREEZE, "protocol digest")
    pin = json.loads(manifest)
    for key, filename in (("scorer", "blind42.py"), ("helper", "audit_perspective41.py")):
        require(sha256((ROOT / "scripts" / filename).read_bytes()).hexdigest() == pin[key + "_sha256"], key)
    return pin


def sign_p(added, dropped):
    """Sum outcomes no more probable than the observation under p=1/2."""
    n = added + dropped
    masses = [comb(n, k) for k in range(n + 1)]
    exact = Fraction(sum(x for x in masses if x <= masses[added]), 2**n)
    return round(float(exact), 8)


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def check_arm(arm, n):
    for key in ("dialogues", "selected", "missing", "empty", "wrong", "history", "emotional",
                "role_only_error", "exact_singleton_subject", "competing_subjects", "singleton_subject",
                "predicate_candidate", "argument_candidate", "joint_reach", "reachable"):
        require(type(arm[key]) is int and 0 <= arm[key] <= n, key)
    tp, fp = arm["exact_singleton_subject"], arm["wrong"]
    hits = {"exact": tp, "wrong": fp}
    require(arm["dialogues"] == arm["missing"] + arm["selected"] == n, "dialogues")
    require(arm["singleton_subject"] == tp + fp == arm["selected"] - arm["empty"], "subject partition")
    require(arm["competing_subjects"] == 0 and arm["role_only_error"] <= fp, "subject exclusivity")
    require(arm["reachable"] <= min(arm["selected"], arm["joint_reach"])
            and arm["joint_reach"] <= min(arm["argument_candidate"], arm["predicate_candidate"]), "reach")
    require(arm["target_subject"] == dict(tp=tp, fp=fp, fn=n-tp, f1=ratio(2*tp, n+tp+fp),
                                          precision=ratio(tp, tp+fp), recall=ratio(tp, n)), "subject PRF")
    for view in ("life", "emotion"):
        for name in ("all", "selected", "emotional", "emotional_selected"):
            cm = arm[view][name]
            a, b, c, d = (cm[k] for k in ("tp", "fp", "fn", "tn"))
            require(all(type(x) is int and x >= 0 for x in (a, b, c, d)), "consumer cells")
            size = a + b + c + d
            require(size == cm["n"] <= n, "consumer inventory")
            if name != "emotional_selected":
                require(size == (n if name == "all" else arm[name]), name)
            else:
                require(size <= min(arm["selected"], arm["emotional"]), name)
            require((cm["accuracy"], cm["precision"], cm["recall"], cm["f1"]) ==
                    (ratio(a+d, size), ratio(a, a+b), ratio(a, a+c), ratio(2*a, 2*a+b+c)), "consumer PRF")
        for key in ("tp", "fp"):
            hits[view + "_" + key] = arm[view]["all"][key]
    return hits


def inventory(pair, n):
    before, after = (check_arm(pair[arm], n) for arm in ("candidate", "state"))
    require(set(pair["paired"]) == set(before), "paired keys")
    for key, count in before.items():
        data = pair["paired"][key]
        a, d = data["added"], data["dropped"]
        require(type(a) is int and type(d) is int and 0 <= a <= n-count and 0 <= d <= count
                and after[key] - count == a-d, "paired " + key)
        if key == "exact":
            require(sign_p(a, d) == data["exploratory_two_sided_sign_p"], "paired p")
    for key in ("history", "emotional"):
        require(pair["candidate"][key] == pair["state"][key], key)
    for name in ("life", "emotion"):
        left, right = (pair[arm][name]["all"] for arm in ("candidate", "state"))
        require(left["tp"] + left["fn"] == right["tp"] + right["fn"], "positive inventory")
    # Group and role partitions must sum to the same global counts, even for
    # paired transitions with exactly cancelling losses and gains.
    def integers(mapping, prefix=""):
        for key, value in mapping.items():
            if isinstance(value, dict):
                yield from integers(value, prefix + key + "/")
            elif type(value) is int:
                yield prefix + key, value
    return dict(integers(pair))


def verify(report, model_sha):
    pin = check_pin()
    require(report["protocol"] == pin["protocol"] and report["freeze_sha256"] == FREEZE, "freeze")
    require(report["model_sha256"] == model_sha and type(report["rescored"]) is int
            and report["rescored"] > 0, "model")
    counts = pin["counts"]
    totals = report["totals"]
    global_counts = inventory(totals, counts["scenes"])
    require(len(report["groups"]) == 8 and set(report["by_role"]) == {"actor", "experiencer"}, "partitions")
    for axis in ("groups", "by_role"):
        parts = [inventory(pair, counts[key] if axis == "by_role" else 8)
                 for key, pair in report[axis].items()]
        require(all(part.keys() == global_counts.keys() for part in parts), "count keys")
        for key, value in global_counts.items():
            require(sum(part[key] for part in parts) == value, axis + "/" + key)
    arm = totals["candidate"]
    require(arm["history"] == counts["subject_in_history"] and arm["emotional"] == counts["experiencer"],
            "reference counts")
    for role, pair in report["by_role"].items():
        require(pair["candidate"]["emotional"] == (0 if role == "actor" else counts[role]), "reference role")
    for view in ("life", "emotion"):
        cm = arm[view]["all"]
        require(cm["tp"] + cm["fn"] == counts[view + "_yes"], "reference positives")
    return {"status": "aggregate arithmetic verified", "scenes": counts["scenes"], "counts": len(global_counts),
            "paired_exact": totals["paired"]["exact"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.report.read_bytes()), sha256(args.model.read_bytes()).hexdigest())))
