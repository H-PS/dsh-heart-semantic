"""Independent consistency checks for the M1-103 dev-only report."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def audit(path: str | Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("schema") != "m1-segments.v1":
        raise AssertionError("unexpected M1 report schema")
    if report.get("mechanism_id") != "M1-103":
        raise AssertionError("unexpected mechanism id")
    totals = report["totals"]
    if totals["baseline_hit"] + totals["missing"] != totals["gold"]:
        raise AssertionError("baseline supply does not conserve gold roles")
    upper = report["upper_bound"]["totals"]
    if upper["reachable"] > upper["missing"]:
        raise AssertionError("upper bound exceeds missing roles")
    if totals["reachable_edges"] > upper["reachable"]:
        raise AssertionError("model reaches more than enumeration")
    full = report["full_decode"]
    delta = full["delta"]
    if delta["added_correct"] > delta["added"] or delta["lost_correct"] > delta["lost"]:
        raise AssertionError("invalid full decode delta")
    return {
        "mechanism_id": report["mechanism_id"],
        "dev_rows": report["dev_rows"],
        "gold": totals["gold"],
        "baseline_hit": totals["baseline_hit"],
        "missing": totals["missing"],
        "model_reachable": totals["reachable_edges"],
        "enumeration_upper_bound": upper["reachable"],
        "families_with_model_reachable": totals["families_with_reachable"],
        "full_role_f1_delta": delta["role_f1"],
        "full_added_correct": delta["added_correct"],
        "full_lost_correct": delta["lost_correct"],
        "status": "consistent",
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m scripts.audit_m1_segments REPORT.json")
    print(json.dumps(audit(sys.argv[1]), ensure_ascii=False, sort_keys=True, indent=2))
