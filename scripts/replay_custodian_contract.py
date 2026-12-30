"""Exercise private output and local recount with a public synthetic contract panel."""
import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts.export_s90_matrix import publish_json
from s90_lanes.eval import custodian
from s90_lanes.eval.author import compile_row
from s90_lanes.eval.test_custodian_panel import bundle, fixtures

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/S06-custodian-r40.json"
TIMED = ("cpu_total_ms", "wall_total_ms", "peak_rss_bytes", "cpu_ms_p95", "cpu_ms_p99")


def panel():
    short = fixtures()[0]
    middle = "|".join(f"第{i}格。" for i in range(1, 19))
    long = compile_row("contract-20", f"积木样例 recall 木块还在吗？|{middle}|我找到啦。 找到:a我,b0木块")
    quiet = compile_row("contract-50", "序号样例 qa " + "|".join(f"哦{i}。" for i in range(50)))
    return [short, long, quiet]


def execute():
    with TemporaryDirectory() as root:
        folder = Path(root) / "fixture"
        folder.mkdir()
        pin = bundle(folder, panel())
        private = Path(root) / "private"
        args = [sys.executable, "-B", "-m", "s90_lanes.eval.custodian", "--panel", str(folder),
                "--manifest-sha256", pin, "--output", str(private)]
        summary = subprocess.check_output([*args, "--run"], cwd=ROOT, text=True).strip()
        verified = subprocess.check_output([*args, "--verify", summary], cwd=ROOT, text=True).strip()
        raw = (private / "summary.json").read_bytes()
        if verified != summary or sha256(raw).hexdigest() != summary:
            raise ValueError("private recount mismatch")
        doc = json.loads(raw)
        if doc["purpose"] != "contract_fixture" or doc["independent_acceptance"] != "NOT_RUN":
            raise ValueError("expected fixture only")
        arms = []
        for a in doc["arms"]:
            metrics = a["metrics"]
            if set(metrics["cpu_by_length"]) != {"2-4", "20+"}:
                raise ValueError("missing history lengths")
            arms.append(dict(key=a["key"], predictions_sha256=a["predictions_sha256"],
                             predictor_calls=metrics["predictor_calls"],
                             **{k: metrics[k] for k in TIMED}))
        return dict(doc, arms=arms, schema="s90.custodian.fixture.v1",
                    fixture_code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())


def compare(saved, actual):
    stripped = []
    for a in saved["arms"]:
        if not (all(type(a[k]) in (float, int) and isfinite(a[k]) and a[k] > 0 for k in TIMED)
                and a["cpu_ms_p95"] <= a["cpu_ms_p99"] <= a["cpu_total_ms"] <= actual["cpu_ms_per_arm"]
                and type(a["peak_rss_bytes"]) is int and a["peak_rss_bytes"] <= actual["rss_bytes_per_arm"]):
            raise ValueError("invalid resource measurement")
        stripped.append({k: v for k, v in a.items() if k not in TIMED})
    fresh = [{k: v for k, v in a.items() if k not in TIMED} for a in actual["arms"]]
    if json.dumps(dict(saved, arms=stripped), sort_keys=True) != json.dumps(dict(actual, arms=fresh), sort_keys=True):
        raise ValueError("fixture drift")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.write and subprocess.check_output(["git", "status", "--short", "--", "scripts", "s90_lanes",
                                              "baselines", "s90_integrated"], cwd=ROOT):
        raise ValueError("commit implementation and test inputs first")
    doc = execute()
    compare(doc if args.write else json.loads(OUTPUT.read_bytes()), doc)
    if args.write:
        publish_json(OUTPUT, (json.dumps(doc, indent=2, sort_keys=True)+"\n").encode(), create_only=True)
    print(doc["counts"], doc["independent_acceptance"])


if __name__ == "__main__":
    main()
