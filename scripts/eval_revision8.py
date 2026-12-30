"""Independent revision-8 contrasts. Check the seal before scoring an immutable Git snapshot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from math import ceil
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/s90-final/v3"
DATA = REPORT / "REVISION8-cases.jsonl"
SEAL = REPORT / "REVISION8-freeze.json"
BASELINE = "843ac2f6c1b5c2e0bad7adc194c1aa79125b7d37"
LOCK = "4561b99208d33ce55a7309a33c757a6032d5a0b075ba708fb67865c605949d20"
GROUPS = ("withdrawal", "authority", "plan", "completion", "correction", "trajectory")
PROTOCOL = ("scripts/eval_revision7.py", "scripts/audit_v3_scopes.py", "s90_integrated/schema.py")
SCORER = ("scripts/eval_revision8.py", "scripts/test_eval_revision8.py")
EXPORT = (
    *PROTOCOL[:2], ":(glob)s90_integrated/*.py", "s90_integrated/contract.json",
    ":(glob)s90_lanes/*.py", ":(glob)s90_lanes/*.json", "s90_lanes/argument/weights.json",
    *(f":(glob)s90_lanes/{lane}/*.py" for lane in
      ("predicate", "predicate/data", "argument", "crossturn", "joint", "integration", "research")),
    ":(glob)baselines/s89_b/*.py", ":(glob)baselines/s89_b/models/*.json",
    "baselines/s89_b/contract.json", "baselines/s89_b/lexicon.txt", ":(exclude,glob)**/test*.py",
)


def digest(data):
    return sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def validate_pairs(rows):
    from scripts.eval_revision7 import labels

    pairs = defaultdict(list)
    seen = set()
    for row in rows:
        if set(row) != {"family", "arm", "turns", "targets", "deny"}:
            raise ValueError("unexpected case fields")
        if type(row["arm"]) is not int or not re.fullmatch(r"[a-z]+/[0-9]{2}", row["family"]):
            raise ValueError("invalid family or arm")
        if not labels(row) or sorted(set(row["deny"])) != row["deny"]:
            raise ValueError("missing target or duplicate exclusion")
        signature = tuple((turn["speaker"], turn["text"]) for turn in row["turns"])
        if signature in seen:
            raise ValueError("duplicate dialogue")
        seen.add(signature)
        pairs[row["family"]].append(row)
    groups = Counter(family.split("/")[0] for family in pairs)
    if groups != Counter({group: 4 for group in GROUPS}):
        raise ValueError("expected four pairs per group")
    lengths = []
    for family, arms in pairs.items():
        if sorted(row["arm"] for row in arms) != [0, 1]:
            raise ValueError("incomplete pair")
        left, right = arms
        if (len(left["turns"]) != len(right["turns"]) or left["targets"] == right["targets"]
                or sum(first != second for first, second in zip(left["turns"], right["turns"])) != 1):
            raise ValueError("expected a single-turn contrast")
        if family.startswith("trajectory/"):
            length = len(left["turns"])
            lengths.append(length)
            if not any(15 <= target.get("index", -1) - target["turn"] and target["index"] < length - 1
                       for arm in arms for target in arm["targets"]):
                raise ValueError("missing distant revision with suffix")
    if sorted(lengths) != [20, 28, 36, 50]:
        raise ValueError("unexpected trajectory lengths")


def load_cases(data):
    if digest(data) != LOCK:
        raise ValueError("revision-8 digest mismatch")
    rows = [json.loads(line) for line in data.splitlines()]
    validate_pairs(rows)
    return rows


def manifest(rows, snapshot):
    files = {name: digest((snapshot / name).read_bytes()) for name in PROTOCOL}
    files.update({name: digest((ROOT / name).read_bytes()) for name in SCORER})
    return dict(baseline=BASELINE, sha256=LOCK, files=files, pairs=len(rows) // 2,
                cases=len(rows), turns=sum(len(row["turns"]) for row in rows))


def verify_seal(expected, scoring):
    if not SEAL.exists() and not scoring:
        return
    if not SEAL.is_file() or json.loads(SEAL.read_bytes()) != expected:
        raise ValueError("missing or mismatched revision-8 seal")


def latency(samples):
    ordered = sorted(samples)
    return {f"p{percent}": round(ordered[ceil(len(samples) * percent / 100) - 1] / 1e6, 3)
            for percent in (50, 95, 99)}


def evaluate(rows, inference):
    from scripts.eval_revision7 import evaluate as paired_score

    wall, cpu = [], []

    def timed(turns, owner):
        started, used = time.perf_counter_ns(), time.process_time_ns()
        result = inference(turns, owner)
        cpu.append(time.process_time_ns() - used)
        wall.append(time.perf_counter_ns() - started)
        return result

    result = paired_score(rows, timed)
    total = result["total"]
    if total["calls"] != len(wall) or total["cases"] != len(rows):
        raise RuntimeError("incomplete scoring")
    performance = dict(python=platform.python_version(), calls=len(wall),
                       first_wall_ms=round(wall[0] / 1e6, 3), wall_ms=latency(wall),
                       cpu_ms=latency(cpu), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return dict(total=total, groups=result["groups"], performance=performance)


def worker(commit, scoring):
    snapshot = Path.cwd()
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from scripts import eval_revision7 as protocol

        for name in PROTOCOL:
            module = sys.modules[name[:-3].replace("/", ".")]
            if Path(module.__file__).resolve() != snapshot / name:
                raise RuntimeError("protocol import outside snapshot")
        rows = load_cases(DATA.read_bytes())
        frozen = manifest(rows, snapshot)
        verify_seal(frozen, scoring)
        output = frozen
        if scoring:
            output = dict(engine=commit, sha256=LOCK, freeze_sha256=digest(SEAL.read_bytes()),
                          **evaluate(rows, protocol.infer))
            for name, module in sys.modules.items():
                if name.startswith(("s90_lanes.", "s90_integrated.", "baselines.s89_b.")):
                    if not Path(module.__file__).resolve().is_relative_to(snapshot):
                        raise RuntimeError("engine import outside snapshot")
    print(json.dumps(output, sort_keys=True, indent=2))


def run(commit, scoring):
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("use the full frozen commit, not a branch or working tree")
    with TemporaryDirectory(prefix="revision8-") as directory:
        archive = subprocess.check_output(["git", "archive", "--format=tar", commit, "--", *EXPORT], cwd=ROOT)
        subprocess.run(["tar", "-xf", "-"], cwd=directory, input=archive, check=True)
        subprocess.run(
            [sys.executable, "-B", "-c", "import runpy, sys; "
             "runpy.run_path(sys.argv[1])['worker'](sys.argv[2], sys.argv[3] == 'score')",
             str(Path(__file__).resolve()), commit, "score" if scoring else "check"],
            cwd=directory, check=True, env={"PYTHONHASHSEED": "0", "PYTHONNOUSERSITE": "1"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="validate and print the pre-score manifest only")
    mode.add_argument("--baseline", action="store_true", help="score the pinned development baseline")
    mode.add_argument("--engine", metavar="COMMIT", help="only after separate approval of a frozen commit")
    options = parser.parse_args()
    run(options.engine or BASELINE, not options.check)
