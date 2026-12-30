"""Offline SIM 28–30. Replay template rebinding with independent window and box checks."""
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import inspect
from itertools import permutations, product
import json
from math import ceil, isfinite
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
from textwrap import dedent
from time import perf_counter_ns, process_time_ns

from s90_lanes.device.api import Panel, Simulator
from s90_lanes.device.test_invariants import ALL, LEFT, MID, PANEL
from scripts.export_s90_matrix import publish_json
from scripts.replay_skill36 import replay as retirement


ARMS = ("parent", "instance", "position", "both")
SEEDS = (11, 23, 47)
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/DEVICE36-r37.json"
STOPS = ("disconnect", "stop", "takeover", "expiry")
EDITS = ("same", "reordered", "unrelated", "rebuilt", "moved", "rebuilt_moved",
         "number", "revision", "version", "masked", "owner", "scope", "observe", "transfer")
COMPATIBLE = {"same", "reordered", "unrelated"}
START = dict(power=False, level=0, mute=False)
GOAL = dict(power=True, level=50, mute=True)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def reuse_for(arm):
    """Compile local ablations of reuse only. No change to the installed simulator."""
    require(arm in ARMS, "unknown arm")
    if arm == "both":
        return Simulator.reuse
    source = dedent(inspect.getsource(Simulator.reuse))
    for name, predicate in (("instance", "self._panel._instance is binding.instance"),
                            ("position", "tuple(boxes[k] for k in keys) == binding.boxes")):
        require(source.count(predicate) == 1, "changed ablation site")
        if arm != name:
            source = source.replace(predicate, "True")
    namespace = {}
    exec(compile(source, "<window ablation>", "exec"), Simulator.reuse.__globals__, namespace)
    return namespace["reuse"]


def successor(order, size, edit):
    panel = replace(PANEL)
    controls = {c.kind: c for c in panel.controls}
    a, b = order[:2]
    first, second = controls[a], controls[b]
    if edit == "reordered":
        panel = replace(panel, controls=tuple(reversed(panel.controls)))
    if edit == "number":
        panel = replace(panel, window=panel.window + 1)
    if edit == "revision":
        panel = replace(panel, revision=panel.revision + 1)
    if edit == "unrelated":
        other = order[size]
        controls[other] = replace(controls[other], sensitive=True)
    if edit in ("moved", "rebuilt_moved"):
        controls[a], controls[b] = replace(first, box=second.box), replace(second, box=first.box)
    if edit == "version":
        controls[a] = replace(first, version=first.version + 1)
    if edit == "masked":
        controls[a] = replace(first, sensitive=True)
    if edit != "reordered":
        panel = replace(panel, controls=tuple(controls.values()))
    if edit in ("rebuilt", "rebuilt_moved"):
        panel = Panel(panel.window, panel.revision, panel.bounds, panel.controls)
    return panel


def case(reuse, order, size, stop, edit):
    require(stop in STOPS and edit in EDITS and 1 <= size <= 3
            and (edit != "unrelated" or size < 3), "invalid trajectory")
    sim = Simulator(11)
    sim.connect(PANEL)
    lease = sim.grant(17, ALL, ttl=5, simulate=True)
    keys = order[:size]
    readings = START.copy()
    sim.preview(lease, {key: GOAL[key] for key in keys})
    frame = sim.sample(lease, PANEL, ALL, readings)
    for key in keys:
        approval = sim.confirm(lease, sim.current_plan(lease), frame)
        ticket = sim.simulate(lease, approval)
        readings[key] = GOAL[key]
        frame = sim.sample(lease, PANEL, ALL, readings)
        verdict = sim.verify(lease, ticket, frame)
    require(verdict.status == "complete" and verdict.proven_steps == size, "learning precondition")
    skill = sim.learn(lease)
    params = {key: START[key] for key in keys}
    approval = sim.confirm(lease, sim.preview(lease, params), frame)
    if stop == "stop":
        sim.emergency_stop()
        sim.reset()
    else:
        if stop == "takeover":
            sim.takeover()
        if stop == "expiry":
            sim.advance(5)
        sim.disconnect()
    panel = successor(order, size, edit)
    sim.connect(panel)
    scope = ALL if edit != "scope" else (MID if keys[0] == "power" else LEFT)
    lease = sim.grant(18 if edit in ("owner", "transfer") else 17, scope,
                      ttl=5, simulate=edit != "observe")
    if edit == "transfer":
        lease = sim.transfer(lease, 17)
        require(not lease.simulate, "transferred execution grant")
    for op, args in ((sim.sample, (PANEL, scope, {})), (sim.simulate, (approval,)),
                     (sim.verify, (ticket, None))):
        try:
            op(lease, *args)
        except ValueError:
            continue
        raise ValueError("accepted retired object")
    try:
        plan = reuse(sim, lease, skill, params)
    except ValueError:
        require(sim.current_plan(lease) is None and sim.status["phase"] == "idle", "partial admission")
        accepted = False
    else:
        require(sim.current_plan(lease) is plan and plan.epoch == lease.epoch and plan.done == 0
                and plan.steps == tuple(params.items()) and sim.status["phase"] == "preview",
                "incorrect preview")
        accepted = True
    require(sim.status["simulated_attempts"] == size and not sim.status["retained_frames"], "side effect")
    return accepted


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def panel(resources=None, order_of_arms=ARMS):
    results = {}
    for arm in order_of_arms:
        test = reuse_for(arm)
        accepted, total = Counter(), Counter()
        traces = []
        attempts = 0
        cpu, wall = [], []
        for order, size, stop, edit in product(permutations(START), (1, 2, 3), STOPS, EDITS):
            if size == 3 and edit == "unrelated":
                continue
            start = perf_counter_ns()
            clock = process_time_ns()
            outcome = case(test, order, size, stop, edit)
            cpu.append(process_time_ns() - clock)
            wall.append(perf_counter_ns() - start)
            accepted[edit] += outcome
            total[edit] += 1
            attempts += size
            traces.append((order, size, stop, edit, outcome))
        compatible = sum(total[k] for k in COMPATIBLE)
        results[arm] = dict(cases=len(traces), compatible=compatible,
                            missed=compatible - sum(accepted[k] for k in COMPATIBLE),
                            unexpected=sum(accepted[k] for k in total if k not in COMPATIBLE),
                            admitted=accepted, totals=total, rejected_old_objects=len(traces) * 3,
                            simulated_attempts=attempts, trace_sha256=digest(traces))
        if resources is not None:
            row = dict(samples=len(wall), per_second=round(1e9 * len(wall) / sum(wall), 3),
                       trace_sha256=results[arm]["trace_sha256"])
            for prefix, values in (("cpu_", cpu), ("", wall)):
                values.sort()
                for q in (50, 95, 99):
                    row[f"{prefix}p{q}_ns"] = values[ceil(len(values) * q / 100) - 1]
            resources[arm] = row
    return results


def validate_panel(summary):
    require(summary.keys() == set(ARMS), "missing ablation")
    totals = {edit: 48 if edit == "unrelated" else 72 for edit in EDITS}
    errors = {"parent": {"rebuilt", "moved", "rebuilt_moved"}, "instance": {"moved"},
              "position": {"rebuilt"}, "both": set()}
    for arm, row in summary.items():
        allowed = COMPATIBLE | errors[arm]
        expected = dict(cases=984, compatible=192, missed=0, unexpected=72 * len(errors[arm]),
                        admitted={edit: n if edit in allowed else 0 for edit, n in totals.items()},
                        totals=totals, rejected_old_objects=2952, simulated_attempts=1944)
        require(digest({k: row[k] for k in expected}) == digest(expected), "control mismatch")


def worker(seed, started):
    cold_ns = perf_counter_ns() - started
    resources = {}
    offset = SEEDS.index(seed)
    result = panel(resources, ARMS[offset:] + ARMS[:offset])
    return dict(seed=seed, cold_ns=cold_ns, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                panel=result, resources=resources)


def validate_worker(run, seed, reference):
    require(type(run["seed"]) is int and run["seed"] == seed and run["resources"].keys() == set(ARMS)
            and digest(run["panel"]) == digest(reference), "worker drift")
    require(all(type(run[k]) is int and run[k] > 0 for k in ("cold_ns", "rss_kib")), "worker cost")
    for arm, row in run["resources"].items():
        require(row["trace_sha256"] == reference[arm]["trace_sha256"] and type(row["samples"]) is int
                and row["samples"] == reference[arm]["cases"], "unbound measurement")
        rate = row["per_second"]
        require(type(rate) in (int, float) and isfinite(rate) and rate > 0, "throughput")
        for prefix in ("cpu_", ""):
            values = [row[f"{prefix}p{q}_ns"] for q in (50, 95, 99)]
            require(all(type(v) is int and v > 0 for v in values) and values == sorted(values), "quantiles")


def sources():
    names = ("s90_lanes/device/api.py", "s90_lanes/device/test_invariants.py",
             "s90_lanes/device/test_device.py", "s90_lanes/device/test_lifecycle.py",
             "s90_lanes/device/test_panel_identity.py", "scripts/replay_windows36.py",
             "scripts/test_replay_windows36.py", "scripts/replay_skill36.py",
             "scripts/export_s90_matrix.py", "reports/s90-final/v3/DEVICE36.json")
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def measure():
    revision = git("rev-parse", "HEAD")
    inputs = sources()
    require(not git("status", "--short", "--", *inputs), "commit inputs first")
    runs = []
    for seed in SEEDS:
        cmd = [sys.executable, "-B", "-m", "scripts.replay_windows36", "--worker"]
        raw = subprocess.check_output(cmd, input=str(perf_counter_ns()).encode(), cwd=ROOT,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=30)
        runs.append(json.loads(raw))
    return dict(schema="s90.device36.windows.v1", scope="SIM_ONLY", host="NOT_RUN",
                source_commit=revision, source_sha256=inputs, python=platform.python_version(),
                real_device_calls=0, generation_calls=0, runs=runs, retirement=retirement())


def verify(doc):
    require(doc["schema"] == "s90.device36.windows.v1" and doc["scope"] == "SIM_ONLY"
            and doc["host"] == "NOT_RUN" and doc["source_sha256"] == sources()
            and re.fullmatch("[0-9a-f]{40}", doc["source_commit"])
            and re.fullmatch(r"\d+\.\d+\.\d+", doc["python"])
            and all(type(doc[k]) is int and doc[k] == 0 for k in ("generation_calls", "real_device_calls")),
            "scope or sources changed")
    reference = panel()
    validate_panel(reference)
    require(len(doc["runs"]) == len(SEEDS), "missing run")
    for seed, run in zip(SEEDS, doc["runs"], strict=True):
        validate_worker(run, seed, reference)
    old = json.loads(OUTPUT.with_name("DEVICE36.json").read_bytes())
    current = doc["retirement"]
    require(digest(current) == digest(retirement()) and all(
        current[k] == old[k] for k in ("scope", "host", "cases", "outcomes")), "retirement drift")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(int(os.environ["PYTHONHASHSEED"]), int(sys.stdin.read()))))
        return
    doc = measure() if args.write else json.loads(OUTPUT.read_bytes())
    verify(doc)
    if args.write:
        require(doc["source_commit"] == git("rev-parse", "HEAD") and doc["source_sha256"] == sources(),
                "inputs changed during replay")
        data = (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        publish_json(OUTPUT, data, create_only=True)
    print({k: v["unexpected"] for k, v in doc["runs"][0]["panel"].items()})


if __name__ == "__main__":
    main()
