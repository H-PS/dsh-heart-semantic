"""Measure empty, returned-only and write-ahead Gateway restarts on local callbacks."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from s90_lanes.gateway import Gateway, ProviderResult, ProviderSpec
from s90_lanes.gateway_recovery import DurableGateway
from scripts.export_s90_matrix import publish_json
from scripts.gateway_process import crash_controls
from scripts import replay_gateway_stops as stops
from scripts.replay_gateway_stops import digest, require, ROOT, SEEDS

OUTPUT = ROOT / "reports/s90-final/v3/GATEWAY18-r41.json"
SCOPE = dict(schema="s90.gateway.recovery.v1", origin="temporary local adapters",
             external_calls=0, host="NOT_RUN", billing="NOT_RUN", blind="NOT_RUN")
ARMS = ("fresh", "returned", "reserved")
PREFIXES = ((), ("first",), ("absent", "first"), ("limit", "absent", "first", "second"))
METRICS = ("extra_replay_calls", "budget_extra", "budget_lost", "receipt_drift",
           "usage_drift", "unknown_to_known")


class _ReturnedOnly(DurableGateway):
    """Single-thread control, intentionally not a public recovery alternative."""

    _record = Gateway._record
    cancel = Gateway.cancel
    stop_remaining = Gateway.stop_remaining

    def submit(self, **request):
        op = request["operation"]
        initial = op not in self._receipts
        result = super().submit(**request)
        if initial:
            with self._lock:
                self._lock.append(asdict(self._receipts[op]))
        return result


def panel(smoke):
    if smoke:
        return [((), "completed", False), (PREFIXES[1], "interrupt", True),
                (PREFIXES[-1], "overrun", False), ((), "precancel", False)]
    return [*product(PREFIXES, stops.OUTCOMES, (False, True)),
            *((prefix, "precancel", False) for prefix in PREFIXES)]


def exercise(case, arm, root):
    prefix, outcome, stop = case
    route = (*prefix, "target", "last")
    req = dict(operation="op", scope="private", requested_units=5,
               providers=route, input_digest=digest(case))
    phase = "initial"
    calls = []
    decisions = []

    def respond(name, request):
        calls.append((phase, name))
        if phase != "initial" or name == "last":
            return ProviderResult("completed", 4, True, 7)
        if name != "target":
            return ProviderResult("failed", 1, True, 2)
        if stop:
            decisions.append(writer.stop_remaining(**request))
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome == "missing_reply":
            return None
        if outcome == "overrun":
            return ProviderResult("completed", 6, True, 3)
        status, used, fee = stops.OUTCOMES[outcome]
        return ProviderResult(status, used, fee is not None, fee)

    bindings = [(ProviderSpec(n, 1, int(n != "limit"), 5), lambda req, name=n: respond(name, req))
                for n in route if n != "absent"]

    def open_gateway(create):
        if arm in ("fresh", "continuous"):
            instance = Gateway()
            for spec, fn in bindings:
                instance.register(spec, fn)
            return instance
        cls = _ReturnedOnly if arm == "returned" else DurableGateway
        return cls(root / "data", root / "host", bindings, create=create)

    def close():
        if isinstance(writer, DurableGateway):
            writer.close()

    start = perf_counter_ns()
    writer = open_gateway(True)
    try:
        if outcome == "precancel":
            require(writer.cancel("op"), "pre-cancel failed")
        else:
            try:
                writer.submit(**req)
            except KeyboardInterrupt:
                if outcome != "interrupt":
                    raise
            else:
                require(outcome != "interrupt", "missed interruption")
        require(decisions == ([True] if stop else []), "wrong stop")
        initial = [n for _, n in calls]
        expected = [n for n in prefix if n not in ("limit", "absent")] + ["target"]
        if outcome == "failed" and not stop:
            expected.append("last")
        require(initial == ([] if outcome == "precancel" else expected), "initial dispatch drift")
        phase = "replay"
        if arm != "continuous":
            close()
        wall, cpu = perf_counter_ns(), process_time_ns()
        if arm != "continuous":
            writer = open_gateway(False)
        receipt = writer.submit(**req)
        second = writer.submit(**req)
        elapsed = ((process_time_ns()-cpu)/1e6, (perf_counter_ns()-wall)/1e6)
        require(receipt == second, "second replay changed")
        usage = writer.usage()
        phase = "budget"
        for name in route:
            writer.submit(**dict(req, operation="new."+name, providers=[name]))
        replay = [n for p, n in calls if p == "replay"]
        budget = [n for p, n in calls if p == "budget"]
        if arm in ("continuous", "reserved"):
            require(not replay, "protected replay issued another call")
            require(budget == [s.name for s, _ in bindings if s.max_calls and s.name not in initial],
                    "unexpected fresh budget")
            for spec, _ in bindings:
                count = int(spec.name in initial)
                units = 6 if spec.name == "target" and outcome == "overrun" else 5
                require(usage[spec.name] == dict(calls=count, units=count * units), "wrong usage")
        return (dict(replay=replay, receipt=receipt, usage=usage, budget=budget),
                (*elapsed, (perf_counter_ns()-start)/1e6))
    finally:
        close()


def distribution(times):
    result = dict(samples=len(times))
    for key, data in zip(("cpu", "wall", "total_wall"), zip(*times), strict=True):
        ordered = sorted(data)
        for p in (50, 95, 99):
            result[f"{key}_p{p}_ms"] = ordered[ceil(p*len(times)/100)-1]
    return result


def compare(smoke):
    cases = panel(smoke)
    totals = {arm: Counter(dict.fromkeys(METRICS, 0)) for arm in ARMS}
    by_outcome = {arm: Counter() for arm in ARMS}
    times = {arm: [] for arm in ARMS}
    traces = []
    start = perf_counter_ns()
    for i, case in enumerate(cases):
        expected, _ = exercise(case, "continuous", None)
        rotation = i % len(ARMS)
        trace = {}
        for arm in ARMS[rotation:]+ARMS[:rotation]:
            with TemporaryDirectory() as tmp:
                path = Path(tmp)
                for sub in ("data", "host"):
                    (path / sub).mkdir()
                result, elapsed = exercise(case, arm, path)
            times[arm].append(elapsed)
            trace[arm] = result
            calls = len(result["replay"])
            by_outcome[arm][case[1]] += calls
            totals[arm].update(
                extra_replay_calls=calls,
                budget_extra=len(set(result["budget"])-set(expected["budget"])),
                budget_lost=len(set(expected["budget"])-set(result["budget"])),
                receipt_drift=int(digest(result["receipt"]) != digest(expected["receipt"])),
                usage_drift=int(digest(result["usage"]) != digest(expected["usage"])),
                unknown_to_known=int(expected["receipt"]["cost_units"] is None
                                     and result["receipt"]["cost_units"] is not None))
        traces.append((case, expected, trace))
    require(not any(totals["reserved"].values()), "protected evidence changed")
    require([totals[k]["extra_replay_calls"] for k in ARMS] ==
            [len(cases), sum(c[1] in ("interrupt", "precancel") for c in cases), 0],
            "control did not expose repeat calls")
    evidence = dict(arms=totals, replay_by_outcome=by_outcome, panel_sha256=digest(cases),
                    trace_sha256=digest(traces), pairs=len(cases))
    return dict(evidence=evidence, resources={arm: distribution(t) for arm, t in times.items()},
                pairs_per_s=len(cases)*1e9/(perf_counter_ns()-start))


def inputs():
    names = ("scripts/gateway_process.py", "scripts/replay_gateway_recovery.py",
             "scripts/test_gateway_recovery.py", "scripts/export_s90_matrix.py",
             "s90_lanes/gateway_recovery.py", "s90_lanes/test_gateway_recovery.py")
    return {**stops.sources(), **{n: sha256((ROOT / n).read_bytes()).hexdigest() for n in names}}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def worker(smoke):
    result = compare(smoke)
    result["evidence"]["cuts"] = crash_controls()
    return dict(result, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def recount(smoke):
    return worker(smoke)["evidence"]


def measure(smoke):
    before, files = git("rev-parse", "HEAD"), inputs()
    runs = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        start = perf_counter_ns()
        raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_gateway_recovery",
                                       "--worker"], cwd=ROOT, input=json.dumps(smoke).encode(),
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=150)
        runs.append(dict(json.loads(raw), seed=seed, cold_total_ms=(perf_counter_ns()-start)/1e6))
    require(before == git("rev-parse", "HEAD") and files == inputs(), "inputs changed during replay")
    return dict(SCOPE, source_commit=before, inputs=files, runs=runs)


def verify(doc, smoke, expected):
    require(set(doc) == set(SCOPE) | {"source_commit", "inputs", "runs"}
            and all(digest(doc[k]) == digest(v) for k, v in SCOPE.items())
            and doc["inputs"] == inputs() and re.fullmatch("[a-f0-9]{40}", doc["source_commit"]),
            "invalid scope or inputs")
    seeds = SEEDS[:1] if smoke else SEEDS
    require(digest([r["seed"] for r in doc["runs"]]) == digest(seeds), "wrong process seeds")
    clocks = ("cpu", "wall", "total_wall")
    fields = {"samples", *(f"{k}_p{p}_ms" for k in clocks for p in (50, 95, 99))}
    for run in doc["runs"]:
        require(digest(run["evidence"]) == digest(expected), "wrong evidence")
        require(set(run["resources"]) == set(ARMS), "missing comparison")
        for result in run["resources"].values():
            require(set(result) == fields and type(result["samples"]) is int
                    and result["samples"] == expected["pairs"]
                    and all(type(n) in (int, float) and isfinite(n) and n > 0
                            for n in (*result.values(), run["cold_total_ms"], run["rss_kib"], run["pairs_per_s"]))
                    and all(result[f"{k}_p50_ms"] <= result[f"{k}_p95_ms"] <= result[f"{k}_p99_ms"]
                            <= run["cold_total_ms"] for k in clocks)
                    and all(result[f"wall_p{p}_ms"] <= result[f"total_wall_p{p}_ms"] for p in (50, 95, 99)),
                    "invalid measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("worker", "smoke", "write", "check"):
        modes.add_argument("--"+name, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin)), allow_nan=False))
        return
    if args.write:
        require(not git("status", "--short", "--", *inputs()), "commit inputs before measuring")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    verify(doc, args.smoke, recount(args.smoke))
    if args.write:
        require(git("rev-parse", "HEAD") == doc["source_commit"] and inputs() == doc["inputs"],
                "inputs changed before publication")
        raw = (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()
        publish_json(OUTPUT, raw, create_only=True)
    print(doc["runs"][0]["evidence"])


if __name__ == "__main__":
    main()
