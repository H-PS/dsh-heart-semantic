"""Compare cancellation boundaries on a fixed four-provider offline route."""
import argparse
from collections import Counter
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
from tempfile import NamedTemporaryFile
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.gateway import Gateway, ProviderResult, ProviderSpec

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/GATEWAY18-r33.json"
SEEDS = (11, 23, 47)
ROUTE = ("first", "second", "third", "last")
ARMS = ("legacy", "bound", "wrong_scope")
OUTCOMES = {
    "failed": ("failed", 2, 3), "unpriced": ("failed", 2, None),
    "completed": ("completed", 2, 3), "completed_unpriced": ("completed", 2, None),
    "cancelled": ("cancelled", 1, 1), "unknown": ("unknown", 1, None),
    "missing_reply": ("unknown", None, None), "interrupt": ("unknown", None, None),
    "overrun": ("unknown", 6, None),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def panel(smoke):
    if smoke:
        return [((), "failed"), (("missing", "budget"), "interrupt"), (("failed",), "unpriced"),
                (("missing", "budget", "failed"), "completed")]
    return [(prefix, outcome) for position in range(len(ROUTE))
            for prefix in product(("failed", "missing", "budget"), repeat=position) for outcome in OUTCOMES]


def exercise(prefix, outcome, arm):
    gateway = Gateway()
    calls, decisions = [], []
    target = ROUTE[len(prefix)]
    status, units, fee = OUTCOMES[outcome]

    def respond(name, request):
        calls.append(name)
        if name != target:
            if name == ROUTE[-1]:
                return ProviderResult("completed", 3, True, 4)
            return ProviderResult("failed", 1, True, 2)
        if arm == "legacy":
            decisions.append(gateway.cancel(request["operation"]))
        elif arm == "bound":
            decisions.append(gateway.stop_remaining(**request))
        else:
            try:
                decisions.append(gateway.stop_remaining(**dict(request, scope="different")))
            except ContractError:
                decisions.append("rejected")
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome == "missing_reply":
            return None
        if outcome == "overrun":
            return ProviderResult("completed", 6, True, 7)
        return ProviderResult(status, units, fee is not None, fee)

    for index, name in enumerate(ROUTE):
        kind = prefix[index] if index < len(prefix) else "available"
        if kind != "missing":
            spec = ProviderSpec(name, 1, int(kind != "budget"), 5)
            gateway.register(spec, lambda request, provider=name: respond(provider, request))
    binding = dict(operation="op", scope="window", input_digest=digest([prefix, outcome]), requested_units=5)
    start = process_time_ns()
    try:
        receipt = gateway.submit(**binding, providers=ROUTE)
    except KeyboardInterrupt:
        if outcome != "interrupt":
            raise
        receipt = None
    elapsed = process_time_ns() - start
    require((receipt is None) == (outcome == "interrupt"), "wrong interruption")
    replay = gateway.submit(**binding, providers=ROUTE)
    if receipt is None:
        receipt = gateway.submit(**binding, providers=ROUTE)
    require(receipt == replay and not gateway.stop_remaining(**binding), "unstable replay")

    earlier = [name for name, kind in zip(ROUTE, prefix) if kind == "failed"]
    suffix = ROUTE[len(prefix) + 1:]
    blocked = arm == "bound" and bool(suffix)
    later = suffix if outcome == "failed" and not blocked else ()
    decision = "rejected" if arm == "wrong_scope" else blocked
    require(decisions == [decision], "unexpected stop acknowledgement")
    require(receipt.get("blocked_fallbacks") == (list(suffix) if blocked else None), "wrong boundary")
    require(calls == [*earlier, target, *later] and receipt["calls"] == len(calls), "dispatch mismatch")
    require([entry["provider"] for entry in receipt["attempts"]] == list(ROUTE[:len(prefix)+1+len(later)]),
            "attempt sequence")
    for name, spent in gateway.usage().items():
        reserved = 6 if name == target and outcome == "overrun" else 5
        require(spent == dict(calls=calls.count(name), units=reserved*calls.count(name)), "budget mismatch")
    expected = "degraded" if later or (status == "completed" and prefix) else status
    used = None if units is None else len(earlier) + units + (len(later)+2 if later else 0)
    cost = None if fee is None else 2*len(earlier) + fee + (2*len(later)+2 if later else 0)
    require((receipt["status"], receipt["used_units"], receipt["cost_units"], receipt["cost_status"]) ==
            (expected, used, cost, "unknown" if fee is None else "known"), "receipt mismatch")
    return receipt, calls, decision, elapsed


def compare(smoke=False):
    cases = panel(smoke)
    totals = {arm: Counter(calls=0, later_calls=0, accepted=0, rejected=0, duplicates=0, unknown_cost=0)
              for arm in ARMS}
    samples = {arm: [] for arm in ARMS}
    trace = []
    prevented = Counter()
    preserved = preserved_unknown = 0
    start = perf_counter_ns()
    for index, (prefix, outcome) in enumerate(cases):
        results = {}
        shift = index % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            receipt, calls, decision, elapsed = exercise(prefix, outcome, arm)
            samples[arm].append(elapsed)
            totals[arm].update(calls=len(calls), later_calls=len(calls)-1-prefix.count("failed"),
                               accepted=int(decision is True), rejected=int(decision == "rejected"),
                               duplicates=1, unknown_cost=int(receipt["cost_status"] == "unknown"))
            results[arm] = receipt
        require(results["legacy"] == results["wrong_scope"], "foreign stop changed receipt")
        legacy = results["legacy"]
        bound = dict(results["bound"])
        bound.pop("blocked_fallbacks", None)
        depth = legacy["calls"] - bound["calls"]
        if depth:
            require(depth > 0 and bound["attempts"] == legacy["attempts"][:-depth], "changed dispatched prefix")
            prevented[str(depth)] += 1
        else:
            require(bound == legacy, "stop rewrote existing outcome")
            preserved += 1
            preserved_unknown += int(legacy["cost_status"] == "unknown")
        trace.append(results)
    wall = perf_counter_ns() - start
    cpu = {arm: [sorted(values)[ceil(len(values)*quantile)-1]/1e6 for quantile in (.5, .95, .99)]
           for arm, values in samples.items()}
    return dict(evidence=dict(pairs=len(cases), arms=totals, prevented_by_depth=prevented,
                              preserved=preserved, preserved_unknown_cost=preserved_unknown,
                              input_sha256=digest(cases), trace_sha256=digest(trace)),
                cpu_ms=cpu, cases_per_s=len(cases)*1e9/wall, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def sources():
    paths = ("s90_lanes/gateway.py", "s90_lanes/test_gateway.py", "s90_lanes/test_gateway_stop.py",
             "s90_lanes/integration/views.py", "s90_integrated/schema.py", "scripts/replay_gateway_stops.py",
             "scripts/test_gateway_stops.py")
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}


def measure(smoke=False):
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inputs = sources()
    runs = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        command = [sys.executable, "-B", "-m", "scripts.replay_gateway_stops", "--worker"]
        start = perf_counter_ns()
        raw = subprocess.check_output(command + (["--smoke"] if smoke else []), cwd=ROOT,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=60)
        runs.append(dict(json.loads(raw), seed=seed, cold_total_ms=(perf_counter_ns()-start)/1e6))
    require(inputs == sources(), "changed inputs")
    return dict(schema="s90.gateway.stops.v1", origin="synthetic local adapters", host="NOT_RUN",
                blind="NOT_RUN", external_calls=0, runs=runs, source_commit=head, source_sha256=inputs)


def verify(doc, smoke=False):
    require(doc["schema"] == "s90.gateway.stops.v1" and doc["origin"] == "synthetic local adapters"
            and doc["host"] == doc["blind"] == "NOT_RUN" and type(doc["external_calls"]) is int
            and doc["external_calls"] == 0 and doc["source_sha256"] == sources()
            and re.fullmatch("[a-f0-9]{40}", doc["source_commit"]), "wrong scope or inputs")
    require(tuple(run["seed"] for run in doc["runs"]) == (SEEDS[:1] if smoke else SEEDS), "wrong runs")
    expected = digest(compare(smoke)["evidence"])
    for run in doc["runs"]:
        require(digest(run["evidence"]) == expected, "comparison drift")
        require(run["cpu_ms"].keys() == set(ARMS), "wrong arms")
        for cpu in run["cpu_ms"].values():
            values = (*cpu, run["cold_total_ms"], run["cases_per_s"], run["rss_kib"])
            require(len(cpu) == 3 and all(type(value) in (int, float) and isfinite(value) and value > 0
                                         for value in values) and cpu[0] <= cpu[1] <= cpu[2] <= run["cold_total_ms"],
                    "invalid measurement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("smoke", "check", "write"):
        modes.add_argument("--" + mode, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(compare(args.smoke), allow_nan=False))
        return
    if args.write:
        require(not subprocess.check_output(["git", "status", "--short", "--", *sources()], cwd=ROOT),
                "commit comparison inputs first")
    report = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    verify(report, args.smoke)
    if args.write:
        with NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write((json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n").encode())
        try:
            require(json.loads(temp.read_bytes()) == report, "incomplete write")
            temp.chmod(0o644)
            temp.replace(OUTPUT)
        finally:
            temp.unlink(missing_ok=True)
    print(report["runs"][0]["evidence"])


if __name__ == "__main__":
    main()
