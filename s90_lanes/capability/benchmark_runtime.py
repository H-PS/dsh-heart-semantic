"""Fresh-process CPU cost and retry counts for the two-step local simulator."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from . import api
from .runtime import Principal, Target, ToolRuntime


def _validate(mode, runs):
    if mode not in ("registry", "runtime") or type(runs) is not int or runs < 1:
        raise ValueError("expected registry/runtime and a positive sample count")


def experiment(mode, runs=1000):
    _validate(mode, runs)
    registry = api.Manifest("fixture", 1, (
        api.Capability("lookup", "lookup", ("topic",), ("facts",), input_types=("text",)),
        api.Capability("write", "draft", ("brief",), ("card",), ("facts",), input_types=("boolean",)),
    ))
    manager = api.CapabilityManager((registry,))
    lookup, write = manager.install("fixture", registry)
    values = {lookup: {"topic": "示例主题"}, write: {"brief": True}}
    goals = ("card",)
    target = Target("room", "draft", 1)
    owner = Principal("actor", target.space)
    runtime = ToolRuntime(manager, capacity=runs)
    runtime.publish(target)
    grant = runtime.grant(owner, target, (lookup, write))
    preview = runtime.preview
    samples = []

    def operation(index):
        if mode == "registry":
            return len(manager.simulate(manager.preview(goals, values), values))
        ticket = preview(owner, grant, f"op{index}", goals, values)
        approval = runtime.confirm(owner, ticket, values)
        return len(runtime.simulate(owner, approval, values).completed)

    cpu_start = process_time_ns()
    wall_start = perf_counter_ns()
    for index in range(runs):
        start = perf_counter_ns()
        count = operation(index)
        samples.append(perf_counter_ns() - start)
        if count != 2:
            raise AssertionError("unexpected batch size")
    wall_ns = perf_counter_ns() - wall_start
    cpu_ms = (process_time_ns() - cpu_start) / 1e6
    samples.sort()
    return dict(mode=mode, runs=runs, cpu_ms=round(cpu_ms, 3),
                wall_us=[round(samples[ceil(runs*p)-1] / 1e3, 3) for p in (.50, .95, .99)],
                throughput_per_second=round(runs*1e9 / wall_ns),
                peak_kib=getrusage(RUSAGE_SELF).ru_maxrss, mock_steps=runs*2,
                actual_calls=0, generated=0)


def retries(mode, runs=128):
    _validate(mode, runs)
    manifest = api.Manifest("fixture", 1, (
        api.Capability("read", "lookup", ("topic",), ("facts",), input_types=("text",)),))
    manager = api.CapabilityManager((manifest,))
    handle, = manager.install("fixture", manifest)
    values = {handle: {"topic": "例一"}}
    changed = {handle: {"topic": "例二"}}
    goals = ("facts",)
    owner, target = Principal("actor", "room"), Target("room", "draft", 1)
    if mode == "registry":
        plan = manager.preview(goals, values)

        def dispatch(fields):
            try:
                manager.simulate(plan, fields)
            except TimeoutError:
                return "unknown"
            return "simulated_only"
    else:
        tools = ToolRuntime(manager)
        tools.publish(target)
        grant = tools.grant(owner, target, (handle,))
        ticket = tools.preview(owner, grant, "first", goals, values)
        consent = tools.confirm(owner, ticket, values)

        def dispatch(fields):
            try:
                return tools.simulate(owner, consent, fields).status
            except ValueError as exc:
                if str(exc) != "changed inputs":
                    raise
                return "rejected"

    with ThreadPoolExecutor(max_workers=16) as pool:
        with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
            mismatches = list(pool.map(dispatch, [changed]*runs))
            drift = sink.call_count
        with patch.object(api, "_mock_call", side_effect=TimeoutError()) as sink:
            replies = list(pool.map(dispatch, [values]*runs))
            attempts = sink.call_count
    expected = (runs, runs) if mode == "registry" else (0, 1)
    mismatch_status = "simulated_only" if mode == "registry" else "rejected"
    if ((drift, attempts) != expected or replies.count("unknown") != runs
            or mismatches.count(mismatch_status) != runs):
        raise AssertionError("unexpected call count")
    return dict(retries_per_case=runs, workers=16, mismatches_rejected=mismatches.count("rejected"),
                changed_input_calls=drift, timeout_calls=attempts, unknowns=replies.count("unknown"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["registry", "runtime"])
    mode = parser.parse_args().mode
    print(json.dumps(dict(**experiment(mode), **retries(mode)), sort_keys=True))
