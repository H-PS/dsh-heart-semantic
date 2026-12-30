"""Deterministic, serial preview-only stress tests at the ten-candidate bound."""

from math import ceil
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns

from s90_lanes.capability.api import Capability, CapabilityManager, Manifest


def scenario(name):
    outputs = [(f"v{i}",) for i in range(10)]
    needs = [()] * 10
    goals = tuple(output[0] for output in outputs)
    expected = tuple(range(10))
    if name == "chain":
        needs[1:] = outputs[:-1]
        goals = outputs[-1]
    elif name == "ambiguous":
        outputs[:-1] = [("shared",)] * 9
        needs[-1] = ("shared",)
        goals, expected = outputs[-1], None
    elif name == "tie":
        outputs = [("shared",)] * 10
        goals, expected = outputs[0], (0,)
    elif name == "cover":
        outputs[:3] = [tuple("abcd"), tuple("abe"), tuple("cdf")]
        goals, expected = tuple("abcdef"), (1, 2)
    elif name != "all":
        raise ValueError("unexpected fixture")
    caps = tuple(Capability(f"op{i}", "transform", (), output, needs[i])
                 for i, output in enumerate(outputs))
    manifest = Manifest("mock", 1, caps)
    manager = CapabilityManager((manifest,))
    handles = manager.install("mock", manifest)
    bindings = {handle: {} for handle in reversed(handles)}
    wanted = None if expected is None else tuple(handles[i] for i in expected)

    def check():
        try:
            plan = manager.preview(goals, bindings)
        except ValueError as exc:
            if wanted is not None or str(exc) != "ambiguous dependency":
                raise
        else:
            if plan.steps != wanted:
                raise AssertionError("unexpected minimum")

    return check


def measure(name, runs=1000):
    check = scenario(name)
    for _ in range(100):
        check()
    samples = []
    cpu = process_time_ns()
    for _ in range(runs):
        start = perf_counter_ns()
        check()
        samples.append(perf_counter_ns() - start)
    cpu_ms = (process_time_ns() - cpu) / 1e6
    samples.sort()
    quantiles = [round(samples[ceil(runs * p) - 1] / 1e3, 2) for p in (.5, .95, .99)]
    print(name, "us", quantiles, "previews/s", round(1e9 * runs / sum(samples)),
          "cpu_ms", round(cpu_ms, 2))


if __name__ == "__main__":
    for case in ("all", "chain", "ambiguous", "tie", "cover"):
        measure(case)
    print("peak_KiB", getrusage(RUSAGE_SELF).ru_maxrss)
