"""Reopen a fresh local simulator after each timeout. Only synthetic inputs."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from . import api, benchmark_replan, runtime
from .benchmark_replan import CASES, Lab


def fresh(path, generation):
    lab = Lab()
    if generation is not None:
        from .quarantine import Quarantine
        lab.tools = runtime.ToolRuntime(lab.manager, quarantine=Quarantine(path, generation))
    return lab


def observe(path, mode, failure, before, after):
    generation = None
    if mode == "durable":
        from .quarantine import Quarantine
        generation = Quarantine.provision(path).generation

    lab = fresh(path, generation)
    initial = lab.prepare("first", before)
    mock = api._mock_call
    calls = []

    def stop(handle, *args, **kwargs):
        calls.append(handle.capability.name)
        if calls[-1] == failure:
            raise TimeoutError()
        return mock(handle, *args, **kwargs)

    with patch.object(api, "_mock_call", stop):
        start = perf_counter_ns()
        receipt = lab.tools.simulate(*initial)
        first_ns = perf_counter_ns() - start
    if (receipt.status != "unknown" or receipt.executed or calls[-1] != failure
            or receipt.attempted != len(calls) or len(receipt.completed) != len(calls) - 1):
        raise AssertionError("did not reach intended timeout")
    del lab
    lab = fresh(path, generation)
    retry = lab.prepare("second", after)
    second = []

    def record(handle, *args, **kwargs):
        second.append(handle.capability.name)
        return mock(handle, *args, **kwargs)

    with patch.object(api, "_mock_call", record):
        start = perf_counter_ns()
        try:
            outcome = lab.tools.simulate(*retry)
        except ValueError as exc:
            if str(exc) != "prior matching operation unresolved" or second:
                raise
            blocked = True
        else:
            if (outcome.status != "simulated_only" or outcome.executed
                    or len(second) != len(retry[2])):
                raise AssertionError("incomplete simulation")
            blocked = False
        second_ns = perf_counter_ns() - start
    return dict(blocked=blocked, initial=len(calls), retry=len(second)), first_ns, second_ns


def measure(mode, repeats=5):
    if mode not in ("memory", "durable") or type(repeats) is not int or repeats < 1:
        raise ValueError("invalid benchmark parameters")
    rows, first, retry = {}, [], []
    files = [__file__, benchmark_replan.__file__, api.__file__, runtime.__file__]
    if mode == "durable":
        from . import quarantine
        files.append(quarantine.__file__)
    cpu = process_time_ns()
    start = perf_counter_ns()
    with TemporaryDirectory() as root:
        for index in range(repeats):
            for key, (failure, before, after, expected) in CASES.items():
                path = Path(root) / f"{index}-{key}.db"
                row, initial_ns, retry_ns = observe(path, mode, failure, before, after)
                first.append(initial_ns)
                retry.append(retry_ns)
                row["expected"] = expected
                if rows.setdefault(key, row) != row:
                    raise AssertionError("non-deterministic outcome")
    wall_ns = perf_counter_ns() - start
    cpu_ns = process_time_ns() - cpu

    def quantiles(samples):
        samples.sort()
        return [round(samples[ceil(q * len(samples)) - 1] / 1e3, 3) for q in (.50, .95, .99)]

    return dict(mode=mode, repeats=repeats, cases=rows, pairs=len(first),
                digests={Path(p).name: sha256(Path(p).read_bytes()).hexdigest() for p in files},
                unsafe_retries=sum(r["expected"] and not r["blocked"] for r in rows.values()),
                false_blocks=sum(not r["expected"] and r["blocked"] for r in rows.values()),
                initial_calls=repeats * sum(r["initial"] for r in rows.values()),
                retry_calls=repeats * sum(r["retry"] for r in rows.values()),
                unsafe_prefix_or_retry_calls=repeats * sum(r["retry"] for r in rows.values() if r["expected"]),
                actual_calls=0, generated=0, initial_wall_us=quantiles(first), retry_wall_us=quantiles(retry),
                pairs_per_second=round(len(first) * 1e9 / wall_ns, 2), cpu_ms=round(cpu_ns / 1e6, 3),
                peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["memory", "durable"])
    parser.add_argument("--repeats", type=int, default=5)
    print(json.dumps(measure(**vars(parser.parse_args())), indent=2, sort_keys=True))
