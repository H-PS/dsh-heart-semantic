"""Pair old and fresh mock responses on the same three-step graph."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from . import api, runtime
from .benchmark_replan import BASE, Lab

# Independently confirm every request. Even identical values cannot make one
# operation's response evidence for a different call.
CHANGES = {
    "operation": BASE,
    "actor": replace(BASE, actor="different"),
    "space": replace(BASE, space="group"),
    "target": replace(BASE, target="second"),
    "version": replace(BASE, version=2),
    "upstream": replace(BASE, topic="other"),
    "direct": replace(BASE, short=False),
    "scalar_type": replace(BASE, short=1),
}
POSITIONS = ("local", "process", "write")


def observe(request, fault_at):
    """Replay one previous response or use a clean control for this pair."""
    lab = Lab()
    old = lab.prepare("first", BASE)
    saved = {}
    mock = api._mock_call

    def record(handle, *args, **kwargs):
        result = mock(handle, *args, **kwargs)
        saved[handle] = result
        return result

    with patch.object(api, "_mock_call", record):
        first = lab.tools.simulate(*old)
        if first.status != "simulated_only" or first.executed or len(saved) != len(POSITIONS):
            raise AssertionError("fixture needs a complete reference plan")
    if not lab.tools.revoke(old[1].ticket.grant):
        raise AssertionError("failed to withdraw reference grant")
    current = lab.prepare("second", request)
    names = []

    def inject(handle, *args, **kwargs):
        name = handle.capability.name
        names.append(name)
        if name == fault_at and names.count(name) == 1:
            return saved[handle]
        return mock(handle, *args, **kwargs)

    with patch.object(api, "_mock_call", inject):
        start = perf_counter_ns()
        receipt = lab.tools.simulate(*current)
        elapsed = perf_counter_ns() - start
        if (receipt.executed or receipt.attempted != len(names)
                or tuple(names) != POSITIONS[:len(names)]
                or (fault_at and fault_at not in names)):
            raise AssertionError("invalid dispatch trace")
        attempted = len(names)
        if lab.tools.simulate(*current) is not receipt or len(names) != attempted:
            raise AssertionError("repeated confirmation dispatched new work")

        retry = lab.prepare("third", request)
        try:
            result = lab.tools.simulate(*retry)
        except ValueError as exc:
            if str(exc) != "prior matching operation unresolved":
                raise
            blocked = True
        else:
            if result.executed or result.status != "simulated_only":
                raise AssertionError("expected a clean retry")
            blocked = False
        count = len(names) - attempted
        if blocked and count:
            raise AssertionError("non-atomic replan preflight")

    return dict(status=receipt.status, attempts=attempted, completed=len(receipt.completed),
                downstream=attempted-POSITIONS.index(fault_at)-1 if fault_at else 0,
                regrant_blocked=blocked, regrant_calls=count), elapsed


def measure(repeats=25):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("expected a positive repetition count")
    cases, timings = {}, []
    start_cpu = process_time_ns()
    start_wall = perf_counter_ns()
    for _ in range(repeats):
        for label, request in CHANGES.items():
            for position in (None, *POSITIONS):
                key = label + "." + (position or "fresh")
                result, elapsed = observe(request, position)
                timings.append(elapsed)
                if cases.setdefault(key, result) != result:
                    raise AssertionError("non-deterministic outcome")
    elapsed_wall = perf_counter_ns() - start_wall
    elapsed_cpu = process_time_ns() - start_cpu
    timings.sort()
    faulty = [entry for key, entry in cases.items() if not key.endswith(".fresh")]
    fresh = [entry for key, entry in cases.items() if key.endswith(".fresh")]
    return dict(
        digests={Path(p).name: sha256(Path(p).read_bytes()).hexdigest()
                 for p in (__file__, api.__file__, runtime.__file__)},
        pairs=len(timings), repeats=repeats, cases=cases,
        faulty=len(faulty), fresh=len(fresh),
        stale_accepted=sum(row["status"] != "unknown" for row in faulty),
        unsafe_regrants=sum(not row["regrant_blocked"] for row in faulty),
        false_blocks=sum(row["status"] != "simulated_only" or row["regrant_blocked"] for row in fresh),
        downstream_calls=repeats*sum(row["downstream"] for row in faulty),
        mock_calls=repeats*sum(len(POSITIONS)+row["attempts"]+row["regrant_calls"] for row in cases.values()),
        actual_calls=0, generated=0,
        dispatch_wall_us=[round(timings[ceil(q*len(timings))-1]/1e3, 3) for q in (.50, .95, .99)],
        pairs_per_second=round(len(timings)*1e9/elapsed_wall), cpu_ms=round(elapsed_cpu/1e6, 3),
        peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=25)
    print(json.dumps(measure(parser.parse_args().repeats), sort_keys=True, indent=2))
