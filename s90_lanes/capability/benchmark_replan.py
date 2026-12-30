"""Compare local quarantine policy on isolated plan pairs. No real tools or data."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from . import api, runtime
from .runtime import Principal, Target, ToolRuntime


BUNDLE = api.Manifest("fixture", 1, (
    api.Capability("addon", "observe", ("view",), ("side",)),
    api.Capability("local", "lookup", ("topic",), ("facts", "local_note")),
    api.Capability("other", "lookup", ("topic",), ("facts", "other_note")),
    api.Capability("process", "transform", ("format",), ("outline",), ("facts",)),
    api.Capability("write", "draft", ("short",), ("card",), ("outline",)),
))


@dataclass(frozen=True)
class Request:
    goal: str = "card"
    topic: str = "示例"
    short: bool | int = True
    style: str = "plain"
    side: str = ""
    producer: str = "local"
    both: bool = False
    actor: str = "owner"
    space: str = "room"
    target: str = "draft"
    version: int = 1


BASE = Request()
SIDE = Request(side="extra")
BOTH = Request(both=True)

# failure site, original plan, new plan, should the second batch be blocked?
CASES = {
    "exact": ("write", BASE, BASE, True),
    "changed_child": ("local", BASE, Request(style="list"), True),
    "changed_grandchild": ("local", BASE, Request(short=False), True),
    "only_root": ("local", BASE, Request(goal="local_note"), True),
    "only_prefix": ("process", BASE, Request(goal="outline"), True),
    "add_sibling": ("write", BASE, SIDE, True),
    "remove_sibling": ("write", SIDE, BASE, True),
    "change_sibling": ("write", SIDE, Request(side="second"), True),
    "change_position": ("local", BASE, SIDE, True),
    "revised_target": ("process", BASE, Request(version=2), True),
    "edited_source": ("write", BASE, Request(topic="其他"), False),
    "edited_parent": ("write", BASE, Request(style="list"), False),
    "edited_self": ("write", BASE, Request(short=False), False),
    "integer_not_boolean": ("write", BASE, Request(short=1), False),
    "different_source": ("write", BASE, Request(producer="other"), False),
    "rewire_same_steps": ("write", BOTH, replace(BOTH, producer="other"), False),
    "completed_prefix": ("write", BASE, Request(goal="outline"), False),
    "independent": ("local", BASE, Request(goal="other_note", producer="other"), False),
    "different_owner": ("write", BASE, Request(actor="another"), False),
    "different_target": ("write", BASE, Request(target="another"), False),
    "different_space": ("write", BASE, Request(space="another"), False),
}


class Lab:
    """Generate fully scoped, separately confirmed requests in one simulator."""

    def __init__(self):
        self.manager = api.CapabilityManager((BUNDLE,))
        handles = self.manager.install(BUNDLE.provider, BUNDLE)
        self.items = {h.capability.name: h for h in handles}
        self.tools = ToolRuntime(self.manager)

    def prepare(self, operation, request):
        items = self.items
        principal = Principal(request.actor, request.space)
        target = Target(request.space, request.target, request.version)
        self.tools.publish(target)
        values = {items[request.producer]: {"topic": request.topic}}
        goals = [request.goal]
        sources = {}
        if request.both:
            for source in ("local", "other"):
                values[items[source]] = {"topic": request.topic}
                goals.append(source + "_note")
            sources[items["process"], "facts"] = items[request.producer]
        if request.goal in ("outline", "card"):
            values[items["process"]] = {"format": request.style}
        if request.goal == "card":
            values[items["write"]] = {"short": request.short}
        if request.side:
            goals.append("side")
            values[items["addon"]] = {"view": request.side}
        grant = self.tools.grant(principal, target, tuple(values))
        ticket = self.tools.preview(principal, grant, operation, tuple(goals), values, sources=sources)
        return principal, self.tools.confirm(principal, ticket, values), values


def observe(failure, before, after):
    lab = Lab()
    first = lab.prepare("first", before)
    counts = []
    mock = api._mock_call

    def interrupted(item, arguments, upstream, *, attempt):
        counts.append(item.capability.name)
        if item.capability.name == failure:
            raise TimeoutError()
        return mock(item, arguments, upstream, attempt=attempt)

    with patch.object(api, "_mock_call", interrupted):
        receipt = lab.tools.simulate(*first)
        if (receipt.status != "unknown" or receipt.executed or not counts or counts[-1] != failure
                or receipt.attempted != len(counts) or len(receipt.completed) != len(counts)-1):
            raise AssertionError("timeout fixture did not reach the requested step")
    retry = lab.prepare("second", after)
    calls = []

    def record(item, arguments, upstream, *, attempt):
        calls.append(item.capability.name)
        return mock(item, arguments, upstream, attempt=attempt)

    with patch.object(api, "_mock_call", record):
        start = perf_counter_ns()
        try:
            result = lab.tools.simulate(*retry)
        except ValueError as exc:
            if str(exc) != "prior matching operation unresolved":
                raise
            blocked = True
        else:
            if result.status != "simulated_only" or result.executed or len(calls) != len(retry[2]):
                raise AssertionError("incomplete simulation")
            blocked = False
        elapsed = perf_counter_ns() - start
    if blocked and calls:
        raise AssertionError("a blocked plan dispatched one or more steps")
    return blocked, len(counts), len(calls), calls.count(failure), elapsed


def measure(repeats=50):
    if type(repeats) is not int or repeats < 1:
        raise ValueError("expected positive repetition count")
    rows = {}
    latencies = []
    cpu = process_time_ns()
    start = perf_counter_ns()
    for _ in range(repeats):
        for case, (failure, before, after, expected) in CASES.items():
            blocked, original, retry, shared, elapsed = observe(failure, before, after)
            latencies.append(elapsed)
            outcome = dict(expect_block=expected, blocked=blocked, initial_calls=original,
                           retry_calls=retry, duplicate_calls=shared if expected else 0)
            if rows.setdefault(case, outcome) != outcome:
                raise AssertionError("outcome changed across repetitions")
    wall_ns = perf_counter_ns() - start
    cpu_ns = process_time_ns() - cpu
    latencies.sort()
    digest = lambda p: sha256(Path(p).read_bytes()).hexdigest()
    return dict(runtime_sha256=digest(runtime.__file__), fixture_sha256=digest(__file__),
                pairs=len(latencies), repeats=repeats, cases=rows, actual_calls=0, generated=0,
                unsafe_retries=sum(r["expect_block"] and not r["blocked"] for r in rows.values()),
                false_blocks=sum(r["blocked"] and not r["expect_block"] for r in rows.values()),
                mock_calls=repeats*sum(r["initial_calls"]+r["retry_calls"] for r in rows.values()),
                duplicate_calls=repeats*sum(r["duplicate_calls"] for r in rows.values()),
                retry_wall_us=[round(latencies[ceil(q*len(latencies))-1]/1e3, 3) for q in (.5, .95, .99)],
                paired_throughput=round(len(latencies)*1e9/wall_ns), cpu_ms=round(cpu_ns/1e6, 3),
                peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=50)
    print(json.dumps(measure(parser.parse_args().repeats), sort_keys=True, indent=2))
