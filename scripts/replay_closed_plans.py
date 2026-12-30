"""Pair the stock planner with mandatory-step reduction on synthetic manifests."""
from collections import Counter
from random import Random
from contextlib import nullcontext
from itertools import combinations
from unittest.mock import patch

from scripts import paired_projection as paired
from scripts.paired_projection import require
from s90_lanes.capability import api


MODULE = "scripts.replay_closed_plans"
OUTPUT = paired.REPORTS / "v3/CAPABILITY-COVER-r86.json"
META = dict(parent="00693a919ada", mechanism="CAPABILITY-COVER", host="NOT_RUN",
            primary="pooled CPU p95 ratio <= 0.50 for chain, parallel, shared",
            timing="one complete preview, excluding manifest setup and verification",
            scope="ten synthetic providers, no plugin dispatch", generation_calls=0, external_calls=0)
ARMS = ("default", "direct", "closed")
LONG = ("chain", "parallel", "shared")
SHORT = ("direct", "overlap", "twins", "partial", "pinned", "ambiguous", "cycle", "tie")
SAMPLES = 240


def files():
    return ["s90_lanes/__init__.py", "s90_lanes/capability/__init__.py",
            "s90_lanes/capability/api.py", "s90_lanes/capability/runtime.py",
            "s90_lanes/capability/test_closed_plans.py", "s90_lanes/capability/test_contract.py",
            "s90_lanes/capability/test_planner.py", "scripts/replay_closed_plans.py", "scripts/test_replay_closed_plans.py"]


def fixture(case, arm, reverse=False):
    """Port and goal names are disjoint from the single private argument."""
    names = tuple(f"y{i}" for i in range(10))
    outputs = [(name,) for name in names]
    needs = [()] * 10
    goals, pin = ("y0",), None
    if case == "chain":
        goals = ("y9",)
        needs[1:] = outputs[:-1]
    elif case == "parallel":
        goals = names
    elif case == "shared":
        needs[1:] = [("y0",)] * 9
        goals = names[1:9]
    elif case == "overlap":
        outputs = [names[:i] + names[i+1:] for i in range(10)]
        goals = names
    elif case == "twins":
        outputs = [names[:5], names[5:]] * 5
        goals = names
    elif case == "partial":
        goals = ("y6", "tail")
        needs[1:7] = outputs[:6]
        outputs[7:] = [("tail",)] * 3
    elif case in ("pinned", "ambiguous"):
        goals = ("y2",)
        outputs[1] = ("y0",)
        needs[2] = ("y0",)
        if case == "pinned":
            pin = 1
    elif case == "cycle":
        needs[0], needs[1] = ("y1",), ("y0",)
    elif case == "tie":
        goals = ("end",)
        outputs[2:4] = [("end",)] * 2
        needs[2], needs[3] = outputs[1], outputs[0]
    else:
        require(case == "direct", "unknown case")
    specs = tuple(api.Manifest(f"p{i}", 1, (
        api.Capability(f"op{i}", "lookup", ("index",), out, req, input_types=("integer",)),
    )) for i, (out, req) in enumerate(zip(outputs, needs, strict=True)))
    manager = api.CapabilityManager(specs, closed_plans=arm != "default")
    for spec in specs[::-1] if reverse else specs:
        manager.install(spec.provider, spec)
    handles = manager.discover()
    args = {h: {"index": i} for i, h in enumerate(handles)}
    if reverse:
        args = dict(reversed(args.items()))
    sources = {} if pin is None else {(handles[2], "y0"): handles[pin]}
    return manager, handles, goals, args, sources


def expected(case):
    """Declared step order and edge witnesses independent of search."""
    steps = {
        "chain": list(range(10)), "parallel": list(range(10)), "shared": list(range(9)),
        "direct": [0], "overlap": [0, 1], "twins": [0, 1], "partial": [0, 7, 1, 2, 3, 4, 5, 6],
        "pinned": [1, 2], "tie": [0, 3],
    }
    edges = {
        "chain": [(i-1, i) for i in range(1, 10)], "shared": [(0, i) for i in range(1, 9)],
        "partial": [(i-1, i) for i in range(1, 7)], "pinned": [(1, 2)], "tie": [(0, 3)],
    }
    if case in ("ambiguous", "cycle"):
        return dict(error="ambiguous dependency" if case == "ambiguous" else "unreachable goals")
    links = [[i, "y0" if case == "pinned" else f"y{i}", j] for i, j in edges.get(case, [])]
    return dict(steps=steps[case], links=links)


def validate(case, result):
    require(paired.encode(result) == paired.encode(expected(case)), "wrong plan or refusal")


def perform(fixture_data):
    manager, _, goals, args, sources = fixture_data
    try:
        return manager.preview(goals, args, sources=sources)
    except ValueError as exc:
        return str(exc)


def describe(data, plan):
    if type(plan) is str:
        return dict(error=plan)
    manager, handles, goals, _, _ = data
    require(plan.goals == goals and plan.executed is False and plan.status == "preview_only"
            and manager.is_current(plan), "invalid preview")
    return dict(steps=[handles.index(item) for item in plan.steps],
                links=[[handles.index(link.producer), link.output, handles.index(link.consumer)]
                       for link in plan.links])


def arm_context(arm):
    # Remove only mandatory closure. Direct matches and validation stay enabled.
    if arm == "direct":
        return patch.object(api, "_required_steps", lambda *_: set())
    return nullcontext()


def observe(case, arm, data):
    visits = 0

    def counted(*args):
        nonlocal visits
        for group in combinations(*args):
            visits += 1
            yield group

    with arm_context(arm), patch.object(api, "combinations", counted):
        result = describe(data, perform(data))
    validate(case, result)
    return dict(result=result, subsets=visits)


def varied_cases(count, reverse):
    """Contrast competing, independent and acyclic catalogs, 6 to 10 providers."""
    rng = Random(86031)
    by_family = [Counter() for _ in range(3)]
    records = []
    for i in range(count):
        n = rng.randint(6, 10)
        names = [f"n{x}" for x in range(n)]
        outputs = [tuple(rng.sample(names, rng.randint(1, 3))) for _ in names]
        dependencies = [tuple(rng.sample(names, rng.choice([0, 0, 1, 1, 2]))) for _ in names]
        family = i % 3
        if family:
            outputs = [(name,) for name in names]
            dependencies = [()] * n
            if family == 1:
                outputs[-2] = outputs[-1]
            else:
                dependencies = [tuple(rng.sample(names[:j], rng.randint(0, min(3, j))))
                                for j in range(n)]
                outputs[-1] = outputs[-2]
        pins = {}
        for j, fields in enumerate(dependencies):
            for field in fields:
                choices = [x for x, row in enumerate(outputs) if x != j and field in row]
                if choices and rng.random() < .6:
                    pins[j, field] = rng.choice(choices)
        specs = [api.Manifest(f"k{x}", 1, (api.Capability(f"op_k{x}", "lookup", (),
                                                        outputs[x], dependencies[x]),))
                 for x in range(n)]
        rng.shuffle(specs)
        goals = tuple(rng.sample(names, rng.randint(1, min(n, 6))))
        if family and names[-2] not in goals:
            goals = tuple(dict.fromkeys((*goals, names[-family])))
        plans = []
        for closed in (False, True):
            manager = api.CapabilityManager(tuple(specs), closed_plans=closed)
            for spec in specs[::-1] if reverse else specs:
                manager.install(spec.provider, spec)
            handles = manager.discover()
            args = {h: {} for h in (handles if reverse else reversed(handles))}
            routes = {(handles[a], field): handles[c] for (a, field), c in pins.items()}
            data = manager, handles, goals, args, routes
            plans.append(describe(data, perform(data)))
        require(plans[0] == plans[1], f"catalog difference at {i}")
        records.append(plans[0])
        by_family[family][plans[0].get("error", "ok")] += 1
    return dict(families=[dict(c) for c in by_family], trace=paired.digest(records))


def cases(smoke):
    return LONG + (SHORT[:1] if smoke else SHORT)


def counts(smoke):
    return {f"{arm}-{case}": 3 if smoke else SAMPLES for arm in ARMS for case in cases(smoke)}


def measure(seed, smoke, reverse):
    timing = paired.Timings()
    proof = {}
    panel = cases(smoke)
    for case in panel[::-1] if reverse else panel:
        inputs = {arm: fixture(case, arm, reverse) for arm in ARMS}
        proof[case] = {arm: observe(case, arm, inputs[arm]) for arm in ARMS}
        for i in range(3 if smoke else SAMPLES):
            offset = (seed+i) % len(ARMS)
            order = ARMS[offset:] + ARMS[:offset]
            for arm in order[::-1] if reverse else order:
                data = inputs[arm]
                with arm_context(arm):
                    result = timing.measure(f"{arm}-{case}", lambda: perform(data))
                validate(case, describe(data, result))
    if not smoke:
        proof["varied"] = varied_cases(3000, reverse)
    return proof, timing.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, counts)
