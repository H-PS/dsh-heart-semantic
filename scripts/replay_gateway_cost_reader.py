"""Compare exact export bytes and inconsistent variants with two independent Node readers."""
from collections import Counter
import json
from pathlib import Path
import resource
import subprocess
from time import perf_counter_ns

from scripts import paired_projection as paired
from scripts import replay_gateway_cost_json as base

MODULE = "scripts.replay_gateway_cost_reader"
OUTPUT = paired.REPORTS / "v3/GATEWAY-READER-r75.json"
CHECKED = Path(__file__).with_name("check_gateway_cost.cjs")
ARMS = {"reader": base.CONSUMER, "checked": CHECKED}
REPEATS = 12
META = dict(mechanism="GATEWAY-COST-JSON", parent="00cc9d6178dd", arms=list(ARMS),
            primary="preserve all authoritative replies and reject all inconsistent packets",
            real_billing="NOT_RUN", generation_calls=0, external_calls=0,
            scope="local Node processes reading synthetic Python exports",
            timing="separate export costs and whole Node batch CPU, startup and pipes included",
            repeats=REPEATS)


def files():
    return [*base.files(), "s90_lanes/gateway_cost_reader.cjs", "scripts/check_gateway_cost.cjs",
            "scripts/replay_gateway_cost_reader.py", "scripts/test_gateway_cost_reader.py",
            "reports/s90-final/v3/R75-gateway-plan.md"]


def panel(smoke):
    yield from base.cases(smoke)
    if smoke:
        yield "completed", "ledger"


def samples(smoke):
    sizes = dict.fromkeys(base.ARMS, len(list(panel(smoke))))
    return dict(sizes, **{f"{kind}:{arm}": 1 if smoke else REPEATS
                                        for kind in ("original", "variant") for arm in ARMS})


def verify(expected, actual):
    paired.require(paired.encode(expected) == paired.encode(actual), "receiver decision drift")


def variants(packet, text):
    def change(**fields):
        return json.dumps(dict(packet, **fields), separators=(",", ":"), sort_keys=True)

    yield "schema", change(schema="other")
    yield "extra", change(internal=True)
    yield "duplicate", '{"calls":0,' + text[1:]
    yield "operation", change(operation="different")
    yield "progress", change(through=packet["through"] + 1)
    yield "time", change(as_of_utc=packet["as_of_utc"] + 1)
    yield "calls", change(calls=packet["calls"] + 1)
    yield "missing", change(unresolved=packet["unresolved"] + 1)
    yield "subtotal", change(known_partial=str(int(packet["known_partial"])+1))
    yield "total", change(cost_units=None if packet["cost_units"] is not None else "0")
    yield "complete", change(cost_status="known" if packet["cost_status"] == "unknown" else "unknown")
    if packet["costs"]:
        item, *rest = packet["costs"]
        for name, edits in (("source", dict(source="other")), ("version", dict(version=1)),
                            ("position", dict(position=0)), ("provider", dict(provider=""))):
            yield name, change(costs=[dict(item, **edits), *rest])
        if rest:
            yield "repeat", change(costs=[item, item, *rest[1:]])


def _child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (usage.ru_utime + usage.ru_stime) * 1000


def _process(timer, group, arm, data):
    start, cpu = perf_counter_ns(), _child_cpu()
    raw = subprocess.check_output(["node", str(ARMS[arm])], input=data, timeout=30)
    timer.rows[group+":"+arm].append(((perf_counter_ns()-start)/1e6, _child_cpu()-cpu))
    return json.loads(raw)


def _compare(timer, seed, group, batch, smoke):
    records = list(batch.values())
    data = {"reader": ("["+",".join(row[0] for row in records)+"]").encode(),
            "checked": paired.encode([row[:4] for row in records])}
    results = {}
    for i in range(1 if smoke else REPEATS):
        for name in (reversed(ARMS) if (seed+i) % 2 else ARMS):
            output = _process(timer, group, name, data[name])
            paired.require(output == results.setdefault(name, output), "unstable consumer")
    paired.require(results["reader"]["node"] == results["checked"]["node"], "engine drift")
    before = results["reader"]["rows"]
    after = results["checked"]["rows"]
    for (_, _, _, _, expected), old, actual in zip(records, before, after, strict=True):
        verify(expected, actual)
        if group == "variant":
            paired.require(old is not None, "missing baseline acceptance")
        elif old is not None:
            old = old.copy()
            paired.require(old.pop("recomputed") == old["known_partial"], "legacy sum drift")
            verify(expected, old)
        else:
            verify(expected, None)
    return results["reader"]["node"], sum(x is not None for x in before), sum(x is not None for x in after)


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    cases = list(panel(smoke))
    raw, proof = base.collect(seed, cases[::-1] if reverse else cases, timer)
    original, invalid = {}, {}
    buckets = Counter()
    allowed = 0
    for key, (target, views) in raw.items():
        text = views["decimal"].decode("ascii")
        native = json.loads(views["numbers"])
        if target == "denied":
            paired.require(text == "null" and native is None, "released denial")
            original[key] = (text, "op", 0, 0, None)
            continue
        verify(target, [native[k] for k in ("status", "calls", "cost_units", "known_partial",
                                            "unresolved")])
        expected = base.canonical(native)
        verify(expected, json.loads(text))
        binding = ("op", native["through"], native["as_of_utc"])
        original[key] = (text, *binding, expected)
        allowed += 1
        for kind, changed in variants(expected, text):
            invalid[key+":"+kind] = (changed, *binding, None)
            buckets[kind] += 1
    engine, old, new = _compare(timer, seed, "original", original, smoke)
    paired.require(old == new == allowed, "legitimate reply loss")
    other, baseline, leaked = _compare(timer, seed, "variant", invalid, smoke)
    paired.require(other == engine and baseline == len(invalid) == sum(buckets.values())
                   and leaked == 0, "variant coverage drift")
    if not smoke:
        paired.require((len(original), allowed) == (211, 68), "R74 membership drift")
    proof.update(node=engine, original_sha256=paired.digest(original),
                 variants_sha256=paired.digest(invalid), allowed=allowed, denied=len(original)-allowed,
                 variants=len(invalid), buckets=dict(buckets), parent_invalid_accepted=baseline,
                 invalid_accepted=leaked)
    return proof, timer.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, samples)
