"""Replay R75 through Node and compare host acceptance after independent observations."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from s90_integrated.schema import ContractError
from s90_lanes.gateway_cost_acceptance import CostOffer, observe_cost
from s90_lanes.gateway_invoice import InvoiceJournal, provision, invoice_pin, ledger_epoch
from scripts import paired_projection as paired
from scripts import replay_gateway_cost_reader as previous
from scripts.paired_projection import require

base = previous.base
MODULE = "scripts.replay_gateway_acceptance"
OUTPUT = paired.REPORTS / "v3/GATEWAY-ACCEPTANCE-r77.json"
ARMS = ("parent", "payload", "progress", "full")
LATE = ("withdraw", "replace", "gap", "expiry", "conflict", "charge", "reprice")
REPEATS = 5
META = dict(mechanism="GATEWAY-COST-JSON", parent="580552de350a", arms=list(ARMS),
            timing="one offer per input, repeated shared Node batches and post-parse host decisions",
            node_rss="KiB, process.resourceUsage().maxRSS just after emitting the batch",
            scope="local synthetic prices and callbacks, real billing NOT_RUN",
            primary="retain all current packets, deny changes after projection", repeats=REPEATS,
            generation_calls=0, external_calls=0)


def files():
    return [*previous.files(), str(previous.OUTPUT.relative_to(paired.ROOT)),
            "s90_lanes/gateway_cost_acceptance.py", "s90_lanes/test_gateway_cost_acceptance.py",
            "scripts/replay_gateway_acceptance.py", "scripts/test_replay_gateway_acceptance.py",
            "reports/s90-final/v3/R77-gateway-plan.md"]


def panel(smoke):
    yield from previous.panel(smoke)
    for family in ("completed", "fallback") if smoke else base.base.FAMILIES:
        for kind in LATE:
            yield family, "late_"+kind


def samples(smoke):
    n = sum(1 for _ in panel(smoke))
    repeats = 1 if smoke else REPEATS
    return dict(project=n, node=repeats, **dict.fromkeys(ARMS, n*repeats))


def check_node(peaks, smoke):
    require(type(peaks) is list and len(peaks) == (1 if smoke else REPEATS)
            and all(type(v) is int and v > 0 for v in peaks), "missing Node peak")


def parse(batch, timer, smoke):
    # Measure the exact previous consumer. Keep its response and resource
    # streams separate and require identical responses on every fresh start.
    code = "require(process.argv[1]);process.stderr.write(String(process.resourceUsage().maxRSS))"
    data = paired.encode(batch)
    reference, peaks = None, []
    for _ in range(1 if smoke else REPEATS):
        start, cpu = perf_counter_ns(), previous._child_cpu()
        result = subprocess.run(["node", "-e", code, str(previous.CHECKED)], input=data,
                                capture_output=True, check=True, timeout=30)
        timer.rows["node"].append(((perf_counter_ns()-start)/1e6, previous._child_cpu()-cpu))
        peaks.append(int(result.stderr))
        if reference is None:
            reference = result.stdout
        require(result.stdout == reference, "inconsistent Node results")
    check_node(peaks, smoke)
    return json.loads(reference), peaks


def prepare(book, data):
    prior = data["earlier"]
    if prior is not None:
        pins = list(map(invoice_pin, prior))
        if data.get("missing_first"):
            pins[0] = None
        try:
            observe_cost(book, pins=pins, now_utc=data["previous_time"])
        except ContractError:
            require(data.get("missing_first"), "failed prior observation")
        else:
            require(not data.get("missing_first"), "gap accepted")
    try:
        return CostOffer(book, data["rows"], pins=data["pins"], now_utc=data["clock"],
                         **base.base.request())
    except ContractError:
        return None


def change_price(payload):
    packet = json.loads(payload)
    item = packet["costs"][-1]
    require(item["source"] == "invoice", "missing charge")
    item["cost_units"] = str(int(item["cost_units"])+1)
    for key in ("known_partial", "cost_units"):
        packet[key] = str(int(packet[key])+1)
    return paired.encode(packet).rstrip(b"\n")


def advance(book, controls, kind):
    """A separate host handle commits after Node parsed the original."""
    if kind in ("", "reprice"):
        return
    reason = dict(withdraw="withdrawn", replace="replacement", gap="withdrawn",
                  expiry="expired", conflict="edited", charge="valid")[kind]
    change = controls[reason]
    pins = list(map(invoice_pin, change["rows"]))
    if kind == "gap":
        pins[-1] = None
    try:
        observe_cost(book, pins=pins, now_utc=change["clock"])
    except ContractError:
        require(kind in ("gap", "conflict"), "failed host update")
    else:
        require(kind not in ("gap", "conflict"), "invalid observation accepted")


def decide(name, offer, reply, clock):
    if offer is None or reply is None:
        return None
    if name == "parent":
        return reply
    if name == "payload":
        return reply if reply == offer.payload else None
    try:
        if name == "progress":
            offer.accept(offer.payload, now_utc=clock)
            return reply
        return offer.accept(reply, now_utc=clock)
    except ContractError:
        return None


def _family(stack, family, cases, timer, proof, repeats, originals, pending):
    root = Path(stack.enter_context(TemporaryDirectory()))
    receipt, usage, calls = base.fixture(root, family)
    proof["calls"] += calls
    paths = [root/"data/gateway.jsonl", root/"host/gateway.head"]
    before = [p.read_bytes() for p in paths]
    connect = base.large_gateway if family in base.LARGE else base.base.open_gateway
    gateway = stack.enter_context(connect(root, family, repeats))
    for i, (group, reason) in enumerate(cases):
        if group != family:
            continue
        kind = reason.removeprefix("late_") if reason.startswith("late_") else ""
        source = ("absent" if kind == "charge" else "valid") if kind else reason
        path = root/f"invoice-{i}"
        creation = provision(path, gateway)
        ledger = ledger_epoch(gateway)
        data, target = base.delivery(family, source, ledger, creation)
        book = InvoiceJournal(path, creation, gateway)
        offer = timer.measure("project", lambda: prepare(book, data))
        require((offer is None) == (target == "denied"), "offer denial drift")
        key = family+":"+reason
        text = b"null" if offer is None else offer.payload
        if kind == "reprice":
            text = change_price(text)
        args = (text.decode("ascii"), "op", len(data["pins"]) if offer else 0,
                data["clock"] if offer else 0)
        require(key not in pending, "duplicate case")
        pending[key] = (offer, kind, args, path, creation, ledger, gateway)
        if not kind:
            originals[key] = (*args, json.loads(text))
            proof["denied" if offer is None else "allowed"] += 1
    return gateway, receipt, usage, paths, before


def measure(seed, smoke, reverse):
    cases = list(panel(smoke))
    if reverse:
        cases.reverse()
    timer = paired.Timings()
    originals, pending, outcomes = {}, {}, {}
    bad = dict.fromkeys(ARMS, 0)
    repeats = []
    proof = dict(invalid_accepted=bad, outcomes=outcomes, allowed=0, denied=0, calls=0, repeats=0)
    with ExitStack() as stack:
        hosts = [_family(stack, family, cases, timer, proof, repeats, originals, pending)
                 for family in dict.fromkeys(f for f, _ in cases)]
        output, peaks = parse([entry[2] for entry in pending.values()], timer, smoke)
        proof["node"] = output["node"]
        for i, ((key, entry), result) in enumerate(zip(pending.items(), output["rows"], strict=True)):
            offer, kind, args, path, creation, ledger, gateway = entry
            family = key.split(":")[0]
            previous.verify(json.loads(args[0]), result)
            reply = None if result is None else paired.encode(result).rstrip(b"\n")
            if kind:
                controls = base.base.controls(family, ledger, creation)
                advance(InvoiceJournal(path, creation, gateway), controls, kind)
            if not kind:
                allowed = set(ARMS) if offer else set()
            else:
                allowed = {"parent", "progress" if kind == "reprice" else "payload"}
            decisions = {}
            for rep in range(1 if smoke else REPEATS):
                shift = (seed+i+rep) % len(ARMS)
                for name in ARMS[shift:]+ARMS[:shift]:
                    actual = timer.measure(name, lambda: decide(name, offer, reply, args[3]))
                    require(actual == (reply if name in allowed else None), f"decision drift: {key}/{name}")
                    decisions[name] = actual is not None
            if kind:
                for name in ARMS:
                    bad[name] += int(decisions[name])
            outcomes[key] = dict(accepted=decisions, received=paired.digest(result))
        for gateway, receipt, usage, paths, before in hosts:
            require(gateway._receipts["op"].view() == receipt and gateway.usage() == usage
                    and not repeats and [p.read_bytes() for p in paths] == before, "dispatch drift")
    proof["original_sha256"] = paired.digest(originals)
    if not smoke:
        saved = json.loads(previous.OUTPUT.read_bytes())["proof"]
        for name in ("original_sha256", "calls", "allowed", "denied", "repeats"):
            require(proof[name] == saved[name], "R75 drift: "+name)
    return proof, timer.report(), peaks


def batches(costs, size):
    """Reconstruct shared parse plus post-parse checks for each batch.

    The receiver runs once per repetition. The local checks loop first over
    cases and then repetitions, so all decisions with the same repetition
    are one stride apart. These are component sums, not end-to-end timings.
    """
    count = len(costs["node"]["wall_ms"])

    def units(name, field):
        nodes = costs["node"][field]
        values = costs[name][field]
        require(len(nodes) == count and len(values) == size*count, "incomplete traversal")
        return [startup+sum(values[i::count]) for i, startup in enumerate(nodes)]

    return {name: paired.summarize(units(name, "wall_ms"), units(name, "cpu_ms")) for name in ARMS}


def verify(run, seed, proof, smoke):
    values = run.copy()
    check_node(values.pop("node_peak_kib", None), smoke)
    combined = values.pop("combined_batches", None)
    paired.verify_run(values, seed, proof, samples(smoke))
    require(paired.encode(combined) == paired.encode(batches(values["costs"], samples(smoke)["project"])),
            "combined batch drift")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for option in ("smoke", "write", "check"):
        mode.add_argument("--"+option, action="store_true")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        require(not args.write and not args.check, "worker cannot publish")
        ready = perf_counter_ns()
        seed = int(os.environ["PYTHONHASHSEED"])
        proof, costs, peaks = measure(seed, args.smoke, False)
        print(json.dumps(dict(ready=ready, seed=seed, costs=costs, node_peak_kib=peaks,
                              combined_batches=batches(costs, samples(args.smoke)["project"]),
                              proof_sha256=paired.digest(proof), rss_kib=resource.getrusage(0).ru_maxrss),
                         allow_nan=False))
        return
    if not (args.write or args.check or args.smoke):
        cli.error("choose --write, --check or --smoke")
    head = paired.git("rev-parse", "HEAD")
    inputs = paired.inputs(files())
    if args.write:
        require(not paired.git("status", "--short", "--", *inputs), "commit inputs before writing")
    seeds = paired.SEEDS[:1] if args.smoke else paired.SEEDS
    proof, costs, peaks = measure(paired.SEEDS[-1], args.smoke, True)
    paired.verify_samples(costs, samples(args.smoke))
    check_node(peaks, args.smoke)
    if args.check:
        saved = json.loads(OUTPUT.read_bytes())
        source = saved["source_commit"]
        require(type(source) is str and len(source) == 40 and all(c in "0123456789abcdef" for c in source),
                "invalid source")
        runs = saved["runs"]
    else:
        source = head
        runs = [paired._spawn(MODULE, seed, args.smoke) for seed in seeds]
    for run, seed in zip(runs, seeds, strict=True):
        verify(run, seed, proof, args.smoke)
    raw = paired.encode(dict(metadata=META, source_commit=source, inputs=inputs, proof=proof, runs=runs))
    require(inputs == paired.inputs(files()) and paired.git("rev-parse", "HEAD") == head, "input drift")
    if args.write:
        paired.publish_json(OUTPUT, raw, create_only=True)
    if not args.smoke:
        require(raw == OUTPUT.read_bytes(), "report drift")
    print(OUTPUT.name, paired.digest(proof)[:12], len(runs), proof["invalid_accepted"])


if __name__ == "__main__":
    main()
