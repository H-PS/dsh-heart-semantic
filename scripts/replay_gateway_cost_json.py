"""Audit accounting precision across Python and a local JSON.parse consumer."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from s90_integrated.schema import ContractError
from s90_lanes.gateway import ProviderResult, ProviderSpec
from s90_lanes.gateway_cost_json import export_cost
from s90_lanes.gateway_invoice import InvoiceJournal, invoice_pin, ledger_epoch, provision
from s90_lanes.gateway_recovery import DurableGateway
from scripts import paired_projection as paired
from scripts import replay_gateway_invoices as base
from scripts.paired_projection import require

MODULE = "scripts.replay_gateway_cost_json"
OUTPUT = paired.REPORTS / "v3/GATEWAY-COST-JSON-r74.json"
CONSUMER = Path(__file__).with_name("read_gateway_cost.cjs")
ARMS = ("numbers", "totals", "decimal")
LARGE = ("large_charge", "large_partial", "large_version", "large_fallback")
META = dict(mechanism="GATEWAY-COST-JSON", parent="37d0992", arms=list(ARMS),
            primary="any changed subtotal, total, charge or provider version after JSON.parse",
            scope="synthetic single-writer accounting, local Node, isolated progress per arm",
            timing="journal projection through serialization, excludes preparation and Node",
            real_billing="NOT_RUN", generation_calls=0, external_calls=0)


def files():
    return [*base.inputs(), "s90_lanes/gateway_cost_json.py", "s90_lanes/test_gateway_cost_json.py",
            "scripts/read_gateway_cost.cjs", "scripts/replay_gateway_cost_json.py",
            "scripts/test_replay_gateway_cost_json.py"]


def cases(smoke):
    yield from base.panel(smoke)
    for family in ("fallback", "skipped"):
        for offset in ((2,) if smoke else range(1, 7)):
            yield family, f"near-{offset}"
    for family in LARGE:
        yield family, "receipt"


def samples(smoke):
    return {name: len(list(cases(smoke))) for name in ARMS}


def large_gateway(root, family, calls, create=False):
    def reply(name):
        calls.append(name)
        if name == "second":
            return ProviderResult("completed", 1, family == "large_fallback",
                                  4 if family == "large_fallback" else None)
        price = 5 if family == "large_version" else 2**80+1
        state = "failed" if family in ("large_partial", "large_fallback") else "completed"
        return ProviderResult(state, 1, True, price)
    version = 2**53+1 if family == "large_version" else 1
    catalog = [(ProviderSpec(name, v, 2, 10), lambda req, n=name: reply(n))
               for name, v in (("first", version), ("second", 2))]
    return DurableGateway(root/"data", root/"host", catalog, create=create)


def fixture(root, family):
    if family in LARGE:
        for part in ("data", "host"):
            (root/part).mkdir()
        calls = []
        with large_gateway(root, family, calls, True) as gateway:
            receipt = gateway.submit(**base.request(), providers=("first", "second"))
            usage = gateway.usage()
        require(calls == (["first", "second"] if family in ("large_partial", "large_fallback")
                          else ["first"]), "unexpected callback")
        return receipt, usage, len(calls)
    return base.prepare(root, family)


def delivery(family, reason, ledger, creation):
    if family in LARGE:
        price = 5 if family == "large_version" else 2**80+1
        status, calls, total = "completed", 1, price
        if family == "large_partial":
            status, calls, total = "degraded", 2, None
        elif family == "large_fallback":
            status, calls, total = "degraded", 2, price+4
        return base._delivery([]), [status, calls, total, price if total is None else total,
                                    int(total is None)]
    panel = base.controls(family, ledger, creation)
    if reason.startswith("near-"):
        units = 2**53 - int(reason.split("-")[1])
        row, = panel["valid"]["rows"]
        return base._delivery([dict(row, cost_units=units)]), ["degraded", 2, units+3, units+3, 0]
    return panel[reason], base.expected(family, reason)


def export(arm, book, rows, pins, clock):
    try:
        opts = dict(pins=pins, now_utc=clock, **base.request())
        if arm == "decimal":
            return export_cost(book, rows, **opts)
        result = dict(book.project(rows, **opts))
        if arm == "totals":
            for name in ("cost_units", "known_partial"):
                if result[name] is not None:
                    result[name] = str(result[name])
        return json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except ContractError:
        return b"null"


def observe(timer, arm, path, gateway, creation, data):
    book = InvoiceJournal(path, creation, gateway)
    prior = data["earlier"]
    if prior is not None:
        pins = list(map(invoice_pin, prior))
        if data.get("missing_first"):
            pins[0] = None
        raw = export(arm, book, prior, pins, data["previous_time"])
        require((raw == b"null") == bool(data.get("missing_first")), "prior delivery")
        book = InvoiceJournal(path, creation, gateway)
    return timer.measure(arm, lambda: export(arm, book, data["rows"], data["pins"], data["clock"]))


def collect(seed, panel, timer):
    raw, receipts = {}, {}
    repeats = []
    total = 0
    for family in dict.fromkeys(f for f, _ in panel):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt, usage, calls = fixture(root, family)
            total += calls
            receipts[family] = paired.digest([receipt, usage])
            log, head = root/"data/gateway.jsonl", root/"host/gateway.head"
            before = log.read_bytes(), head.read_bytes()
            connect = large_gateway if family in LARGE else base.open_gateway
            with connect(root, family, repeats) as gateway:
                for i, (group, reason) in enumerate(panel):
                    if group != family:
                        continue
                    path = root/f"seed-{i}"
                    creation = provision(path, gateway)
                    data, expected = delivery(family, reason, ledger_epoch(gateway), creation)
                    turn = (seed+i) % len(ARMS)
                    views = {}
                    for arm in ARMS[turn:] + ARMS[:turn]:
                        # Test-only snapshots. Never fork the host's live progress.
                        snapshot = root/f"copy-{i}-{arm}"
                        snapshot.write_bytes(path.read_bytes())
                        views[arm] = observe(timer, arm, snapshot, gateway, creation, data)
                    key = family+":"+reason
                    require(key not in raw, "duplicate test")
                    raw[key] = expected, views
                require(gateway._receipts["op"].view() == receipt and gateway.usage() == usage
                        and not repeats, "dispatch or reservation drift")
            with connect(root, family, repeats) as restart:
                require(restart.submit(**base.request(), providers=("first", "second")) == receipt
                        and restart.usage() == usage and not repeats, "reopen drift")
            require(before == (log.read_bytes(), head.read_bytes()), "gateway changed")
    return raw, dict(calls=total, repeats=len(repeats), receipts=receipts)


def canonical(packet):
    def unit(value):
        return str(value) if value is not None else None
    return dict(packet, schema="heart.gateway.cost.decimal.v1",
                cost_units=unit(packet["cost_units"]), known_partial=unit(packet["known_partial"]),
                costs=[dict(c, version=unit(c["version"]), cost_units=unit(c["cost_units"]))
                       for c in packet["costs"]])


def compare(expected, inputs, outputs):
    native = json.loads(inputs["numbers"])
    if expected == "denied":
        require(all(v == b"null" for v in inputs.values()) and all(v is None for v in outputs.values()),
                "denied view escaped")
        return dict(denied=True)
    require(native is not None and native["schema"] == "heart.gateway.cost.v1", "missing native view")
    require([native[k] for k in ("status", "calls", "cost_units", "known_partial", "unresolved")]
            == expected, "changed Python accounting")
    require((native["cost_status"] == "known") == (expected[2] is not None), "false completeness")
    exact = canonical(native)
    require(json.loads(inputs["decimal"]) == exact, "loss before JSON.parse")
    exact["recomputed"] = exact["known_partial"]
    changes = {}
    for arm, output in outputs.items():
        require(output is not None, "consumer denied known input")
        schema = exact["schema"] if arm == "decimal" else native["schema"]
        require(output["schema"] == schema, "wrong consumer schema")
        source = dict(output, schema=exact["schema"])
        require(len(source["costs"]) == len(exact["costs"]), "dropped charge")
        changed = [field for field in ("cost_units", "known_partial", "recomputed")
                   if source[field] != exact[field]]
        for field in ("cost_units", "version"):
            if any(a[field] != b[field] for a, b in zip(source["costs"], exact["costs"], strict=True)):
                changed.append("item."+field)
        restored = dict(source, cost_units=exact["cost_units"],
                        known_partial=exact["known_partial"], recomputed=exact["recomputed"],
                        costs=[dict(a, version=b["version"], cost_units=b["cost_units"])
                               for a, b in zip(source["costs"], exact["costs"], strict=True)])
        require(restored == exact, "non-monetary outcome drift")
        if arm == "decimal":
            require(output == exact, "consumer drift")
        changes[arm] = changed
    return dict(denied=False, changes=changes, native=paired.digest(native),
                consumed={a: paired.digest(v) for a, v in outputs.items()})


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    panel = list(cases(smoke))
    raw, proof = collect(seed, panel[::-1] if reverse else panel, timer)
    keys = [(case, arm) for case in raw for arm in ARMS]
    packets = b"[" + b",".join(raw[case][1][arm] for case, arm in keys) + b"]"
    observed = json.loads(subprocess.check_output(["node", str(CONSUMER)], input=packets, timeout=20))
    results = defaultdict(dict)
    for (case, arm), row in zip(keys, observed["rows"], strict=True):
        results[case][arm] = row
    proof.update(node=observed["node"], cases={k: compare(target, views, results[k])
                                             for k, (target, views) in raw.items()})
    return proof, timer.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, samples)
