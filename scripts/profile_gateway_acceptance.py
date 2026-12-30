"""Offline issuer exit controls and timing of the R77 post-parse receipt check."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes import gateway_invoice as billing
from scripts import paired_projection as paired
from scripts import replay_gateway_acceptance as replay
from scripts.paired_projection import require

MODULE = "scripts.profile_gateway_acceptance"
OUTPUT = paired.REPORTS / "v3/GATEWAY-EXIT-r78.json"
META = dict(mechanism="GATEWAY-COST-JSON", candidate="c55b2a51f678", parent="580552de350a",
            primary="after commit or trusted replay reject every old projection and retain current bills",
            timing="post-parse decisions only, excludes dispatch, Node, writer and recovery",
            scope="local synthetic issuer exits, real billing and host authentication NOT_RUN",
            external_calls=0, generation_calls=0)
fixtures = replay.base.base
EDGES = {"before": 71, "after": 72}
CURRENT = dict(withdraw="withdrawn", replace="replacement", gap="withdrawn",
               expiry="expired", conflict=None, charge="valid")
MARKS = ("start", "enter", "ready", "updated", "closed", "done")
PARTS = ("open", "body", "close", "other")


def files():
    return [*replay.files(), str(replay.OUTPUT.relative_to(paired.ROOT)),
            "scripts/profile_gateway_acceptance.py", "scripts/test_profile_gateway_acceptance.py",
            "reports/s90-final/v3/R78-gateway-plan.md"]


def reference():
    saved = json.loads(replay.OUTPUT.read_bytes())
    require(saved["source_commit"].startswith(META["candidate"]), "candidate drift")
    require(saved["inputs"] == paired.inputs(replay.files()), "R77 inputs changed")
    return saved["proof"]


def _writer(root, family, creation, controls, kind, edge):
    transaction = billing._database
    repeats = []

    @contextmanager
    def cut(path):
        with transaction(path) as db:
            yield db
            require(db.in_transaction and db.total_changes == 1 and not repeats, "missing issuer update")
            if edge == "before":
                os._exit(71)
        if edge == "after":
            os._exit(72)

    with fixtures.open_gateway(root, family, repeats) as gateway:
        book = billing.InvoiceJournal(root/"book", creation, gateway)
        with patch.object(billing, "_database", cut):
            replay.advance(book, controls, kind)
    raise AssertionError("issuer missed requested exit")


def interrupt(*args):
    # The parent's gateway and all transaction handles have already closed.
    child = get_context("fork").Process(target=_writer, args=args)
    child.start()
    child.join()
    code = child.exitcode
    child.close()
    return code


def packet_digest(raw):
    # The R77 reference hashes canonical bytes with one trailing newline.
    return sha256(raw + b"\n").hexdigest()


def _read(book, delivery):
    clock = delivery["clock"]
    try:
        offer = replay.CostOffer(book, delivery["rows"], pins=delivery["pins"],
                                 now_utc=clock, **fixtures.request())
        return offer.accept(offer.payload, now_utc=clock)
    except ContractError:
        return None


def check_progress(path, delivery, kind):
    # A rejection alone cannot distinguish a reserved slot from a completed withdrawal.
    expected = [b"\1"+bytes.fromhex(pin) for pin in delivery["pins"]]
    if kind == "gap":
        expected[-1] = bytes(33)
    pins = b"!" if kind == "conflict" else b"".join(expected)
    with billing._database(path) as db:
        actual = db.execute("SELECT clock, pins FROM billing WHERE singleton=1").fetchone()
        require(actual is not None and tuple(actual) == (delivery["clock"], pins), "progress drift")


def recover(family, kind, edge, retry_first, frozen=None):
    """Independent store per exit and order. Never carry a live offer over restart."""
    if frozen is None:
        frozen = reference()["outcomes"]
    old = "absent" if kind == "charge" else "valid"
    current = CURRENT[kind]
    repeats, order = [], []
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        receipt, usage, calls = fixtures.prepare(root, family)
        paths = (root/"data/gateway.jsonl", root/"host/gateway.head")
        before = [p.read_bytes() for p in paths]
        with fixtures.open_gateway(root, family, repeats) as gateway:
            creation = billing.provision(root/"book", gateway)
            controls = fixtures.controls(family, billing.ledger_epoch(gateway), creation)
            prior = _read(billing.InvoiceJournal(root/"book", creation, gateway), controls[old])
            require(prior is not None and packet_digest(prior) ==
                    frozen[family+":"+old]["received"], "initial packet drift")

        code = interrupt(root, family, creation, controls, kind, edge)
        require(code == EDGES[edge], "unexpected issuer exit")
        with fixtures.open_gateway(root, family, repeats) as gateway:
            book = billing.InvoiceJournal(root/"book", creation, gateway)

            def retry():
                order.append("retry")
                # Reapply only the trusted announcement, even for a gap or conflict.
                replay.advance(book, controls, kind)

            if retry_first:
                retry()
            order.append("old")
            seen = _read(book, controls[old])
            expect_prior = edge == "before" and not retry_first
            require(seen == (prior if expect_prior else None), "old projection drift")
            delivery = controls[current or "valid"]
            if not retry_first:
                if expect_prior:
                    check_progress(root/"book", controls[old], None)
                else:
                    check_progress(root/"book", delivery, kind)
                retry()
            check_progress(root/"book", delivery, kind)
            order.append("latest")
            latest = _read(book, controls[current or "replacement"])
            check_progress(root/"book", delivery, "conflict" if current is None else None)
            if current is None:
                require(latest is None, "conflict cleared")
            else:
                require(latest is not None and packet_digest(latest) ==
                        frozen[family+":"+current]["received"], "recovered packet drift")
            require(not repeats and gateway.usage() == usage and gateway._receipts["op"].view() == receipt
                    and before == [p.read_bytes() for p in paths], "dispatch drift")
        return dict(exit=code, order=order, prior=seen is not None, current=current,
                    calls=calls, repeats=len(repeats), packet=packet_digest(latest) if latest else None)


def samples(smoke):
    count = dict(current=10, stale=12, reprice=2) if smoke else dict(current=68, stale=42, reprice=7)
    return {key+":"+arm: n*(1 if smoke else replay.REPEATS)
            for key, n in count.items() for arm in ("parent", "full", *PARTS)}


def partition(marks):
    require(tuple(name for name, *_ in marks) == MARKS, "incomplete transaction trace")
    spans = [(b[1]-a[1], b[2]-a[2]) for a, b in zip(marks, marks[1:])]
    require(all(min(pair) > 0 for pair in spans), "nonmonotone clock")
    return dict(zip(PARTS, [*spans[1:4], tuple(map(sum, zip(spans[0], spans[4])))], strict=True))


def trace(timer, bucket, offer, reply, clock):
    marks = []

    def mark(label):
        marks.append((label, perf_counter_ns(), process_time_ns()))

    transaction = billing._database

    @contextmanager
    def traced(path):
        mark("enter")
        with transaction(path) as db:
            mark("ready")
            yield db
            mark("updated")
        mark("closed")

    with patch.object(billing, "_database", traced):
        mark("start")
        result = replay.decide("full", offer, reply, clock)
        mark("done")
    for name, (wall, cpu) in partition(marks).items():
        timer.rows[bucket+":"+name].append((wall/1e6, cpu/1e6))
    return result


def profile(timer, seed, smoke, reverse):
    base = reference()
    frozen = base["outcomes"]
    cases = list(replay.panel(smoke))
    if reverse:
        cases.reverse()
    counts = dict(current=0, stale=0, reprice=0, denied=0)
    setup = dict(calls=0, allowed=0, denied=0)
    pending, replies, repeats = {}, {}, []
    with ExitStack() as stack:
        hosts = [replay._family(stack, family, cases, paired.Timings(), setup, repeats, {}, pending)
                 for family in dict.fromkeys(f for f, _ in cases)]
        require(len(cases) == len(pending) and (smoke or pending.keys() == frozen.keys()), "panel drift")
        # One fresh receiver verifies the exact input. Only post-parse decisions are timed.
        parsed, _ = replay.parse([v[2] for v in pending.values()], paired.Timings(), True)
        require(parsed["node"] == base["node"], "receiver changed")
        if not smoke:
            require(all(setup[k] == base[k] for k in setup), "call or projection count drift")
        for idx, ((key, entry), decoded) in enumerate(zip(pending.items(), parsed["rows"], strict=True)):
            offer, kind, args, path, creation, ledger, gateway = entry
            replay.previous.verify(json.loads(args[0]), decoded)
            pinned = frozen[key]
            received = paired.digest(decoded)
            require(received == pinned["received"], "packet drift")
            replies[key] = received
            if offer is None:
                require(decoded is None and not any(pinned["accepted"].values()), "unexpected denial")
                counts["denied"] += 1
                continue
            family = key.split(":")[0]
            if kind:
                replay.advance(billing.InvoiceJournal(path, creation, gateway),
                               fixtures.controls(family, ledger, creation), kind)
            bucket = "reprice" if kind == "reprice" else "stale" if kind else "current"
            counts[bucket] += 1
            reply = paired.encode(decoded).rstrip(b"\n")
            require(pinned["accepted"]["parent"] and pinned["accepted"]["full"] == (not kind),
                    "reference decision drift")
            arms = ("parent", "full", "trace")
            for rep in range(1 if smoke else replay.REPEATS):
                shift = (seed+idx+rep) % len(arms)
                for name in arms[shift:]+arms[:shift]:
                    if name == "trace":
                        result = trace(timer, bucket, offer, reply, args[3])
                    else:
                        result = timer.measure(bucket+":"+name,
                                               lambda: replay.decide(name, offer, reply, args[3]))
                    expected = reply if not kind or name == "parent" else None
                    require(result == expected, "decision drift: "+key)
        for gateway, receipt, usage, paths, before in hosts:
            require(not repeats and gateway.usage() == usage and gateway._receipts["op"].view() == receipt
                    and before == [p.read_bytes() for p in paths], "dispatch drift")
    return dict(counts=counts, packets=paired.digest(replies), calls=setup["calls"], node=parsed["node"],
                repeats=len(repeats))


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    timing = profile(timer, seed, smoke, reverse)
    frozen = reference()["outcomes"]
    families = ("fallback",) if smoke else fixtures.FAMILIES
    changes = ("withdraw",) if smoke else tuple(CURRENT)
    rows = {}
    panel = [(family, kind, edge, retry) for family in families for kind in changes
             for edge in EDGES for retry in (False, True)]
    for family, kind, edge, retry in (reversed(panel) if reverse else panel):
        key = ":".join((family, kind, edge, "replay_first" if retry else "probe_first"))
        rows[key] = recover(family, kind, edge, retry, frozen)
    require(len(rows) == (4 if smoke else 168), "incomplete exits")
    return dict(profile=timing, recovery=rows), timer.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, samples)
