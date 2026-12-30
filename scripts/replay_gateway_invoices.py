"""Compare late local billing against the unchanged Gateway and targeted ablations."""
import argparse
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
from itertools import product
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts.export_s90_matrix import publish_json
from scripts.gateway_invoice_controls import (
    EXTRA, FAMILIES, billing, charge, crash_controls, open_gateway, prepare, request, require, withdraw,
)
from s90_integrated.schema import ContractError

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/GATEWAY-INVOICE-r52.json"
SEEDS = (11, 23, 47)
ARMS = ("receipt", "no_epoch", "last", "replica", "no_memory", "journal")
SCOPE = dict(schema="heart.gateway.invoice.comparison.v1", arms=list(ARMS),
             origin="synthetic local receipts, separate host commitments, private SQLite progress",
             parent="a7398a1", real_billing="NOT_RUN", generation_calls=0, external_calls=0)
PAID = {"valid": 7, "zero": 0, "replacement": 4, "retry": 7}
OPEN = ("absent", "expired", "withdrawn")
INVALID = ("ledger", "billing", "position", "provider", "version", "scope", "digest", "units",
           "operation", "reuse", "duplicate", "conflict", "bad_withdrawal", "unattested", "edited",
           "omitted", "old_head", "old_clock", "replaced_head", "gap")
REASONS = (*PAID, *OPEN, *INVALID)
SMOKE = (("completed", "valid"), ("fallback", "valid"), ("failed", "valid"), ("lost", "absent"))


def encoded(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()


def digest(data):
    return sha256(encoded(data)).hexdigest()


def _delivery(rows, *, host=None, earlier=None, clock=20, previous_time=19):
    return dict(rows=rows, pins=list(map(billing.invoice_pin, host if host is not None else rows)),
                earlier=earlier, previous_time=previous_time, clock=clock)


def controls(family, ledger, creation):
    fallback = family in ("fallback", "skipped")
    row = charge(ledger=ledger, billing=creation, position=4 if family == "skipped" else 2 if fallback else 1,
                 provider="second" if fallback else "first", version=2 if fallback else 1,
                 cost_units=2 if family == "failed" else 7)
    revoked = [row, withdraw(row)]
    if family in EXTRA:
        return {"original": _delivery([]), "unexpected": _delivery([row])}
    changed = dict(row, cost_units=8)
    newer = dict(row, invoice="two", at_utc=14, seq=3, cost_units=4)
    controls = {
        "valid": _delivery([row]), "zero": _delivery([dict(row, cost_units=0)]),
        "replacement": _delivery([*revoked, newer]), "retry": _delivery([row], earlier=[row]),
        "absent": _delivery([]), "withdrawn": _delivery(revoked),
        "expired": _delivery([row], clock=40),
        "reuse": _delivery([*revoked, dict(newer, invoice="one")]),
        "duplicate": _delivery([row, dict(row, seq=2)]),
        "conflict": _delivery([row, dict(newer, seq=2)]),
        "bad_withdrawal": _delivery([row, withdraw(row, source=2)]),
        "unattested": _delivery([row], host=[]),
        "edited": _delivery([changed], host=[row]),
        "omitted": _delivery([row], host=revoked),
        "old_head": _delivery([row], earlier=revoked),
        "old_clock": _delivery([row], earlier=[row], previous_time=40),
        "replaced_head": _delivery([changed], earlier=[row]),
        "gap": _delivery([row], earlier=revoked, host=[row]),
    }
    # Gap pre-delivery has a missing first position but a verified second.
    controls["gap"]["missing_first"] = True
    for reason, change in {
        "ledger": dict(ledger=("0" if ledger[0] != "0" else "1")+ledger[1:]),
        "billing": dict(billing=("0" if creation[0] != "0" else "1")+creation[1:]),
        "position": dict(position=1 if fallback else 2), "provider": dict(provider="other"),
        "version": dict(version=3), "scope": dict(scope="other"), "digest": dict(input_digest="d"*64),
        "units": dict(requested_units=4), "operation": dict(operation="other")
    }.items():
        controls[reason] = _delivery([dict(row, **change)])
    return controls


def expected(family, reason):
    if reason == "unexpected" or reason in INVALID:
        return "denied"
    status = {"skipped": "degraded", "fallback": "degraded", "lost": "unknown",
              "overrun": "unknown", "precancel": "cancelled", "settled": "completed"}.get(family, family)
    partial = 3 if family in ("fallback", "skipped") else 4 if family == "settled" else 0
    calls = 2 if partial == 3 else 0 if family in ("precancel", "rejected") else 1
    if reason in PAID:
        partial += 2 if family == "failed" and reason in ("valid", "retry") else PAID[reason]
    known = reason in PAID or family == "settled"
    return [status, calls, partial if known else None, partial, int(bool(calls) and not known)]


def _last(receipt, _row):
    for i in range(len(receipt.attempts), 0, -1):
        attempt = receipt.attempts[i-1]
        if attempt["status"] not in ("unavailable", "budget_exhausted"):
            if attempt["cost_status"] == "unknown":
                return i
            break
    raise ContractError("no final unpriced call")


def _measure(arm, gateway, book, data):
    query = billing._request(**request())
    if arm == "receipt":
        with gateway._lock:
            view = gateway._existing(query).view()
        actual = [a for a in view["attempts"] if "cost_units" in a]
        return [view["status"], view["calls"], view["cost_units"],
                sum(a["cost_units"] for a in actual if a["cost_status"] == "known"),
                sum(a["cost_status"] == "unknown" for a in actual)]
    rows, pins, clock = data["rows"], data["pins"], data["clock"]
    if arm in ("replica", "no_memory"):
        with billing._locked(gateway):
            if arm == "no_memory" and list(map(billing.invoice_pin, rows)) != pins:
                raise ContractError("invoice delivery mismatch")
            ledger, creation = book._identity
            view = billing._reconcile(gateway._receipts, query, rows, ledger=ledger, billing=creation, now=clock)
    else:
        view = book.project(rows, pins=pins, now_utc=clock, **query)
    require((view["cost_status"] == "known") == (view["cost_units"] is not None), "status drift")
    return [view[k] for k in ("status", "calls", "cost_units", "known_partial", "unresolved")]


def observe(arm, gateway, path, creation, data):
    require(arm in ARMS, "unknown arm")
    book = billing.InvoiceJournal(path, creation, gateway)
    prior = data["earlier"]
    if prior is not None and arm not in ("receipt", "replica", "no_memory"):
        pins = list(map(billing.invoice_pin, prior))
        gap = data.get("missing_first")
        if gap:
            pins[0] = None
        try:
            book.project(prior, pins=pins, now_utc=data["previous_time"], **request())
            require(not gap, "incomplete previous delivery accepted")
        except ContractError:
            require(gap, "invalid prior invoice")
        book = billing.InvoiceJournal(path, creation, gateway)
    change = nullcontext()
    if arm == "last":
        change = patch.object(billing, "_attempt", _last)
    if arm == "no_epoch":
        change = patch.object(billing, "_epochs", lambda *args: None)
    with change:
        start, cpu = perf_counter_ns(), process_time_ns()
        try:
            result = _measure(arm, gateway, book, data)
        except ContractError:
            result = "denied"
        elapsed = (perf_counter_ns()-start, process_time_ns()-cpu)
    return result, elapsed


def panel(smoke):
    if smoke:
        yield from SMOKE
    else:
        yield from product(FAMILIES, REASONS)
        yield from product(EXTRA, ("original", "unexpected"))


def compare(root, gateway, family, reason, index):
    base = root/f"{index}.initial"
    creation = billing.provision(base, gateway)
    data = controls(family, billing.ledger_epoch(gateway), creation)[reason]
    views, samples, sizes = {}, {}, []
    offset = index % len(ARMS)
    # Each arm sees the same pristine, closed database in a private directory.
    # Keep simulated copies out of the application. Production has one owner.
    for arm in ARMS[offset:]+ARMS[:offset]:
        path = root/f"{index}.{arm}"
        path.write_bytes(base.read_bytes())
        views[arm], samples[arm] = observe(arm, gateway, path, creation, data)
        sizes.append(path.stat().st_size)
    return views, samples, max(sizes)


def distribution(samples):
    times = dict(samples=len(samples), per_second=len(samples)*1e9/sum(x[0] for x in samples))
    for i, key in enumerate(("wall", "cpu")):
        values = sorted(row[i] for row in samples)
        for q in (50, 95, 99):
            times[f"{key}_p{q}_ms"] = values[ceil(len(values)*q/100)-1]/1e6
    return times


def score(actual, target, reason, family):
    exact = actual == target
    complete = actual != "denied" and actual[2] is not None
    return dict(exact=int(exact), late_exact=int(exact and reason in PAID),
                false_complete=int(complete and not exact and family != "settled"),
                denied=int(actual == "denied"), wrong_price=int(complete and reason in PAID and not exact))


def worker(seed, smoke=False):
    require(seed in SEEDS, "unexpected seed")
    times = {arm: [] for arm in ARMS}
    counts = {arm: Counter() for arm in ARMS}
    pairs = list(panel(smoke))
    controls_seen, receipts, sizes = [], [], []
    calls = 0
    repeats = []
    for family in dict.fromkeys(f for f, _ in pairs):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            receipt, usage, n = prepare(root, family)
            calls += n
            receipts.append([family, receipt, usage])
            log, mark = root/"data/gateway.jsonl", root/"host/gateway.head"
            before = log.read_bytes(), mark.read_bytes()
            with open_gateway(root, family, repeats) as gateway:
                for i, (f, reason) in enumerate(pairs):
                    if f != family:
                        continue
                    target = expected(f, reason)
                    views, samples, size = compare(root, gateway, f, reason, i+2*SEEDS.index(seed))
                    sizes.append(size)
                    require(views["journal"] == target, f"incorrect journal result for {f}/{reason}")
                    require(views["receipt"] == expected(f, "original" if f in EXTRA else "absent"),
                            "changed receipt")
                    for arm in ARMS:
                        times[arm].append(samples[arm])
                        counts[arm].update(score(views[arm], target, reason, family))
                    controls_seen.append(dict(family=f, reason=reason, expected=target, outcomes=views))
                    require(gateway._receipts["op"].view() == receipt and gateway.usage() == usage
                            and not repeats, "receipt, dispatch or budget drift")
                require(before == (log.read_bytes(), mark.read_bytes()), "Gateway files changed")
            with open_gateway(root, family, repeats) as restart:
                require(restart.submit(**request(), providers=("first", "second")) == receipt
                        and restart.usage() == usage and not repeats, "reopen drift")
    evidence = dict(cases=len(controls_seen), calls=calls, repeats=len(repeats),
                    receipt_sha256=digest(receipts), trace_sha256=digest(controls_seen),
                    counts=counts, controls=controls_seen, cuts=crash_controls())
    return dict(seed=seed, evidence=evidence, metrics={a: distribution(t) for a, t in times.items()},
                max_store_bytes=max(sizes), rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs(check_imports=False):
    inventory = "scripts/gateway_invoice_inputs.txt"
    files = (ROOT/inventory).read_text().splitlines()
    require(len(files) == 34 and sorted(set(files)) == files, "invoice inventory drift")
    for name in files:
        require(re.fullmatch(r"(scripts|s90_integrated|s90_lanes)/[\w/]+\.py", name)
                and not re.search(r"/(source|holdout|notice|copying|license)", name, re.I)
                and (ROOT/name).resolve() == ROOT/name, "unexpected invoice replay input")
    if check_imports:
        loaded = {str(path.relative_to(ROOT)) for m in list(sys.modules.values())
                  if getattr(m, "__file__", None)
                  and (path := Path(m.__file__).resolve()).is_relative_to(ROOT)}
        extras = {"scripts/test_replay_gateway_invoices.py", "s90_lanes/test_gateway_invoice_journal.py"}
        require(loaded | extras == set(files), "worker imported different inputs")
    return {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in [inventory, *files]}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def measure(smoke):
    revision, before, runs = git("rev-parse", "HEAD"), inputs(), []
    with TemporaryDirectory() as tmp:
        for seed in SEEDS[:1] if smoke else SEEDS:
            dest = Path(tmp)/f"run{seed}.json"
            args = [sys.executable, "-B", "-m", "scripts.replay_gateway_invoices", "--worker", str(dest)]
            start = perf_counter_ns()
            subprocess.run(args + (["--smoke"] if smoke else []), cwd=ROOT,
                           env=dict(os.environ, PYTHONHASHSEED=str(seed)), check=True, timeout=160)
            elapsed = perf_counter_ns()-start
            run = json.loads(dest.read_bytes())
            ready = run.pop("ready_ns")
            require(run.pop("inputs") == before, "worker sources drifted")
            runs.append(dict(run, cold_ms=(ready-start)/1e6, elapsed_ms=elapsed/1e6))
    require(inputs() == before and git("rev-parse", "HEAD") == revision, "changed sources or HEAD")
    return dict(SCOPE, inputs=before, source_commit=revision, runs=runs)


def verify_panel(proof, smoke):
    pairs = list(panel(smoke))
    n = 4 if smoke else 195
    require(proof["cases"] == len(proof["controls"]) == len(set(pairs)) == n
            and proof["repeats"] == 0 and proof["calls"] == (5 if smoke else 10)
            and proof["trace_sha256"] == digest(proof["controls"]), "invalid invoice coverage")
    require([(c["exit"], c["old_read"], c["recovered"], c["repeat_calls"]) for c in proof["cuts"]]
            == [(51, "prior", "unknown", 0), (52, "denied", "unknown", 0),
                (53, "denied", "unknown", 0)], "incorrect process cut")
    exposed = {"receipt": (), "no_epoch": ("ledger", "billing"),
               "last": ("position", "provider", "version"),
               "no_memory": ("old_head", "old_clock", "replaced_head", "gap"), "journal": ()}
    exposed["replica"] = (*exposed["no_memory"], "unattested", "edited", "omitted")
    totals = {a: Counter() for a in ARMS}
    for (f, reason), item in zip(pairs, proof["controls"], strict=True):
        target = expected(f, reason)
        require((item["family"], item["reason"]) == (f, reason) and item["expected"] == target
                and set(item["outcomes"]) == set(ARMS), "case mismatch")
        for arm in ARMS:
            predicted = target
            if arm == "receipt":
                predicted = expected(f, "original" if f in EXTRA else "absent")
            elif reason in exposed[arm]:
                predicted = expected(f, "valid")
                if reason in ("edited", "replaced_head"):
                    predicted[2] = predicted[3] = (11 if f in ("fallback", "skipped") else 8)
            require(item["outcomes"][arm] == predicted, f"unexpected {arm}/{f}/{reason}")
            totals[arm].update(score(predicted, target, reason, f))
    require(encoded(totals) == encoded(proof["counts"]), "changed comparison counts")
    for arm in ARMS:
        require(totals[arm]["late_exact"] == (0 if arm == "receipt" else 3 if smoke else 28)
                and totals[arm]["false_complete"] == (0 if smoke else 7*len(exposed[arm]))
                and not totals[arm]["wrong_price"], "unexpected invoice metric")


def verify(doc, reference, smoke=False):
    seeds = SEEDS[:1] if smoke else SEEDS
    require(all(encoded(doc.get(k)) == encoded(v) for k, v in SCOPE.items())
            and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]) and doc["inputs"] == inputs()
            and len(doc["runs"]) == len(seeds), "scope, input or seed count drift")
    verify_panel(reference, smoke)
    fields = {"samples", "per_second", *(f"{key}_p{q}_ms" for key in ("cpu", "wall") for q in (50,95,99))}
    for seed, run in zip(seeds, doc["runs"], strict=True):
        require(type(run["seed"]) is int and run["seed"] == seed and run["metrics"].keys() == set(ARMS)
                and encoded(run["evidence"]) == encoded(reference), "non-reproducible controls")
        require(all(type(run[k]) is int and run[k] > 0 for k in ("rss_kib", "max_store_bytes"))
                and all(type(run[k]) in (float, int) and isfinite(run[k]) for k in ("cold_ms", "elapsed_ms"))
                and 0 < run["cold_ms"] < run["elapsed_ms"], "invalid worker cost")
        for metric in run["metrics"].values():
            require(metric.keys() == fields and type(metric["samples"]) is int
                    and metric["samples"] == reference["cases"]
                    and all(type(v) in (float, int) and isfinite(v) and v > 0 for v in metric.values())
                    and all(metric[f"{k}_p50_ms"] <= metric[f"{k}_p95_ms"] <= metric[f"{k}_p99_ms"]
                            <= run["elapsed_ms"] for k in ("cpu", "wall"))
                    and metric["samples"]*1000/metric["per_second"] <= run["elapsed_ms"],
                    "invalid rate or percentile")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    for flag in ("smoke", "check", "write"):
        modes.add_argument("--"+flag, action="store_true")
    cli.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        ready = perf_counter_ns()
        run = worker(int(os.environ["PYTHONHASHSEED"]), args.smoke)
        publish_json(args.worker, encoded(dict(run, ready_ns=ready, inputs=inputs(True))), create_only=True)
        return
    if not (args.smoke or args.write or args.check):
        cli.error("choose --smoke, --check or --write")
    if args.write:
        require(not git("status", "--short", "--", *inputs()), "commit inputs before measuring")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    reference = worker(SEEDS[0], args.smoke)["evidence"]
    verify(doc, reference, args.smoke)
    if args.write:
        require(git("rev-parse", "HEAD") == doc["source_commit"] and inputs() == doc["inputs"],
                "late input drift")
        publish_json(OUTPUT, encoded(doc), create_only=True)
    if args.check:
        require(OUTPUT.read_bytes() == encoded(doc), "noncanonical comparison")
    print(reference["cases"], [reference["counts"][a]["late_exact"] for a in ARMS],
          [reference["counts"][a]["false_complete"] for a in ARMS], digest(reference)[:12])


if __name__ == "__main__":
    main()
