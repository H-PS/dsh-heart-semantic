"""Test-only local Gateway outcomes and real process exits around an invoice commit."""
from contextlib import contextmanager
from multiprocessing import get_context
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes import gateway_invoice as billing
from s90_lanes.gateway import ProviderResult, ProviderSpec
from s90_lanes.gateway_recovery import DurableGateway
from s90_lanes.test_gateway_invoice import request, charge, withdraw

FAMILIES = ("completed", "failed", "fallback", "skipped", "lost", "overrun", "cancelled")
EXTRA = ("precancel", "rejected", "settled")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def open_gateway(root, family, calls, create=False):
    def respond(name):
        calls.append(name)
        if family in ("fallback", "skipped") and name == "first":
            return ProviderResult("failed", 1, True, 3)
        if family == "lost":
            return None
        if family == "overrun":
            return ProviderResult("completed", 6, True, 9)
        if family == "settled":
            return ProviderResult("completed", 2, True, 4)
        status = family if family in ("cancelled", "failed") else "completed"
        return ProviderResult(status, 2, False)
    providers = [(ProviderSpec(name, version, limit, 10), lambda r, n=name: respond(n))
                 for name, version, limit in (("first", 1, 2), ("second", 2, 2), ("empty", 1, 0))]
    return DurableGateway(root/"data", root/"host", providers, create=create)


def prepare(root, family):
    require(family in FAMILIES + EXTRA, "bad fixture")
    for name in ("data", "host"):
        (root/name).mkdir()
    route = {"skipped": ("missing", "empty", "first", "second"),
             "rejected": ("missing", "empty")}.get(family, ("first", "second"))
    calls = []
    with open_gateway(root, family, calls, True) as gateway:
        if family == "precancel":
            require(gateway.cancel("op"), "cancel ignored")
        receipt = gateway.submit(**request(), providers=route)
        expected = (["first", "second"] if family in ("skipped", "fallback") else
                    [] if family in ("precancel", "rejected") else ["first"])
        require(calls == expected and receipt["calls"] == len(expected), "unexpected local calls")
        usage = gateway.usage()
        for name, budget in usage.items():
            require(budget == dict(calls=calls.count(name),
                                   units=calls.count(name)*(6 if family == "overrun" else 5)),
                    "wrong reservation")
    return receipt, usage, len(calls)


def _exit(root, creation, rows, code):
    gateway = open_gateway(root, "fallback", [])
    journal = billing.InvoiceJournal(root/"book", creation, gateway)
    pins = list(map(billing.invoice_pin, rows))
    transaction = billing._database

    @contextmanager
    def cut(path):
        with transaction(path) as db:
            yield db
            if code == 51:
                os._exit(code)
        if code == 52:
            os._exit(code)

    with patch.object(billing, "_database", cut):
        try:
            journal.project(rows[:-1], pins=pins, now_utc=20, **request())
        except ContractError as error:
            if code == 53 and "incomplete invoices" in str(error):
                os._exit(code)


def crash_controls():
    results = []
    for code in (51, 52, 53):
        with TemporaryDirectory() as tmp:
            root, repeats = Path(tmp), []
            receipt, usage, _ = prepare(root, "fallback")
            with open_gateway(root, "fallback", repeats) as gateway:
                creation = billing.provision(root/"book", gateway)
                book = billing.InvoiceJournal(root/"book", creation, gateway)
                row = charge(ledger=billing.ledger_epoch(gateway), billing=creation)
                rows = [row, withdraw(row)]
                pins = list(map(billing.invoice_pin, rows))
                require(book.project([row], pins=pins[:1], now_utc=19, **request())["cost_units"] == 10,
                        "invalid prior cost")
            child = get_context("fork").Process(target=_exit, args=(root, creation, rows, code))
            child.start()
            try:
                child.join(15)
                require(child.exitcode == code, "unexpected child exit")
            finally:
                if child.is_alive():
                    child.kill()
                    child.join()
                child.close()
            with open_gateway(root, "fallback", repeats) as gateway:
                book = billing.InvoiceJournal(root/"book", creation, gateway)
                # Diagnostic probe only. A real host must retry the latest head
                # before any read if an earlier commit was interrupted.
                try:
                    old = book.project([row], pins=pins[:1], now_utc=20, **request())
                    require(old["cost_units"] == 10 and code == 51, "stale settlement")
                    prior = "prior"
                except ContractError:
                    require(code != 51, "prior state lost before commit")
                    prior = "denied"
                final = book.project(rows, pins=pins, now_utc=20, **request())
                require(final["cost_units"] is None and final["known_partial"] == 3,
                        "withdrawal not recovered")
                require(gateway.submit(**request(), providers=("first", "second")) == receipt
                        and gateway.usage() == usage and not repeats, "changed Gateway")
                results.append(dict(exit=code, old_read=prior, recovered=final["cost_status"],
                                    repeat_calls=len(repeats)))
    return results
