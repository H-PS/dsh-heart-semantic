"""Opt-in local accounting over a recovered Gateway and independent host bills.

Only the trusted host can authenticate an issuer, validate that the bill proves
a real charge in the same units and authorize a reader for a complete request.
No callback, dispatch, refund or modification of a Gateway receipt is allowed.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from s90_integrated.schema import ContractError
from s90_lanes.affect.api import _timestamp
from s90_lanes.capability.local_draft import _database
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.gateway_recovery import DurableGateway, _line
from s90_lanes.gateway import _digest, _identifier, _request, _require
from s90_lanes.integration.views import _freeze

_SKIP = ("unavailable", "budget_exhausted")
_REQUEST = ("operation", "scope", "input_digest", "requested_units")
_TARGET = (*_REQUEST, "position", "provider", "version")
_HEADER = {"action", "seq", "at_utc", "invoice", "ledger", "billing", *_TARGET}


def _receipt(receipts, row):
    request = _request(*(row[k] for k in _REQUEST))
    receipt = receipts.get(request["operation"])
    _require(receipt is not None and all(getattr(receipt, k) == v for k, v in request.items()),
             "unmatched billing request")
    return receipt


def _epochs(row, ledger, billing):
    _require(row["ledger"] == ledger and row["billing"] == billing, "wrong billing generation")


def _attempt(receipt, row):
    position = row["position"]
    _require(type(position) is int and 1 <= position <= len(receipt.attempts),
             "unmatched attempt position")
    attempt = receipt.attempts[position-1]
    _require(attempt["status"] not in _SKIP and attempt["cost_status"] == "unknown"
             and row["provider"] == attempt["provider"] and type(row["version"]) is int
             and row["version"] == attempt["version"], "not an unpriced provider attempt")
    return position


def _reconcile(receipts, request, rows, *, ledger, billing, now):
    """Replay a complete host sequence across operations, then expose just one."""
    target = _receipt(receipts, request)
    issued, active, withdrawn = {}, {}, set()
    last = 0
    for seq, row in enumerate(rows, 1):
        _require(type(row) is dict and all(type(k) is str and type(v) in (str, int)
                                           for k, v in row.items()) and _HEADER <= row.keys(),
                 "invalid invoice record")
        _require(row["seq"] == seq and last <= _timestamp(row["at_utc"]) <= now,
                 "invalid invoice sequence or time")
        last = row["at_utc"]
        _epochs(row, ledger, billing)
        invoice = _identifier(row["invoice"], "invoice")
        receipt = _receipt(receipts, row)
        key = (receipt.operation, _attempt(receipt, row))
        if row["action"] == "charge":
            _require(row.keys() == _HEADER | {"cost_units", "expires_utc"}
                     and type(row["cost_units"]) is int and 0 <= row["cost_units"] < 2**53
                     and last < _timestamp(row["expires_utc"]), "invalid charge")
            _require(invoice not in issued and (key not in active or
                     active[key]["expires_utc"] <= last), "duplicate or competing invoice")
            issued[invoice] = active[key] = row
        else:
            original = issued.get(invoice)
            _require(row["action"] == "withdraw" and row.keys() == _HEADER | {"source"}
                     and original is not None and invoice not in withdrawn
                     and row["source"] == original["seq"]
                     and all(row[k] == original[k] for k in _TARGET), "invalid invoice withdrawal")
            withdrawn.add(invoice)
            if active.get(key) is original:
                del active[key]

    costs = []
    for position, attempt in enumerate(target.attempts, 1):
        if attempt["status"] in _SKIP:
            continue
        price = attempt["cost_units"]
        source = "receipt" if price is not None else "unknown"
        bill = active.get((target.operation, position))
        if bill is not None and now < bill["expires_utc"]:
            price, source = bill["cost_units"], "invoice"
        costs.append(dict(position=position, provider=attempt["provider"], version=attempt["version"],
                          source=source, cost_units=price))
    subtotal = sum(item["cost_units"] for item in costs if item["cost_units"] is not None)
    unresolved = sum(item["cost_units"] is None for item in costs)
    complete = bool(costs) and not unresolved
    return _freeze(dict(schema="heart.gateway.cost.v1", operation=target.operation,
                        status=target.status, calls=target.calls, costs=costs,
                        known_partial=subtotal, unresolved=unresolved,
                        cost_status="known" if complete else "unknown",
                        cost_units=subtotal if complete else None, through=len(rows), as_of_utc=now))


# The trusted store retains commitments only. Pricing rows live in a separate
# replica. An authenticated but contradictory head stops this generation.
_LIMIT = 256
_STOPPED = b"!"
_WIDTH = 1 + sha256().digest_size
_MISSING = bytes(_WIDTH)
_SCHEMA = """CREATE TABLE billing(
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    clock INTEGER NOT NULL, size INTEGER NOT NULL, prefix BLOB NOT NULL,
    pins BLOB NOT NULL, checksum BLOB NOT NULL)"""


def _copy(row):
    _require(type(row) is dict, "expected a scalar invoice")
    item = row.copy()
    _require(len(item) <= len(_HEADER)+2 and all(
        type(k) is str and k.isascii() and len(k) <= 32 and
        ((type(v) is str and v.isascii() and len(v) <= 64)
         or (type(v) is int and 0 <= v < 2**53)) for k, v in item.items()),
        "unrepresentable invoice")
    return item


def invoice_pin(row):
    """For a trusted issuer to commit a verified record, never a replica reader."""
    return sha256(b"heart.gateway.invoice.v1\0" + _line(_copy(row))).hexdigest()


@contextmanager
def _locked(gateway):
    _require(type(gateway) is DurableGateway, "expected durable gateway")
    with gateway._lock as writer:
        _require(not writer.active, "gateway not quiescent")
        yield writer


def ledger_epoch(gateway):
    """Use the actual pinned journal header, never an invoice-supplied epoch."""
    with _locked(gateway) as writer:
        with writer.path.open("rb") as file:
            return json.loads(file.readline())["epoch"]


def _anchor(writer):
    return os.fstat(writer.fd).st_size, writer.digest.digest()


def _extends(writer, size, prefix):
    length, current = _anchor(writer)
    if length <= size:
        return length == size and current == prefix
    # The Gateway log can grow independently between accounting runs.
    check = sha256()
    for offset in range(0, size, 65536):
        block = os.pread(writer.fd, min(size-offset, 65536), offset)
        check.update(block)
    return check.digest() == prefix


def _state(identity, clock, size, prefix, pins):
    data = _line([identity, clock, size]) + prefix + pins
    return clock, size, prefix, pins, sha256(data).digest()


def provision(path, gateway):
    """Create once under independent host protection. Retain the returned ID."""
    path = Path(path).absolute()
    creation = uuid4().hex
    with _locked(gateway) as writer:
        identity = (ledger_epoch(gateway), creation)
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        with _database(path) as db:
            db.execute(_SCHEMA)
            db.execute("INSERT INTO billing VALUES(1,?,?,?,?,?)",
                       _state(identity, 0, *_anchor(writer), b""))
    return creation


def _stamp(pin):
    try:
        return b"\1" + bytes.fromhex(_digest(pin))
    except ContractError:
        return _MISSING


def _observe(old, pins):
    """Keep every verified position, including those after a damaged one."""
    if old == _STOPPED or type(pins) is not list:
        return old, False
    if len(pins) > _LIMIT:
        return _STOPPED, False
    # None is an explicit slot reserved by the host. A first packet of
    # unrelated objects (no text commitments or reserved slots) is not a head.
    items = pins.copy()
    if items and not old and all(type(p) is not str and p is not None for p in items):
        return old, False
    stamps = [_stamp(pin) for pin in items]
    merged = bytearray(old)
    for i, stamp in enumerate(stamps):
        offset = i*_WIDTH
        previous = old[offset:offset+_WIDTH]
        if not previous or previous == _MISSING:
            merged[offset:offset+_WIDTH] = stamp
        elif stamp not in (_MISSING, previous):
            return _STOPPED, False
    return bytes(merged), len(stamps)*_WIDTH == len(merged) and _MISSING not in stamps


class InvoiceJournal:
    """Consume the host's independent latest ordered pins and a pricing replica.

    The host supplies a monotone UTC read time. Retry uncommitted announcements
    first on restart. Never derive pins from the replica in the read path.
    """

    def __init__(self, path, creation, gateway):
        _require(type(creation) is str and re.fullmatch("[0-9a-f]{32}", creation),
                 "invalid billing identity")
        self._path = Path(path).absolute()
        self._gateway = gateway
        self._identity = (ledger_epoch(gateway), creation)

    def _advance(self, writer, pins, now):
        try:
            observed = _timestamp(now)
        except ContractError:
            # Unknown observation time denies the read, but a newly received
            # host position still fences older deliveries.
            observed = -1
        try:
            with _database(self._path) as db:
                _require([r[0] for r in db.execute("SELECT sql FROM sqlite_master")] == [_SCHEMA],
                         "unexpected invoice database")
                row = db.execute("SELECT * FROM billing WHERE singleton=1").fetchone()
                _require(row is not None, "missing invoice progress")
                clock, size, prefix, old, _ = row[1:]
                _require(type(size) is int and size > 0 and type(prefix) is bytes and len(prefix) == 32
                         and type(old) is bytes and (old == _STOPPED or
                         (len(old) <= _WIDTH*_LIMIT and len(old) % _WIDTH == 0
                          and all(flag in (0, 1) for flag in old[::_WIDTH])))
                         and row[1:] == _state(self._identity, _timestamp(clock), size, prefix, old),
                         "invalid invoice progress or identity")
                latest, valid = _observe(old, pins)
                extends = _extends(writer, size, prefix)
                anchor = _anchor(writer) if extends else (size, prefix)
                state = _state(self._identity, max(observed, clock), *anchor, latest)
                if row[1:] != state:
                    db.execute("UPDATE billing SET clock=?, size=?, prefix=?, pins=?, checksum=?", state)
        except RecoveryError as error:
            raise ContractError("invoice progress unavailable") from error
        _require(extends and valid and observed >= clock, "stale or conflicting accounting history")
        return latest

    def project(self, records, *, pins, now_utc, operation, scope, input_digest, requested_units):
        with _locked(self._gateway) as writer:
            receipts = self._gateway._receipts
            # Commit the host position before touching the replayable delivery.
            latest = self._advance(writer, pins, now_utc)
            query = _request(operation, scope, input_digest, requested_units)
            _receipt(receipts, query)
            _require(type(records) is list and len(records)*_WIDTH == len(latest), "incomplete invoices")
            rows = [_copy(row) for row in records.copy()]
            _require(b"".join(_stamp(invoice_pin(r)) for r in rows) == latest,
                     "unattested invoice")
            ledger, billing = self._identity
            return _reconcile(receipts, query, rows, ledger=ledger, billing=billing, now=now_utc)
