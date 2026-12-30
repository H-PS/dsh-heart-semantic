"""Opt-in JSON for authorized local readers of the private invoice journal.

Prices, subtotals, totals and provider versions are unsigned decimal strings.
An unknown amount remains JSON null. Never accept a caller's cached packet.
"""
import json

from s90_integrated.schema import ContractError
from s90_lanes.gateway import _require
from s90_lanes.gateway_invoice import InvoiceJournal


def _decimal(value):
    if value is None:
        return None
    _require(type(value) is int and value >= 0, "invalid billing integer")
    try:
        return str(value)
    except ValueError as error:
        raise ContractError("billing integer exceeds decimal conversion limit") from error


def export_cost(journal, records, *, pins, now_utc, operation, scope, input_digest, requested_units):
    """Take a fresh, fully verified projection. Expose only the permitted cost fields."""
    _require(type(journal) is InvoiceJournal, "expected an invoice journal")
    packet = journal.project(records, pins=pins, now_utc=now_utc, operation=operation,
                             scope=scope, input_digest=input_digest, requested_units=requested_units)
    _require(packet["schema"] == "heart.gateway.cost.v1", "unexpected accounting schema")
    result = {k: packet[k] for k in ("operation", "status", "calls", "unresolved", "cost_status",
                                    "through", "as_of_utc")}
    result.update(schema="heart.gateway.cost.decimal.v1",
                  cost_units=_decimal(packet["cost_units"]),
                  known_partial=_decimal(packet["known_partial"]),
                  costs=[dict(position=r["position"], provider=r["provider"],
                              version=_decimal(r["version"]), source=r["source"],
                              cost_units=_decimal(r["cost_units"])) for r in packet["costs"]])
    return json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
