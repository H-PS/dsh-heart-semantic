"""An opt-in host-side acceptance check for one private decimal export.

The issuing host keeps the offer local. Only the payload goes to an authorized
consumer. Apply the check to its exact reply, after parsing and before use.
The trusted writer must record every new head separately, including gaps.
"""
from dataclasses import dataclass

from s90_lanes.gateway import _require
from s90_lanes.gateway_cost_json import export_cost
from s90_lanes.gateway_invoice import InvoiceJournal, _LIMIT, _locked


def observe_cost(journal, *, pins, now_utc):
    """Commit trusted progress independently of delivery, even without invoice rows."""
    _require(type(journal) is InvoiceJournal, "expected an invoice journal")
    with _locked(journal._gateway) as writer:
        journal._advance(writer, pins, now_utc)


@dataclass(frozen=True, init=False, slots=True, repr=False)
class CostOffer:
    """A local pending read. Discard on restart and reproject after host replay."""

    _journal: InvoiceJournal
    _pins: tuple
    _clock: int
    payload: bytes

    def __init__(self, journal, records, *, pins, now_utc, operation, scope, input_digest, requested_units):
        # Let the journal commit the trusted time even for an invalid head.
        # One extra slot preserves its overflow stop without an unbounded copy.
        head = pins[:_LIMIT+1] if type(pins) is list else None
        payload = export_cost(journal, records, pins=head, now_utc=now_utc, operation=operation,
                              scope=scope, input_digest=input_digest, requested_units=requested_units)
        object.__setattr__(self, "_journal", journal)
        object.__setattr__(self, "_pins", tuple(head))
        object.__setattr__(self, "_clock", now_utc)
        object.__setattr__(self, "payload", payload)

    def accept(self, received, *, now_utc):
        """Match exact bytes and recheck position and UTC at a final transaction."""
        matches = type(received) is bytes and received == self.payload
        # Use only the host's original positions. The journal refuses an older
        # prefix, a conflicting/gapped head or a time below its durable clock.
        observe_cost(self._journal, pins=list(self._pins), now_utc=now_utc)
        # A malformed reply cannot hide a newer trusted clock from the next reader.
        _require(matches, "changed accounting reply")
        _require(now_utc == self._clock, "accounting reply must be refreshed")
        return self.payload
