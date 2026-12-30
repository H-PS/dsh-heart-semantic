"""Cost export must survive a JSON consumer using binary64 numbers."""
import json
from unittest.mock import Mock

from s90_integrated.schema import ContractError
from s90_lanes.gateway import ProviderResult
from s90_lanes.gateway_cost_json import export_cost
from s90_lanes.gateway_invoice import InvoiceJournal, invoice_pin, ledger_epoch, provision
from s90_lanes.test_gateway_invoice import Fixture, charge, request, withdraw


class CostExportTests(Fixture):
    def setUp(self):
        super().setUp()
        self.creation = provision(self.path, self.gateway)
        self.row = charge(ledger=ledger_epoch(self.gateway), billing=self.creation)

    def read(self, *rows, attested=None, now=20, **changes):
        pins = [invoice_pin(r) for r in (rows if attested is None else attested)]
        book = InvoiceJournal(self.path, self.creation, self.gateway)
        raw = export_cost(book, list(rows), pins=pins, now_utc=now, **request(**changes))
        self.assertIs(type(raw), bytes)
        # Retain the exact integer held by a consumer using a binary64 Number.
        return json.loads(raw, parse_int=lambda s: int(float(s)))

    def test_sum_of_two_safe_charges_stays_exact(self):
        packet = self.read(dict(self.row, cost_units=2**53-2))
        self.assertEqual(int(packet["cost_units"]), 2**53+1)
        self.assertEqual(packet["known_partial"], str(2**53+1))
        self.assertEqual(packet["cost_units"], packet["known_partial"])
        self.assertEqual(packet["cost_status"], "known")
        self.assertEqual([r["cost_units"] for r in packet["costs"]], ["3", str(2**53-2)])

    def test_ordinary_and_zero_retain_the_same_decimal_type(self):
        for amount in (0, 7, 2**53-4, 2**53-3, 2**53-1):
            with self.subTest(amount=amount):
                # Independent progress per newly issued bill, no replacement of signed rows.
                if amount:
                    self.path = self.path.with_name("bill-" + str(amount))
                    self.creation = provision(self.path, self.gateway)
                row = dict(self.row, billing=self.creation, cost_units=amount)
                packet = self.read(row)
                self.assertEqual(packet["schema"], "heart.gateway.cost.decimal.v1")
                self.assertEqual(packet["cost_units"], str(3+amount))
                self.assertEqual(packet["costs"][1]["cost_units"], str(amount))
                self.assertEqual(packet["costs"][1]["version"], "2")
                self.assertEqual(packet["calls"], 2)
                self.assertEqual(packet["status"], "degraded")

    def test_unresolved_is_null_even_with_a_large_known_charge(self):
        self.answers["first"] = ProviderResult("failed", 1, True, 2**80+1)
        self.submit(operation="large")
        packet = self.read(operation="large")
        self.assertEqual(packet["known_partial"], str(2**80+1))
        self.assertEqual(packet["costs"][0]["cost_units"], str(2**80+1))
        self.assertEqual(packet["unresolved"], 1)
        self.assertIsNone(packet["costs"][1]["cost_units"])
        self.assertEqual(packet["cost_status"], "unknown")
        self.assertIsNone(packet["cost_units"])

    def test_no_dispatch_or_authoritative_zero_are_distinct(self):
        self.submit(operation="empty", providers=("empty",))
        packet = self.read(operation="empty")
        self.assertEqual((packet["calls"], packet["costs"]), (0, []))
        self.assertEqual(packet["known_partial"], "0")
        self.assertIsNone(packet["cost_units"])
        self.answers["second"] = ProviderResult("completed", 2, True, 0)
        self.submit(operation="free", providers=("second",))
        packet = self.read(operation="free")
        self.assertEqual((packet["calls"], packet["cost_units"]), (1, "0"))

    def test_expiry_cannot_be_reversed_by_old_time(self):
        self.assertEqual(self.read(self.row, now=39)["cost_units"], "10")
        self.assertIsNone(self.read(self.row, now=40)["cost_units"])
        with self.assertRaises(ContractError):
            self.read(self.row, now=39)

    def test_missing_withdrawal_prevents_reuse_after_restart(self):
        self.assertEqual(self.read(self.row)["cost_units"], "10")
        tail = withdraw(self.row)
        with self.assertRaises(ContractError):
            self.read(self.row, attested=[self.row, tail])
        self.gateway.close()
        self.gateway = self.start()
        with self.assertRaises(ContractError):
            self.read(self.row)
        packet = self.read(self.row, tail)
        self.assertEqual((packet["known_partial"], packet["unresolved"]), ("3", 1))
        self.assertIsNone(packet["cost_units"])
        self.assertEqual(self.submit(), self.receipt)
        self.assertEqual(self.usage, self.gateway.usage())
        self.assertEqual(len(self.calls), 2)

    def test_unmatched_request_cannot_bypass_newer_announcement(self):
        tail = withdraw(self.row)
        with self.assertRaises(ContractError):
            self.read(self.row, tail, scope="another")
        with self.assertRaises(ContractError):
            self.read(self.row)
        self.assertIsNone(self.read(self.row, tail)["cost_units"])

    def test_projection_requires_a_journal_and_does_not_export_private_fields(self):
        fake = Mock(spec=InvoiceJournal)
        with self.assertRaises(ContractError):
            export_cost(fake, [], pins=[], now_utc=20, **request())
        fake.project.assert_not_called()
        packet = self.read(self.row)
        self.assertEqual(set(packet), {"schema", "operation", "status", "calls", "costs",
                                      "known_partial", "unresolved", "cost_status", "cost_units",
                                      "through", "as_of_utc"})
        for item in packet["costs"]:
            self.assertEqual(set(item), {"position", "provider", "version", "source", "cost_units"})
