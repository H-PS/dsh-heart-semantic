"""Synthetic late prices use independent invoice and reservation identities."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.gateway import ProviderResult, ProviderSpec
from s90_lanes.gateway_recovery import DurableGateway


def request(operation="op", **changes):
    return dict(dict(operation=operation, scope="thread", requested_units=5,
                     input_digest=sha256(operation.encode()).hexdigest()), **changes)


def charge(**changes):
    return dict(dict(request(), action="charge", seq=1, at_utc=10, invoice="one",
                     ledger="a"*32, billing="b"*32, position=2, provider="second",
                     version=2, cost_units=7, expires_utc=40), **changes)


def withdraw(row, **changes):
    item = dict(row, action="withdraw", source=row["seq"], seq=row["seq"]+1,
                at_utc=row["at_utc"]+1)
    del item["cost_units"], item["expires_utc"]
    return dict(item, **changes)


class Fixture(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data, self.host, self.path = [Path(folder.name)/n for n in ("data", "host", "book")]
        self.data.mkdir()
        self.host.mkdir()
        self.calls = []
        self.answers = {"first": ProviderResult("failed", 1, True, 3),
                        "second": ProviderResult("completed", 4, False)}
        self.gateway = self.start(True)
        self.receipt = self.submit()
        self.usage = self.gateway.usage()

    def start(self, create=False):
        def reply(name, query):
            self.calls.append((name, query["operation"]))
            return self.answers.get(name)
        bindings = [(ProviderSpec(name, version, limit, 20),
                     lambda r, name=name: reply(name, r))
                    for name, version, limit in (("first", 1, 4), ("second", 2, 4), ("empty", 1, 0))]
        gateway = DurableGateway(self.data, self.host, bindings, create=create)
        self.addCleanup(gateway.close)
        return gateway

    def submit(self, operation="op", providers=("first", "second")):
        return self.gateway.submit(**request(operation), providers=providers)


class PriceTests(Fixture):
    def project(self, *rows, now=20, operation="op"):
        from s90_lanes.gateway_invoice import _reconcile
        return _reconcile(self.gateway._receipts, request(operation), list(rows),
                          ledger="a"*32, billing="b"*32, now=now)

    def test_late_fallback_adds_only_missing_amount(self):
        for rows, amount, subtotal, unresolved in (([], None, 3, 1), ([charge()], 10, 10, 0),
                                                  ([charge(cost_units=0)], 3, 3, 0)):
            packet = self.project(*rows)
            self.assertEqual((packet["cost_units"], packet["known_partial"], packet["unresolved"]),
                             (amount, subtotal, unresolved))
            self.assertEqual((packet["status"], packet["calls"]), ("degraded", 2))
            self.assertEqual(packet["cost_status"], "unknown" if unresolved else "known")
        self.assertEqual(self.receipt, self.submit())
        self.assertEqual(self.usage, self.gateway.usage())
        self.assertEqual(len(self.calls), 2)

    def test_only_exact_unpriced_attempt_can_receive_an_invoice(self):
        for change in (dict(ledger="c"*32), dict(billing="c"*32), dict(operation="wrong"),
                       dict(input_digest="f"*64), dict(scope="other"), dict(requested_units=6),
                       dict(position=1), dict(provider="first"), dict(version=1),
                       dict(position=1, provider="first", version=1)):
            with self.subTest(keys=list(change)), self.assertRaises(ContractError):
                self.project(charge(**change))

    def test_withdrawal_expiry_and_distinct_reissue(self):
        row = charge()
        revoke = withdraw(row)
        for packet in (self.project(row, revoke), self.project(row, now=40)):
            self.assertIsNone(packet["cost_units"])
            self.assertEqual((packet["known_partial"], packet["unresolved"]), (3, 1))
        new = charge(seq=3, at_utc=19, cost_units=5, invoice="two")
        self.assertEqual(self.project(row, revoke, new)["cost_units"], 8)
        self.assertEqual(self.project(row, dict(new, seq=2, at_utc=40, expires_utc=50),
                                      now=40)["cost_units"], 8)

    def test_conflict_duplicate_and_reused_ids_fail_even_after_withdrawal(self):
        row = charge()
        later = charge(seq=2, at_utc=11)
        other = charge(operation="other", input_digest=request("other")["input_digest"])
        self.submit("other")
        for rows in ([row, row], [row, later], [row, dict(later, invoice="two")],
                     [row, withdraw(row), dict(later, seq=3)],
                     [row, dict(other, seq=2)], [row, withdraw(row), dict(other, seq=3, at_utc=12)],
                     [row, withdraw(row, version=1)], [row, withdraw(row, invoice="two")],
                     [row, withdraw(row, source=2)], [row, withdraw(row), withdraw(row, seq=3)],
                     [row, withdraw(row, operation="other")], [row, withdraw(row, at_utc=9)]):
            with self.subTest(case=rows[-1]["action"], length=len(rows)), self.assertRaises(ContractError):
                self.project(*rows)

    def test_skipped_prefix_is_counted_in_position_but_never_in_cost(self):
        result = self.submit("route", ("missing", "empty", "second"))
        self.assertEqual((len(result["attempts"]), result["calls"]), (3, 1))
        row = charge(**request("route"), position=3)
        self.assertEqual(self.project(row, operation="route")["cost_units"], 7)
        for i, name in enumerate(("missing", "empty"), 1):
            with self.assertRaises(ContractError):
                self.project(dict(row, position=i, provider=name, version=1), operation="route")
        self.gateway.cancel("cancel")
        for operation in ("cancel", "reject"):
            self.submit(operation, ("missing", "empty"))
            packet = self.project(operation=operation)
            self.assertEqual((packet["calls"], packet["unresolved"], packet["cost_units"]), (0, 0, None))
            with self.assertRaises(ContractError):
                self.project(charge(**request(operation)), operation=operation)

    def test_lost_result_with_no_confirmation_does_not_imply_zero(self):
        self.answers.clear()
        self.submit("lost")
        packet = self.project(operation="lost")
        self.assertEqual((packet["status"], packet["known_partial"], packet["unresolved"]),
                         ("unknown", 0, 1))
        self.assertIsNone(packet["cost_units"])
        late = charge(**request("lost"), position=1, provider="first", version=1, cost_units=0)
        paid = self.project(late, operation="lost")
        self.assertEqual((paid["status"], paid["cost_units"]), ("unknown", 0))
        self.assertIsNone(self.submit("lost")["cost_units"])

    def test_strict_types_and_no_unexpected_fields(self):
        for field, wrong in (("seq", True), ("action", []), ("cost_units", -1), ("cost_units", True),
                             ("cost_units", 1.0), ("position", True), ("position", 0), ("version", 2.0),
                             ("requested_units", 5.0), ("invoice", ""), ("at_utc", 21),
                             ("expires_utc", 10), ("extra", "ignored")):
            with self.subTest(field=field), self.assertRaises(ContractError):
                self.project(charge(**{field: wrong}))
        for key in charge():
            row = charge()
            del row[key]
            with self.subTest(key=key), self.assertRaises(ContractError):
                self.project(row)

    def test_projection_is_read_only_and_limits_disclosure(self):
        row = charge(invoice="private")
        packet = self.project(row)
        self.assertEqual([r["source"] for r in packet["costs"]], ["receipt", "invoice"])
        self.assertEqual([r["position"] for r in packet["costs"]], [1, 2])
        self.assertNotIn("private", str(packet))
        self.assertNotIn(row["input_digest"], str(packet))
        with self.assertRaises(TypeError):
            packet["costs"][1]["cost_units"] = 0

    def test_late_withdrawal_of_expired_bill_does_not_revoke_replacement(self):
        first = charge(expires_utc=14)
        replacement = charge(seq=2, at_utc=14, invoice="new", cost_units=1)
        delayed = withdraw(first, seq=3, at_utc=15)
        self.assertEqual(self.project(first, replacement, delayed)["cost_units"], 4)
        with self.assertRaises(ContractError):
            self.project(first, dict(replacement, at_utc=13), delayed, now=45)

    def test_same_amount_on_other_operation_does_not_complete_the_reader(self):
        self.submit("peer")
        row = charge(**request("peer"))
        self.assertIsNone(self.project(row)["cost_units"])
        self.assertEqual(self.project(row, operation="peer")["cost_units"], 10)
        self.assertEqual(self.project(row, charge(seq=2, invoice="new", cost_units=2))["cost_units"], 5)
