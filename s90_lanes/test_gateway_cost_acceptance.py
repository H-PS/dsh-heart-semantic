"""Late observation by another authorized writer must fence a pending reply."""
import json
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.gateway_cost_acceptance import CostOffer, observe_cost
from s90_lanes.gateway_invoice import InvoiceJournal, invoice_pin, ledger_epoch, provision
from s90_lanes.test_gateway_invoice import Fixture, charge, request, withdraw


class AcceptanceTests(Fixture):
    def setUp(self):
        super().setUp()
        self.creation = provision(self.path, self.gateway)
        self.row = charge(ledger=ledger_epoch(self.gateway), billing=self.creation)
        self.cancel = withdraw(self.row)
        self.pins = [invoice_pin(self.row)]
        self.rows = [self.row]
        self.offer = self.prepare()

    def book(self):
        return InvoiceJournal(self.path, self.creation, self.gateway)

    def prepare(self, now=20, **changes):
        return CostOffer(self.book(), self.rows, pins=self.pins, now_utc=now, **request(**changes))

    def publish(self, *rows, now=20):
        observe_cost(self.book(), pins=[invoice_pin(r) for r in rows], now_utc=now)

    def test_unchanged_exact_offer_idempotent_without_dispatch(self):
        raw = self.offer.payload
        self.assertEqual(json.loads(raw)["cost_units"], "10")
        for _ in range(2):
            self.assertEqual(self.offer.accept(raw, now_utc=20), raw)
        self.assertEqual(self.gateway.usage(), self.usage)
        self.assertEqual(len(self.calls), 2)

    def test_withdrawal_fences_pending_reply(self):
        self.publish(self.row, self.cancel)
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_delivered_after_withdrawal_is_unknown(self):
        self.rows.append(self.cancel)
        self.pins.append(invoice_pin(self.cancel))
        after = self.prepare()
        self.assertIsNone(json.loads(after.accept(after.payload, now_utc=20))["cost_units"])
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_unknown_cannot_replace_late_charge(self):
        other = self.path.with_name("unpriced")
        book = InvoiceJournal(other, provision(other, self.gateway), self.gateway)
        pending = CostOffer(book, [], pins=[], now_utc=20, **request())
        self.assertIsNone(json.loads(pending.payload)["cost_units"])
        observe_cost(book, pins=[invoice_pin(dict(self.row, billing=book._identity[1]))], now_utc=20)
        with self.assertRaises(ContractError):
            pending.accept(pending.payload, now_utc=20)

    def test_host_clock_can_advance_without_new_bills(self):
        self.publish(self.row, now=40)
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)
        after = self.prepare(now=40)
        self.assertIsNone(json.loads(after.accept(after.payload, now_utc=40))["cost_units"])

    def test_new_local_time_fences_old_timestamp_even_after_retry(self):
        for now in (40, 20):
            with self.subTest(now=now), self.assertRaises(ContractError):
                self.offer.accept(self.offer.payload, now_utc=now)

    def test_missing_last_position_fences_reopened_writer(self):
        with self.assertRaises(ContractError):
            observe_cost(self.book(), pins=[*self.pins, None], now_utc=20)
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)
        self.gateway.close()
        self.gateway = self.start()
        with self.assertRaises(ContractError):
            self.prepare()
        self.publish(self.row, self.cancel)

    def test_conflicting_head_stays_stopped(self):
        with self.assertRaises(ContractError):
            self.publish(dict(self.row, cost_units=8))
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_coherent_repricing_and_noncanonical_text_are_rejected(self):
        raw = self.offer.payload
        fake = json.loads(raw)
        fake["costs"][-1]["cost_units"] = "8"
        fake["cost_units"] = fake["known_partial"] = "11"
        changed = json.dumps(fake, sort_keys=True, separators=(",", ":")).encode()
        for item in (changed, raw+b" ", raw.decode(), bytearray(raw), None, True):
            with self.subTest(kind=type(item)), self.assertRaises(ContractError):
                self.offer.accept(item, now_utc=20)
        self.assertEqual(self.offer.accept(raw, now_utc=20), raw)

    def test_mutated_lists_cannot_redirect_offer(self):
        self.rows.clear()
        self.pins.clear()
        self.assertEqual(self.offer.accept(self.offer.payload, now_utc=20), self.offer.payload)
        self.publish(self.row, self.cancel)
        self.pins.extend(map(invoice_pin, (self.row, self.cancel)))
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_late_observation_during_serialization_invalidates_offer(self):
        from s90_lanes.gateway_cost_json import export_cost

        def deliver(*args, **kwargs):
            payload = export_cost(*args, **kwargs)
            self.publish(self.row, self.cancel)
            return payload

        with patch("s90_lanes.gateway_cost_acceptance.export_cost", deliver):
            pending = self.prepare()
        with self.assertRaises(ContractError):
            pending.accept(pending.payload, now_utc=20)

    def test_missing_database_never_bootstraps_from_reply(self):
        self.path.unlink()
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)
        self.assertFalse(self.path.exists())

    def test_binding_and_time_do_not_accept_aliases(self):
        for now in (True, 20.0, 19, -1):
            with self.subTest(now=now), self.assertRaises(ContractError):
                self.offer.accept(self.offer.payload, now_utc=now)
        with self.assertRaises(ContractError):
            self.prepare(scope="other")
        with self.assertRaises(ContractError):
            self.prepare(requested_units=True)

    def test_rejected_return_still_commits_trusted_acceptance_time(self):
        with self.assertRaises(ContractError):
            self.offer.accept(b"not the reply", now_utc=40)
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_invalid_offer_head_cannot_hide_later_host_time(self):
        with self.assertRaises(ContractError):
            CostOffer(self.book(), self.rows, pins=tuple(self.pins), now_utc=40, **request())
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_overflow_stops_the_generation_instead_of_truncating_progress(self):
        with self.assertRaises(ContractError):
            CostOffer(self.book(), self.rows, pins=[*self.pins, *([None]*256)],
                      now_utc=20, **request())
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_simultaneous_readers_observe_committed_late_update(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier, Event

        ready = Barrier(3, timeout=10)
        delivered = Event()

        def receive():
            response = self.prepare()
            ready.wait()
            self.assertTrue(delivered.wait(10))
            with self.assertRaises(ContractError):
                response.accept(response.payload, now_utc=20)

        with ThreadPoolExecutor(max_workers=2) as executor:
            readers = [executor.submit(receive) for _ in range(2)]
            ready.wait()
            self.publish(self.row, self.cancel)
            delivered.set()
            for reader in readers:
                reader.result(timeout=10)

    def test_closing_the_writer_invalidates_in_memory_offer(self):
        self.gateway.close()
        self.gateway = self.start()
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)
        fresh = self.prepare()
        self.assertEqual(fresh.accept(fresh.payload, now_utc=20), self.offer.payload)
        self.assertEqual(len(self.calls), 2)

    def test_unchanged_payload_cannot_follow_another_issuers_book(self):
        other = self.path.with_name("other")
        provision(other, self.gateway)
        other.replace(self.path)
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_later_withdrawal_is_kept_even_with_broken_clock(self):
        with self.assertRaises(ContractError):
            self.publish(self.row, self.cancel, now=False)
        with self.assertRaises(ContractError):
            self.offer.accept(self.offer.payload, now_utc=20)

    def test_public_fields_cannot_be_rebound(self):
        for key, value in (("payload", b"unknown"), ("_pins", ()), ("_clock", 40)):
            with self.subTest(field=key), self.assertRaises(AttributeError):
                setattr(self.offer, key, value)
        self.assertNotIn(self.offer.payload.decode(), repr(self.offer))
