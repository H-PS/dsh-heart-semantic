"""The host's invoice commitments survive damage to the billing replica."""
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes import gateway_invoice as billing
from s90_lanes.test_gateway_invoice import Fixture, charge, request, withdraw


class JournalTests(Fixture):
    def setUp(self):
        super().setUp()
        self.epoch = billing.ledger_epoch(self.gateway)
        self.creation = billing.provision(self.path, self.gateway)
        self.row = charge(ledger=self.epoch, billing=self.creation)
        self.revoke = withdraw(self.row)
        self.book = self.open()

    def open(self):
        return billing.InvoiceJournal(self.path, self.creation, self.gateway)

    def read(self, *rows, attested=None, now=20, **changes):
        pins = [billing.invoice_pin(row) for row in (rows if attested is None else attested)]
        return self.book.project(list(rows), pins=pins, now_utc=now, **request(**changes))

    def restart(self):
        self.gateway.close()
        self.gateway = self.start()
        self.book = self.open()

    def test_repeated_after_restart_keeps_gateway_files_identical(self):
        def files():
            return [(d/n).read_bytes() for d, n in ((self.data, "gateway.jsonl"), (self.host, "gateway.head"))]
        before = files()
        self.assertIsNone(self.read()["cost_units"])
        packet = self.read(self.row)
        self.assertEqual(packet["cost_units"], 10)
        for _ in range(2):
            self.restart()
            self.assertEqual(self.read(self.row), packet)
            self.assertEqual(self.submit(), self.receipt)
            self.assertEqual(self.gateway.usage(), self.usage)
            self.assertEqual(files(), before)
            self.assertEqual(len(self.calls), 2)

    def test_unattested_payload_never_makes_a_bill(self):
        for pins in (None, [], [b"wrong"], [True], [b"x"*32]):
            with self.assertRaises(ContractError):
                self.book.project([self.row], pins=pins, now_utc=20, **request())
        self.assertIsNone(self.read()["cost_units"])

    def test_reader_must_present_the_original_request(self):
        for changes in (dict(operation="other"), dict(input_digest="a"*64),
                        dict(scope="other"), dict(requested_units=2), dict(requested_units=True)):
            with self.subTest(fields=list(changes)), self.assertRaises(ContractError):
                self.read(self.row, **changes)
        self.assertEqual(self.read(self.row)["cost_units"], 10)

    def test_missing_withdrawal_blocks_old_head_across_reopen(self):
        self.read(self.row)
        with self.assertRaises(ContractError):
            self.read(self.row, attested=[self.row, self.revoke])
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row)
        with self.assertRaises(ContractError):
            self.read(self.row, dict(self.revoke, at_utc=16), attested=[self.row, self.revoke])
        packet = self.read(self.row, self.revoke)
        self.assertIsNone(packet["cost_units"])
        self.assertEqual((packet["known_partial"], packet["unresolved"]), (3, 1))
        with self.assertRaises(ContractError):
            self.read(self.row)

    def test_stale_clock_does_not_hide_new_revocation_and_old_time_cannot_undo_expiry(self):
        self.assertIsNone(self.read(self.row, now=40)["cost_units"])
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row, self.revoke, now=39)
        with self.assertRaises(ContractError):
            self.read(self.row, now=41)
        with self.assertRaises(ContractError):
            self.read(self.row, self.revoke, now=40)
        self.assertIsNone(self.read(self.row, self.revoke, now=41)["cost_units"])

    def test_bad_replica_cannot_rewrite_host_commitments(self):
        head = [self.row, self.revoke]
        for rows in ([None], [], [self.row, dict(self.revoke, invoice="other")],
                     [self.row, dict(self.revoke, seq=2.0)], [self.row, {"bad": []}]):
            with self.assertRaises(ContractError):
                self.read(*rows, attested=head)
        self.assertIsNone(self.read(*head)["cost_units"])

    def test_changed_attested_prefix_with_new_tail_requires_audit(self):
        self.read(self.row)
        with self.assertRaises(ContractError):
            self.read(dict(self.row, cost_units=8), self.revoke)
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row)

    def test_billing_identity_and_gateway_epoch_are_independent(self):
        another = self.path.with_name("other")
        other_id = billing.provision(another, self.gateway)
        with self.assertRaises(ContractError):
            billing.InvoiceJournal(another, self.creation, self.gateway).project(
                [], pins=[], now_utc=20, **request())
        self.book = billing.InvoiceJournal(another, other_id, self.gateway)
        with self.assertRaises(ContractError):
            self.read(self.row)
        self.book = self.open()
        with self.assertRaises(ContractError):
            self.read(dict(self.row, ledger="e"*32))

    def test_accounting_refuses_in_flight_callback(self):
        def observe(_):
            with self.assertRaises(ContractError):
                self.read(self.row)
            observed.append(True)
            return self.answers["second"]
        observed = []
        with patch.dict(self.gateway._providers, first=(self.gateway._providers["first"][0], observe)):
            self.submit("new", ("first",))
        self.assertEqual(observed, [True])
        self.assertEqual(self.read(self.row)["cost_units"], 10)

    def test_missing_progress_must_not_create_a_fresh_book(self):
        self.path.unlink()
        with self.assertRaises(ContractError):
            self.read()
        self.assertFalse(self.path.exists())

    def test_gateway_log_extension_permitted_but_pair_rollback_is_refused(self):
        journal, pin = self.data/"gateway.jsonl", self.host/"gateway.head"
        prefix, mark = journal.read_bytes(), pin.read_bytes()
        self.assertEqual(self.read(self.row)["cost_units"], 10)
        self.submit("next")
        self.assertEqual(self.read(self.row)["cost_units"], 10)
        self.gateway.close()
        journal.write_bytes(prefix)
        pin.write_bytes(mark)
        with self.assertRaises(ContractError):
            self.restart()
            self.read(self.row)

    def test_foreign_ledger_is_denied_even_with_an_empty_invoice_sequence(self):
        self.gateway.close()
        self.data, self.host = self.path.with_name("newdata"), self.path.with_name("newhost")
        self.data.mkdir()
        self.host.mkdir()
        self.gateway = self.start(True)
        self.assertEqual(self.submit(), self.receipt)
        with self.assertRaises(ContractError):
            self.book = self.open()
            self.read()

    def test_issued_commitment_never_accepts_extra_fields_or_bool_aliases(self):
        for invalid in (dict(self.row, cost_units=True), dict(self.row, value=[]),
                        dict(self.row, operation="\ud800"), dict(self.row, version=10**5000)):
            with self.assertRaises(ContractError):
                billing.invoice_pin(invalid)

    def test_new_generation_provision_is_exclusive(self):
        with self.assertRaises(FileExistsError):
            billing.provision(self.path, self.gateway)
        self.assertEqual(self.read(self.row)["cost_units"], 10)

    def test_damaged_head_with_recognized_prefix_retains_missing_position(self):
        self.read(self.row)
        with self.assertRaises(ContractError):
            self.book.project([self.row], pins=[billing.invoice_pin(self.row), None],
                              now_utc=20, **request())
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row)
        self.assertIsNone(self.read(self.row, self.revoke)["cost_units"])

    def test_damaged_prefix_retains_verified_withdrawal_and_blocks_replacement(self):
        self.read(self.row)
        with self.assertRaises(ContractError):
            self.book.project([], pins=[None, billing.invoice_pin(self.revoke)],
                              now_utc=20, **request())
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row, dict(self.revoke, at_utc=18))

    def test_gap_between_verified_positions_can_be_filled_without_rewriting_tail(self):
        final = charge(ledger=self.epoch, billing=self.creation, invoice="new", seq=3,
                       at_utc=13, cost_units=4)
        with self.assertRaises(ContractError):
            self.book.project([], pins=[billing.invoice_pin(self.row), None, billing.invoice_pin(final)],
                              now_utc=20, **request())
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row)
        self.assertEqual(self.read(self.row, self.revoke, final)["cost_units"], 7)

    def test_host_withdrawal_survives_unmatched_reader(self):
        self.read(self.row)
        with self.assertRaises(ContractError):
            self.read(self.row, self.revoke, scope="other")
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row)
        self.assertIsNone(self.read(self.row, self.revoke)["cost_units"])

    def test_first_announcement_all_explicit_gaps_must_not_shrink(self):
        with self.assertRaises(ContractError):
            self.book.project([], pins=[None, None], now_utc=20, **request())
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row)
        self.assertIsNone(self.read(self.row, self.revoke)["cost_units"])

    def test_missing_read_clock_cannot_erase_verified_withdrawal(self):
        self.read(self.row)
        with self.assertRaises(ContractError):
            self.read(self.row, self.revoke, now=None)
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row)
        self.assertIsNone(self.read(self.row, self.revoke)["cost_units"])

    def test_storage_rejects_corruption_and_oversize_never_truncates(self):
        import sqlite3
        self.read(self.row)
        with self.assertRaises(ContractError):
            self.book.project([], pins=[billing.invoice_pin(self.row)]*257, now_utc=20, **request())
        self.restart()
        with self.assertRaises(ContractError):
            self.read(self.row)
        db = sqlite3.connect(self.path)
        try:
            db.execute("UPDATE billing SET pins=?", (b"",))
            db.commit()
        finally:
            db.close()
        with self.assertRaisesRegex(ContractError, "progress"):
            self.read()

    def test_parallel_old_read_cannot_pass_newer_revocation(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        self.read(self.row)
        entered, resume = Event(), Event()
        replay = billing._reconcile

        def pause(*args, **kwargs):
            entered.set()
            if not resume.wait(5):
                raise TimeoutError
            return replay(*args, **kwargs)
        with patch.object(billing, "_reconcile", pause), ThreadPoolExecutor(max_workers=2) as pool:
            fresh = pool.submit(self.read, self.row, self.revoke)
            self.assertTrue(entered.wait(5))
            stale = pool.submit(self.read, self.row)
            resume.set()
            self.assertIsNone(fresh.result(5)["cost_units"])
            with self.assertRaises(ContractError):
                stale.result(5)
