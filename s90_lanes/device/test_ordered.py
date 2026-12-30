"""Interrupted and replayed paired reservations, with no real device."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from .recorded import ReceiptJournal, Summary
from .ordered import OrderedJournal
from . import test_reserved as fixtures
from .test_device import ALL, PANEL


class OrderedTests(unittest.TestCase):
    prepare = fixtures.HostReservedTests.prepare
    backup = fixtures.HostReservedTests.backup

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.book = OrderedJournal.create(self.root / "local.db", device=11,
                                          host_path=self.root / "host.db")

    def complete(self):
        sim, lease, approval = self.prepare()
        ticket = sim.simulate(lease, approval)
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        self.assertEqual(sim.verify(lease, ticket, after).status, "complete")

    def deny(self, owner):
        sim, lease, approval = self.prepare(owner=owner)
        with self.assertRaisesRegex(ValueError, "operation already reserved"):
            sim.simulate(lease, approval)
        self.assertEqual(sim.status["simulated_attempts"], 0)
        self.assertEqual(sim.status["state"], "stopped")

    def test_rejected_retry_must_not_repair_or_rebind_host(self):
        old = self.backup(self.book.host_path, "old")
        self.complete()
        for owner in (17, 71):
            with self.subTest(owner=owner):
                self.backup(old, "rewind").replace(self.book.host_path)
                with self.assertRaisesRegex(ValueError, "inconsistent host reservation"):
                    self.book.read(17, 8)
                self.deny(owner)
                self.assertIsNone(self.book._host.read(owner, 8))
                with self.assertRaisesRegex(ValueError, "inconsistent host reservation"):
                    self.book.read(17, 8)
                self.assertIsNone(self.book.read(71, 8))
                self.assertEqual(ReceiptJournal.read(self.book, 17, 8), Summary("complete", True, 1))

    def test_broken_local_insertion_cannot_burn_host_number(self):
        with closing(sqlite3.connect(self.book.path)) as db, db:
            db.execute("""CREATE TRIGGER lost AFTER INSERT ON attempts BEGIN
                          DELETE FROM attempts WHERE operation=NEW.operation; END""")
        sim, lease, approval = self.prepare()
        with self.assertRaisesRegex(ValueError, "invalid reservation"):
            sim.simulate(lease, approval)
        self.assertEqual(sim.status["simulated_attempts"], 0)
        self.assertIsNone(self.book._host.read(17, 8))
        self.assertIsNone(ReceiptJournal.read(self.book, 17, 8))

    def test_host_conflict_rolls_back_staged_local(self):
        self.book._host._reserve(71, 8)
        for owner in (17, 71):
            self.deny(owner)
            self.assertIsNone(ReceiptJournal.read(self.book, owner, 8))
        self.assertEqual(self.book.read(71, 8), Summary("unknown", False, None))
        self.assertIsNone(self.book.read(17, 8))

    def test_disappearing_host_stops_without_local_claim(self):
        saved = self.book.host_path.rename(self.root / "offline")
        sim, lease, approval = self.prepare()
        with self.assertRaises(sqlite3.OperationalError):
            sim.simulate(lease, approval)
        self.assertEqual(sim.status["state"], "stopped")
        self.assertIsNone(ReceiptJournal.read(self.book, 17, 8))
        saved.replace(self.book.host_path)
        self.complete()

    def test_host_lost_before_settlement_stays_inconsistent(self):
        empty = self.backup(self.book.host_path, "old")
        sim, lease, approval = self.prepare()
        ticket = sim.simulate(lease, approval)
        empty.replace(self.book.host_path)
        with self.assertRaisesRegex(ValueError, "missing host reservation"):
            sim.verify(lease, ticket, None)
        self.assertEqual(sim.status["state"], "stopped")
        self.deny(17)
        self.assertEqual(ReceiptJournal.read(self.book, 17, 8), Summary("unknown", False, None))
        with self.assertRaisesRegex(ValueError, "inconsistent host reservation"):
            self.book.read(17, 8)

    def test_changed_host_owner_between_attempt_and_verification(self):
        empty = self.backup(self.book.host_path, "before")
        sim, lease, approval = self.prepare()
        ticket = sim.simulate(lease, approval)
        empty.replace(self.book.host_path)
        self.book._host._reserve(71, 8)
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        with self.assertRaisesRegex(ValueError, "missing host reservation"):
            sim.verify(lease, ticket, after)
        self.assertEqual(sim.status["state"], "stopped")
        self.assertEqual(ReceiptJournal.read(self.book, 17, 8), Summary("unknown", False, None))
        with self.assertRaisesRegex(ValueError, "inconsistent host reservation"):
            self.book.read(17, 8)
        self.assertIsNone(self.book.read(71, 8))

    def test_already_settled_foreign_local_is_not_my_pending_step(self):
        empty = self.backup(self.book.host_path, "before")
        self.complete()
        empty.replace(self.book.host_path)
        self.book._host._reserve(71, 8)
        self.deny(71)
        self.assertIsNone(self.book.read(71, 8))
        with self.assertRaisesRegex(ValueError, "inconsistent host reservation"):
            self.book.read(17, 8)
        self.assertEqual(ReceiptJournal.read(self.book, 17, 8), Summary("complete", True, 1))
