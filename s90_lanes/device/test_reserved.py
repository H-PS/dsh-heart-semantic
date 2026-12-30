"""Single-sided restore controls with an independent, trusted simulation host."""
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from .recorded import RecordedSimulator, Summary
from .reserved import HostReservedJournal
from .test_device import ALL, PANEL


class HostReservedTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.book = HostReservedJournal.create(self.root / "local.db", device=11,
                                               host_path=self.root / "host.db")

    def prepare(self, operation=8, owner=17):
        sim = RecordedSimulator(replace(self.book))
        sim.connect(PANEL)
        lease = sim.grant(owner, ALL, ttl=20, simulate=True)
        plan = sim.preview(lease, dict(power=True))
        before = sim.sample(lease, PANEL, ALL, dict(power=False, level=2))
        approval = sim.confirm(lease, plan, before, operation=operation)
        return sim, lease, approval

    def backup(self, path, name):
        copy = self.root / name
        with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(copy)) as dest:
            source.backup(dest)
        return copy

    def test_local_rollback_loses_proof_not_reservation(self):
        empty = self.backup(self.book.path, "empty")
        sim, lease, approval = self.prepare()
        attempt = sim.simulate(lease, approval)
        pending = self.backup(self.book.path, "pending")
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        self.assertEqual(sim.verify(lease, attempt, after).status, "complete")
        self.assertEqual(self.book.read(17, 8), Summary("complete", True, 1))
        for snapshot in (pending, empty):
            with self.subTest(snapshot=snapshot.name):
                snapshot.replace(self.book.path)
                self.assertEqual(self.book.read(17, 8), Summary("unknown", False, None))
                self.assertIsNone(self.book.read(71, 8))
                for owner in (17, 71):
                    retry, grant, token = self.prepare(owner=owner)
                    with self.assertRaisesRegex(ValueError, "operation already reserved"):
                        retry.simulate(grant, token)
                    self.assertEqual(retry.status["simulated_attempts"], 0)
                    self.assertEqual(retry.status["state"], "stopped")
        fresh, grant, approval = self.prepare(operation=9)
        self.assertEqual(fresh.simulate(grant, approval).number, 1)

    def test_cut_after_host_commit_burns_number_without_claiming_attempt(self):
        sim, lease, approval = self.prepare()
        saved = self.book.path.rename(self.root / "offline")
        with self.assertRaises(sqlite3.OperationalError):
            sim.simulate(lease, approval)
        saved.rename(self.book.path)
        self.assertEqual(sim.status["simulated_attempts"], 0)
        self.assertEqual(self.book.read(17, 8), Summary("unknown", False, None))
        retry, grant, new = self.prepare()
        with self.assertRaisesRegex(ValueError, "operation already reserved"):
            retry.simulate(grant, new)

    def test_interrupt_and_restore_cannot_reissue(self):
        empty = self.backup(self.book.path, "empty")
        sim, grant, approval = self.prepare()
        self.assertEqual(sim.simulate(grant, approval).number, 1)
        empty.replace(self.book.path)
        retry, grant, new = self.prepare()
        with self.assertRaisesRegex(ValueError, "operation already reserved"):
            retry.simulate(grant, new)
        self.assertEqual(retry.status["simulated_attempts"], 0)

    def test_host_result_cannot_substitute_for_missing_local_evidence(self):
        sim, lease, approval = self.prepare()
        sim.simulate(lease, approval)
        with closing(sqlite3.connect(self.book.host_path)) as db, db:
            db.execute("UPDATE attempts SET status='complete', proven=1 WHERE operation=8")
        with self.assertRaises(ValueError):
            self.book.read(17, 8)
        self.assertIsNone(self.book.read(71, 8))

    def test_wrong_or_absent_host_prevents_issue(self):
        other = HostReservedJournal.create(self.root / "other.db", device=11,
                                           host_path=self.root / "foreign.db")
        original = self.book
        for host_path, failure in ((other.host_path, ValueError), (original.path, ValueError),
                                   (self.root / "missing", sqlite3.OperationalError)):
            with self.subTest(host_path=host_path.name):
                self.book = replace(original, host_path=host_path)
                sim, lease, approval = self.prepare()
                with self.assertRaises(failure):
                    sim.simulate(lease, approval)
                self.assertEqual(sim.status["simulated_attempts"], 0)
                self.assertIsNone(original.read(17, 8))
                self.assertIsNone(other.read(17, 8))
        self.assertFalse((self.root / "missing").exists())

    def test_host_loss_during_attempt_cannot_settle(self):
        empty = self.backup(self.book.host_path, "stale-host")
        sim, lease, approval = self.prepare()
        ticket = sim.simulate(lease, approval)
        empty.replace(self.book.host_path)
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        with self.assertRaises(ValueError):
            sim.verify(lease, ticket, after)
        self.assertEqual(sim.status["state"], "stopped")
        with self.assertRaises(ValueError):
            self.book.read(17, 8)
        retry, grant, new = self.prepare()
        with self.assertRaisesRegex(ValueError, "operation already reserved"):
            retry.simulate(grant, new)
        self.assertEqual(retry.status["simulated_attempts"], 0)
