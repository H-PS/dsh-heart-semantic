"""Local simulated attempts only. No device, network or live operator."""
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
import tempfile
import unittest

from .recorded import ReceiptJournal, RecordedSimulator
from .test_device import ALL, PANEL


class Recorded(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "receipts.db"
        self.book = ReceiptJournal.create(self.path, device=11)

    def prepared(self, operation=8, *, owner=17, goal=None):
        sim = RecordedSimulator(replace(self.book))
        sim.connect(PANEL)
        lease = sim.grant(owner, ALL, ttl=20, simulate=True)
        plan = sim.preview(lease, goal or dict(power=True))
        before = sim.sample(lease, PANEL, ALL, dict(power=False, level=2))
        approval = sim.confirm(lease, plan, before, operation=operation)
        return sim, lease, approval

    def test_restart_does_not_repeat_unresolved_attempt(self):
        sim, lease, approval = self.prepared()
        sim.simulate(lease, approval)
        sim.disconnect()
        history = self.book.read(17, 8)
        self.assertEqual((history.status, history.settled, history.proven_steps),
                         ("unknown", False, None))
        retry, new_lease, fresh = self.prepared()
        with self.assertRaises(ValueError):
            retry.simulate(new_lease, fresh)
        self.assertEqual(retry.status["simulated_attempts"], 0)

    def test_first_verdict_survives_without_transferring_authority(self):
        sim, lease, approval = self.prepared()
        ticket = sim.simulate(lease, approval)
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        result = sim.verify(lease, ticket, after)
        self.assertIs(sim.verify(lease, ticket, None), result)
        sim.takeover()
        history = replace(self.book).read(17, 8)
        self.assertEqual((history.status, history.settled, history.proven_steps),
                         ("complete", True, 1))
        fresh, current, new = self.prepared(9)
        with self.assertRaises(ValueError):
            fresh.verify(current, ticket, None)
        with self.assertRaises(ValueError):
            fresh.simulate(current, approval)
        self.assertIsNone(self.book.read(17, 9))
        self.assertEqual(fresh.simulate(current, new).number, 1)

    def test_same_operation_different_plan_or_actor_never_replays(self):
        sim, lease, approval = self.prepared()
        ticket = sim.simulate(lease, approval)
        sim.verify(lease, ticket, None)
        for actor, goal in ((17, dict(level=3)), (21, dict(power=True))):
            with self.subTest(actor=actor):
                other, current, fresh = self.prepared(owner=actor, goal=goal)
                with self.assertRaises(ValueError):
                    other.simulate(current, fresh)
                self.assertEqual(other.status["simulated_attempts"], 0)
        self.assertIsNone(self.book.read(21, 8))

    def test_bad_confirmation_does_not_consume_operation(self):
        sim, lease, approval = self.prepared()
        with self.assertRaises(ValueError):
            sim.simulate(lease, replace(approval))
        self.assertIsNone(self.book.read(17, 8))
        ticket = sim.simulate(lease, approval)
        sim.advance(3)
        unknown = sim.verify(lease, ticket, None)
        self.assertEqual(unknown.status, "unknown")
        self.assertTrue(self.book.read(17, 8).settled)

    def test_completed_retry_keeps_first_outcome(self):
        sim, lease, approval = self.prepared()
        ticket = sim.simulate(lease, approval)
        sim.sample(lease, PANEL, ALL, dict(power=True, level=3))
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        self.assertEqual(sim.verify(lease, ticket, after).status, "partial")
        retry, current, new = self.prepared()
        with self.assertRaises(ValueError):
            retry.simulate(current, new)
        self.assertEqual(self.book.read(17, 8).status, "partial")

    def test_missing_evidence_and_invalid_frame_have_distinct_lifetimes(self):
        sim, lease, approval = self.prepared()
        ticket = sim.simulate(lease, approval)
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        with self.assertRaises(ValueError):
            sim.verify(lease, ticket, replace(after))
        self.assertFalse(self.book.read(17, 8).settled)
        sim.verify(lease, ticket, None)
        self.assertEqual(sim.verify(lease, ticket, after).status, "unknown")
        self.assertTrue(self.book.read(17, 8).settled)
        self.assertEqual(self.book.read(17, 8).status, "unknown")

    def test_prefix_cannot_settle_another_operation(self):
        sim, lease, approval = self.prepared(goal=dict(power=True, level=3))
        first = sim.simulate(lease, approval)
        mid = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        progress = sim.verify(lease, first, mid)
        new = sim.confirm(lease, sim.current_plan(lease), mid, operation=9)
        second = sim.simulate(lease, new)
        self.assertIs(progress, sim.verify(lease, first, None))
        self.assertFalse(self.book.read(17, 9).settled)
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=3))
        sim.verify(lease, second, after)
        self.assertEqual((self.book.read(17, 8).status, self.book.read(17, 8).proven_steps),
                         ("progress", 1))
        self.assertEqual((self.book.read(17, 9).status, self.book.read(17, 9).proven_steps),
                         ("complete", 2))

    def test_strict_ids(self):
        for invalid in (False, True, -1, 2**63, 8.0, "8", None):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    self.prepared(invalid)
                with self.assertRaises(ValueError):
                    self.book.read(invalid, 8)
        sim, lease, approval = self.prepared(2**63 - 1)
        sim.simulate(lease, approval)
        self.assertIsNotNone(self.book.read(17, 2**63 - 1))

    def test_missing_book_does_not_recreate_or_revive_confirmation(self):
        sim, lease, approval = self.prepared()
        saved = self.path.rename(self.path.with_suffix(".saved"))
        with self.assertRaises(sqlite3.OperationalError):
            sim.simulate(lease, approval)
        self.assertFalse(self.path.exists())
        saved.rename(self.path)
        with self.assertRaises(ValueError):
            sim.simulate(lease, approval)
        self.assertIsNone(self.book.read(17, 8))

    def test_wrong_generation_cannot_reserve(self):
        sim, lease, approval = self.prepared()
        self.path.rename(self.path.with_suffix(".saved"))
        other = ReceiptJournal.create(self.path, device=11)
        with self.assertRaises(ValueError):
            sim.simulate(lease, approval)
        self.assertIsNone(other.read(17, 8))
        self.assertEqual(sim.status["state"], "stopped")

    def test_create_does_not_follow_dangling_link_or_overwrite(self):
        link = self.path.with_suffix(".link")
        target = self.path.with_suffix(".absent")
        link.symlink_to(target)
        for path in (self.path, link):
            with self.assertRaises(FileExistsError):
                ReceiptJournal.create(path, device=11)
        self.assertFalse(target.exists())

    def test_creation_reserves_the_entire_sqlite_filename_family(self):
        for suffix in ("-journal", "-wal", "-shm"):
            for kind in ("file", "dangling", "directory"):
                with self.subTest(suffix=suffix, kind=kind):
                    base = self.path.with_name(kind + suffix + ".db")
                    adjacent = base.with_name(base.name + suffix)
                    if kind == "file":
                        adjacent.write_bytes(b"unrelated record")
                    elif kind == "dangling":
                        adjacent.symlink_to("absent")
                    else:
                        adjacent.mkdir()
                    with self.assertRaises(FileExistsError):
                        ReceiptJournal.create(base, device=11)
                    self.assertFalse(base.exists())
                    if kind == "file":
                        self.assertEqual(adjacent.read_bytes(), b"unrelated record")
                    elif kind == "dangling":
                        self.assertTrue(adjacent.is_symlink())
                        self.assertFalse(adjacent.exists())
                    else:
                        self.assertTrue(adjacent.is_dir())

    def test_journal_cannot_itself_use_another_books_sidecar_name(self):
        for suffix in ("-wal", "-shm", "-journal"):
            with self.subTest(suffix=suffix):
                sidecar = self.path.with_name(self.path.name + suffix)
                with self.assertRaises(ValueError):
                    ReceiptJournal.create(sidecar, device=11)
                self.assertFalse(sidecar.exists())

    def test_uncommitted_verdict_cannot_be_replayed_as_success(self):
        sim, lease, approval = self.prepared()
        ticket = sim.simulate(lease, approval)
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TRIGGER lose BEFORE UPDATE ON attempts BEGIN SELECT RAISE(IGNORE); END")
        with self.assertRaises(ValueError):
            sim.verify(lease, ticket, after)
        self.assertEqual(sim.status["state"], "stopped")
        with self.assertRaises(ValueError):
            sim.verify(lease, ticket, None)
        self.assertFalse(self.book.read(17, 8).settled)

    def test_contradictory_success_is_not_history(self):
        sim, lease, approval = self.prepared()
        sim.simulate(lease, approval)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA ignore_check_constraints = ON")
            db.execute("UPDATE attempts SET status='complete', proven=0")
        with self.assertRaises(ValueError):
            self.book.read(17, 8)

    def test_reservation_needs_a_row_not_just_a_count(self):
        sim, lease, approval = self.prepared()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TRIGGER lose AFTER INSERT ON attempts
                          BEGIN DELETE FROM attempts WHERE operation=new.operation; END""")
        with self.assertRaises(ValueError):
            sim.simulate(lease, approval)
        self.assertEqual(sim.status["simulated_attempts"], 0)

    def test_settlement_must_read_back_actual_row(self):
        sim, lease, approval = self.prepared()
        ticket = sim.simulate(lease, approval)
        after = sim.sample(lease, PANEL, ALL, dict(power=True, level=2))
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TRIGGER lose AFTER UPDATE ON attempts
                          BEGIN UPDATE attempts SET status='unknown',proven=0
                          WHERE operation=new.operation; END""")
        with self.assertRaises(ValueError):
            sim.verify(lease, ticket, after)
        self.assertFalse(self.book.read(17, 8).settled)
        self.assertEqual(sim.status["state"], "stopped")
