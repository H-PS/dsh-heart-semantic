"""Receipts and completed reminders must outlive the replaceable pending file."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase

from s90_lanes.proactive import LocalAgenda, Principal


class SettlementTests(TestCase):
    def setUp(self):
        from s90_lanes.settled_agenda import SettledAgenda, provision_settled
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data, self.host = self.root / "data", self.root / "host"
        self.data.mkdir()
        self.host.mkdir()
        self.owner = Principal("fixture", "private")
        self.now = 10
        self.generation = provision_settled(self.data, self.host, self.owner)
        self.open = lambda: SettledAgenda(self.data, self.host, self.generation, clock=lambda: self.now)
        self.queue, self.book = self.data / "pending.db", self.host / "settled.db"

    def approve(self, task="first", **changes):
        fields = dict(body="提醒🎈" + task, triggers=(10, 11, 11, 13), expires_utc=15)
        return self.open().approve(self.owner, task, **(fields | changes))

    def inbox(self):
        with closing(sqlite3.connect(self.book.as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute("SELECT task,delivered,coalesced FROM inbox ORDER BY rowid").fetchall()

    def test_restored_pending_cannot_reopen_any_settlement(self):
        for task in ("completed", "revoked", "delivered", "plain"):
            self.approve(task)
        original = self.queue.read_bytes()
        ended = [self.open().stop(self.owner, task, reason=task) for task in ("completed", "revoked")]
        sent, = self.open().tick(self.owner, limit=1)
        self.assertEqual(sent.task, "delivered")
        for stamp in (11, 12):
            self.now = stamp
            self.queue.write_bytes(original)
            effects = self.open().tick(self.owner)
            self.assertEqual([r.task for r in effects], ["plain"] if stamp == 11 else [])
            self.assertEqual(self.open().pending(self.owner), ())
            for receipt in [*ended, sent]:
                self.assertEqual(self.approve(receipt.task), receipt)
            self.assertEqual(self.open().read(self.owner, "delivered").receipt, sent)
            self.assertEqual(self.inbox(), [("delivered", 10, 1), ("plain", 11, 2)])

    def test_missing_active_intent_freezes_then_resumes(self):
        self.approve()
        old = self.queue.read_bytes()
        self.approve("plain")
        current = self.queue.read_bytes()
        self.queue.write_bytes(old)
        with self.assertRaisesRegex(ValueError, "pending mismatch"):
            self.open().tick(self.owner)
        self.assertEqual(self.queue.read_bytes(), old)
        self.assertEqual(self.inbox(), [])
        self.queue.write_bytes(current)
        self.assertEqual(len(self.open().tick(self.owner)), 2)

    def test_stop_before_approval_survives_empty_restore(self):
        old = self.queue.read_bytes()
        first = self.open().stop(self.owner, "first", reason="revoked")
        self.queue.write_bytes(old)
        with self.assertRaisesRegex(ValueError, "task stopped"):
            self.approve()
        self.assertEqual(self.open().stop(self.owner, "first", reason="completed"), first)
        self.assertEqual(self.open().inspect(self.owner, "first"), first)
        self.assertFalse(self.open().tick(self.owner))

    def test_expiry_on_rejected_update_and_clock_rewind(self):
        self.approve()
        old = self.queue.read_bytes()
        self.now = 15
        with self.assertRaisesRegex(ValueError, "conflicting"):
            self.approve(body="different")
        self.queue.write_bytes(old)
        self.now = 14
        with self.assertRaisesRegex(ValueError, "clock regression"):
            self.open().tick(self.owner)
        self.now = 16
        r = self.open().inspect(self.owner, "first")
        self.assertEqual((r.state, r.settled_utc), ("expired", 15))
        self.assertEqual(self.approve(), r)
        self.assertEqual(self.inbox(), [])

    def test_stale_pending_must_match_every_field_of_original_approval(self):
        self.approve(condition_id="free")
        old = self.queue.read_bytes()
        done = self.open().stop(self.owner, "first", reason="completed")
        for column, value in (("body", "other"), ("condition_id", None), ("condition_id", "other"),
                              ("triggers", "[10]"), ("due", 9), ("expires", 18), ("task", "other")):
            with self.subTest(column=column):
                self.queue.write_bytes(old)
                with closing(sqlite3.connect(self.queue)) as db:
                    db.execute(f"UPDATE pending SET {column}=?", (value,))
                    db.commit()
                with self.assertRaisesRegex(ValueError, "pending mismatch"):
                    self.open().tick(self.owner, satisfied=("free",))
        self.queue.write_bytes(old)
        self.assertEqual(self.open().inspect(self.owner, "first"), done)
        self.assertEqual(self.inbox(), [])

    def test_stale_approval_must_not_replace_still_active_intent(self):
        self.approve(condition_id="free")
        old = self.queue.read_bytes()
        with closing(sqlite3.connect(self.queue)) as db:
            db.execute("UPDATE pending SET condition_id=NULL")
            db.commit()
        with self.assertRaisesRegex(ValueError, "pending mismatch"):
            self.open().tick(self.owner)
        self.queue.write_bytes(old)
        self.assertFalse(self.open().tick(self.owner))
        self.assertEqual(self.inbox(), [])
        self.assertEqual(len(self.open().tick(self.owner, satisfied=("free",))), 1)

    def test_restore_during_sampling_still_observes_completion(self):
        self.approve(condition_id="free")
        self.approve("other", condition_id="free")
        old = self.queue.read_bytes()
        calls = []

        def sample(batch):
            calls.append(batch.tasks)
            self.assertNotIn("提醒", repr(batch))
            self.open().stop(self.owner, "first", reason="completed")
            self.queue.write_bytes(old)
            return batch.result(("first", "other"), expires_utc=11)

        self.assertEqual(self.open().run_pending(self.owner, stop=Event(), sample=sample), 1)
        self.assertEqual(calls, [(("first", "free"), ("other", "free"))])
        self.assertEqual(self.inbox(), [("other", 10, 1)])
        self.assertEqual(self.open().inspect(self.owner, "first").state, "completed")

    def test_wrong_binding_and_legacy_open_cannot_change_state(self):
        from s90_lanes.settled_agenda import SettledAgenda, provision_settled
        self.approve()
        for path in (self.queue, self.book):
            with self.assertRaises(ValueError):
                LocalAgenda(path, self.generation).tick(self.owner)
        self.assertRaises(FileExistsError, provision_settled, self.data, self.host, self.owner)
        for who in (None, replace(self.owner, actor="other"), replace(self.owner, space="other")):
            with self.assertRaises(ValueError):
                self.open().tick(who)
        other = self.root / "other"
        other.mkdir()
        second = self.root / "second"
        second.mkdir()
        gen = provision_settled(other, second, self.owner)
        for data, host, generation in ((other, self.host, self.generation), (self.data, second, gen),
                                       (self.data, self.host, gen)):
            with self.assertRaisesRegex(ValueError, "wrong owner or store"):
                SettledAgenda(data, host, generation).tick(self.owner)
        self.assertEqual(self.open().pending(self.owner), ("first",))
        self.assertEqual(self.inbox(), [])

    def test_repair_precedes_concurrent_consumers(self):
        self.approve()
        self.approve("plain")
        old = self.queue.read_bytes()
        self.open().stop(self.owner, "first", reason="completed")
        self.queue.write_bytes(old)
        with ThreadPoolExecutor(4) as pool:
            runs = list(pool.map(lambda _: self.open().tick(self.owner), range(8)))
        self.assertEqual([r.task for group in runs for r in group], ["plain"])
        self.assertEqual(self.inbox(), [("plain", 10, 1)])

    def test_revoke_during_gap_survives_queue_catchup(self):
        self.approve()
        old = self.queue.read_bytes()
        self.approve("plain")
        current = self.queue.read_bytes()
        self.queue.write_bytes(old)
        with self.assertRaisesRegex(ValueError, "pending mismatch"):
            self.open().stop(self.owner, "first", reason="revoked")
        self.queue.write_bytes(current)
        self.now = 11
        self.assertEqual([r.task for r in self.open().tick(self.owner)], ["plain"])
        r = self.open().inspect(self.owner, "first")
        self.assertEqual((r.state, r.settled_utc), ("revoked", 10))
        self.assertEqual(self.inbox(), [("plain", 11, 2)])

    def test_completion_with_no_queue_preserves_original_time_and_expiry(self):
        self.approve()
        self.approve("other")
        current = self.queue.read_bytes()
        self.queue.unlink()
        for stamp, task, reason in ((11, "first", "completed"), (12, "first", "revoked"),
                                    (15, "other", "completed")):
            self.now = stamp
            with self.assertRaisesRegex(ValueError, "missing pending"):
                self.open().stop(self.owner, task, reason=reason)
            self.assertFalse(self.queue.exists())
        self.queue.write_bytes(current)
        self.now = 16
        for task, state, stamp in (("first", "completed", 11), ("other", "expired", 15)):
            r = self.open().inspect(self.owner, task)
            self.assertEqual((r.state, r.settled_utc), (state, stamp))
        self.assertFalse(self.open().tick(self.owner))
        self.assertEqual(self.inbox(), [])

    def test_foreign_or_invalid_stop_cannot_latch_across_gap(self):
        self.approve()
        current = self.queue.read_bytes()
        self.queue.unlink()
        for who, reason in ((replace(self.owner, actor="other"), "completed"),
                            (self.owner, "other"), (self.owner, True)):
            with self.assertRaises(ValueError):
                self.open().stop(who, "first", reason=reason)
        self.now = 9
        with self.assertRaises(ValueError):
            self.open().stop(self.owner, "first", reason="revoked")
        self.queue.write_bytes(current)
        self.now = 10
        self.assertEqual(len(self.open().tick(self.owner)), 1)

    def test_rejected_restore_preserves_verified_clock_without_delivery(self):
        self.approve()
        old = self.queue.read_bytes()
        self.approve("plain")
        full = self.queue.read_bytes()
        self.queue.write_bytes(old)
        self.now = 15
        with self.assertRaisesRegex(ValueError, "pending mismatch"):
            self.open().read(self.owner, "plain")
        self.queue.write_bytes(full)
        self.now = 14
        with self.assertRaisesRegex(ValueError, "clock regression"):
            self.open().tick(self.owner)
        self.assertEqual(self.inbox(), [])
        self.now = 15
        self.assertFalse(self.open().pending(self.owner))

    def test_bad_storage_preserves_clock_but_wrong_owner_never_advances_it(self):
        self.approve()
        full = self.queue.read_bytes()
        for stamp, content in enumerate((None, b"not a database"), 11):
            with self.subTest(stamp=stamp):
                if content is None:
                    self.queue.unlink()
                else:
                    self.queue.write_bytes(content)
                self.now = 20
                with self.assertRaisesRegex(ValueError, "wrong owner"):
                    self.open().tick(replace(self.owner, space="other"))
                self.now = stamp
                with self.assertRaises((ValueError, sqlite3.DatabaseError)):
                    self.open().pending(self.owner)
                self.queue.write_bytes(full)
                self.now = stamp-1
                with self.assertRaisesRegex(ValueError, "clock regression"):
                    self.open().pending(self.owner)
                self.now = stamp
                self.assertEqual(self.open().pending(self.owner), ("first",))
        self.assertEqual(len(self.open().tick(self.owner)), 1)

    def test_failed_recovery_never_partially_deletes_closed_rows(self):
        self.approve()
        old = self.queue.read_bytes()
        self.open().stop(self.owner, "first", reason="completed")
        self.approve("plain")
        full = self.queue.read_bytes()
        self.queue.write_bytes(old)
        self.now = 11
        with self.assertRaisesRegex(ValueError, "pending mismatch"):
            self.open().pending(self.owner)
        with closing(sqlite3.connect(self.queue)) as db:
            self.assertEqual(db.execute("SELECT task FROM pending").fetchall(), [("first",)])
        self.queue.write_bytes(full)
        self.now = 10
        with self.assertRaisesRegex(ValueError, "clock regression"):
            self.open().tick(self.owner)
        self.now = 11
        self.assertEqual([r.task for r in self.open().tick(self.owner)], ["plain"])

    def test_foreign_pair_cannot_stop_a_task_or_raise_another_clock(self):
        from s90_lanes.settled_agenda import SettledAgenda, provision_settled
        self.approve()
        other, second = self.root / "other", self.root / "second"
        other.mkdir()
        second.mkdir()
        provision_settled(other, second, self.owner)
        wrong = SettledAgenda(other, self.host, self.generation, clock=lambda: 20)
        with self.assertRaisesRegex(ValueError, "wrong owner or store"):
            wrong.stop(self.owner, "first", reason="completed")
        self.assertEqual(self.open().pending(self.owner), ("first",))
        self.assertEqual(len(self.open().tick(self.owner)), 1)

    def test_disappeared_pending_directory_does_not_lose_a_verified_stop(self):
        self.approve()
        old = self.root / "backup"
        self.data.rename(old)
        try:
            with self.assertRaisesRegex(ValueError, "missing pending"):
                self.open().stop(self.owner, "first", reason="completed")
        finally:
            old.rename(self.data)
        self.assertFalse(self.open().tick(self.owner))
        self.assertEqual(self.open().inspect(self.owner, "first").state, "completed")

    def test_exit_after_stop_registration_before_reconciliation(self):
        self.approve()
        self.approve("plain")
        child = os.fork()
        if child == 0:
            try:
                agenda = self.open()
                agenda.inspect = lambda *args: os._exit(61)
                agenda.stop(self.owner, "first", reason="revoked")
            finally:
                os._exit(99)
        self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), 61)
        self.assertEqual([r.task for r in self.open().tick(self.owner)], ["plain"])
        self.assertEqual(self.open().inspect(self.owner, "first").state, "revoked")

    def test_exit_around_inbox_commit_and_old_pending_replay(self):
        self.approve()
        original = self.queue.read_bytes()
        for code in (62, 63):
            child = os.fork()
            if child == 0:
                try:
                    agenda = self.open()
                    if code == 62:
                        agenda._receipt = lambda *args: os._exit(62)
                    agenda.tick(self.owner)
                    os._exit(63)
                finally:
                    os._exit(99)
            self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), code)
            if code == 62:
                self.assertEqual(self.open().pending(self.owner), ("first",))
                self.assertEqual(self.inbox(), [])
        self.queue.write_bytes(original)
        self.assertEqual(self.open().tick(self.owner), ())
        self.assertEqual(self.inbox(), [("first", 10, 1)])
        self.assertEqual(self.open().read(self.owner, "first").body, "提醒🎈first")
