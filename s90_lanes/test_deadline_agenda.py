"""Deadline ordering under the existing one-shot local inbox contract."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.deadline_agenda import DeadlineAgenda
from s90_lanes.proactive import Principal, provision


class DeadlineTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "agenda.db"
        self.user = Principal("reader", "desk")
        self.generation = provision(self.path, self.user)
        self.now = 9
        self.stop = Event()
        self.agenda = self.open()

    def open(self):
        return DeadlineAgenda(self.path, self.generation, clock=lambda: self.now)

    def add(self, task, end, *, due=10, gate=None, more=()):
        return self.agenda.approve(self.user, task, body=task, condition_id=gate,
                                   triggers=(due, due, *more), expires_utc=end)

    def rows(self):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            return db.execute("SELECT task,delivered,coalesced FROM inbox ORDER BY rowid").fetchall()

    def drain(self, sample=None, limit=1, poll=30):
        self.now = 10

        def advance(seconds):
            self.assertGreater(seconds, 0)
            self.now += seconds
            self.assertLessEqual(self.now, 16, "scheduler failed to drain")
            return False

        with patch.object(self.stop, "wait", side_effect=advance):
            return self.agenda.run_pending(self.user, stop=self.stop, sample=sample, limit=limit,
                                           poll_seconds=poll)

    def test_older_long_window_cannot_consume_only_short_slot(self):
        self.add("a", 13, due=9, more=(10, 11, 11))
        self.add("b", 11)
        self.assertEqual(self.drain(), 2)
        self.assertEqual(self.rows(), [("b", 10, 1), ("a", 11, 3)])
        self.assertEqual(self.open().pending(self.user), ())
        self.assertEqual(self.open().tick(self.user), ())

    def test_equal_release_and_earlier_expiry_beats_identifier(self):
        self.add("a", 13)
        self.add("z", 11)
        self.assertEqual(self.drain(), 2)
        self.assertEqual(self.rows(), [("z", 10, 1), ("a", 11, 1)])

    def test_tick_uses_the_same_limit_and_rechecks_conditions(self):
        self.add("early", 13, due=9)
        self.add("urgent", 11, gate="yes")
        self.add("absent", 11, gate="no")
        self.now = 10
        receipts = self.agenda.tick(self.user, limit=1, satisfied=("yes",))
        self.assertEqual([r.task for r in receipts], ["urgent"])
        self.assertEqual(self.open().pending(self.user), ("early", "absent"))
        self.now = 11
        self.assertEqual(self.open().inspect(self.user, "absent").state, "expired")
        self.assertEqual([r.task for r in self.open().tick(self.user)], ["early"])

    def test_ties_use_release_then_task_and_overload_does_not_expand_limit(self):
        for name, due in (("c", 10), ("b", 9), ("a", 10)):
            self.add(name, 11, due=due)
        self.assertEqual(self.drain(limit=2), 2)
        self.assertEqual(self.rows(), [("b", 10, 1), ("a", 10, 1)])
        self.assertEqual(self.open().inspect(self.user, "c").state, "expired")

    def test_earlier_deadline_never_overrides_future_trigger(self):
        self.add("today", 16)
        self.add("later", 12, due=11)
        self.assertEqual(self.drain(), 2)
        self.assertEqual(self.rows(), [("today", 10, 1), ("later", 11, 1)])

    def test_condition_cannot_be_saved_for_a_displaced_task(self):
        self.add("urgent", 11)
        self.add("other", 12, gate="free")
        seen = []

        def sample(batch):
            seen.append(batch.observed_utc)
            return batch.result(("other",) if self.now == 10 else (), expires_utc=13)

        self.assertEqual(self.drain(sample), 1)
        self.assertEqual(seen, [10, 11])
        self.assertEqual(self.rows(), [("urgent", 10, 1)])
        self.assertEqual(self.open().inspect(self.user, "other").state, "expired")

    def test_completed_revoked_unsampled_and_stale_never_outrank_valid(self):
        for name in ("completed", "revoked", "absent", "old"):
            self.add(name, 12, gate="free")
        self.add("plain", 15)

        def sample(batch):
            self.open().stop(self.user, "completed", reason="completed")
            self.open().stop(self.user, "revoked", reason="revoked")
            self.add("new", 12, gate="free")
            self.now = 11
            return batch.result(("completed", "revoked", "old"), expires_utc=11)

        self.assertEqual(self.drain(sample), 1)
        self.assertEqual(self.rows(), [("plain", 11, 1)])
        for name in ("completed", "revoked", "absent", "old", "new"):
            state = name if name in ("completed", "revoked") else "expired"
            self.assertEqual(self.open().inspect(self.user, name).state, state)

    def test_different_owner_and_stop_during_sample_leave_inbox_empty(self):
        self.add("gate", 11, gate="free")
        with self.assertRaisesRegex(ValueError, "wrong owner"):
            self.open().tick(Principal("reader", "elsewhere"), satisfied=("free",))

        def sample(batch):
            self.stop.set()
            return batch.result(("gate",), expires_utc=11)

        self.assertEqual(self.drain(sample), 0)
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.open().pending(self.user), ("gate",))

    def test_failure_on_second_receipt_rolls_back_both_then_reopen_once(self):
        self.add("second", 14, due=9)
        self.add("first", 11)
        self.now = 10
        original = self.agenda._receipt

        def fail(db, task):
            if task == "second":
                raise RuntimeError("injected")
            return original(db, task)

        with patch.object(self.agenda, "_receipt", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                self.agenda.tick(self.user)
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.open().pending(self.user), ("second", "first"))
        self.assertEqual([r.task for r in self.open().tick(self.user)], ["first", "second"])
        self.assertEqual(self.add("first", 11).state, "delivered_local")
        self.assertEqual(self.open().tick(self.user), ())
        self.assertEqual(self.rows(), [("first", 10, 1), ("second", 10, 1)])

    def test_two_runners_revalidate_the_same_sampled_task(self):
        self.add("one", 11, gate="free")
        self.now = 10
        both = Barrier(2, timeout=5)

        def sample(batch):
            both.wait()
            return batch.result(("one",), expires_utc=11)

        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = [pool.submit(self.open().run_pending, self.user, stop=Event(), sample=sample)
                    for _ in range(2)]
            self.assertEqual(sorted(f.result(timeout=8) for f in runs), [0, 1])
        self.assertEqual(self.rows(), [("one", 10, 1)])

    def test_short_observation_must_not_be_traded_for_later_deadline(self):
        self.add("a", 13, due=9, gate="here")
        self.add("b", 12)
        self.add("c", 13, due=11)

        def sample(batch):
            return batch.result(("a",) if self.now == 10 else (), expires_utc=self.now + 1)

        self.assertEqual(self.drain(sample), 3)
        self.assertEqual(self.rows(), [("a", 10, 1), ("b", 11, 1), ("c", 12, 1)])

    def test_later_positive_must_not_be_delayed_by_a_displaced_older_job(self):
        self.add("a", 14, due=9)
        self.add("b", 15, gate="here")
        self.add("c", 13)

        def sample(batch):
            return batch.result(("b",) if self.now == 11 else (), expires_utc=self.now + 1)

        self.assertEqual(self.drain(sample), 3)
        self.assertEqual(self.rows(), [("a", 10, 1), ("b", 11, 1), ("c", 12, 1)])
