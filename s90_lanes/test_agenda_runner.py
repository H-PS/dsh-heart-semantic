"""Bounded local scheduler checks. No sender, production clock or host callbacks."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.proactive import LocalAgenda, Principal, provision


class AgendaRunnerTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "scheduler.db"
        self.owner = Principal("reader", "private")
        self.generation = provision(self.path, self.owner)
        self.now = 10
        self.agenda = self.open()
        self.stop = Event()

    def open(self):
        return LocalAgenda(self.path, self.generation, clock=lambda: self.now)

    def add(self, task, condition="free", *, due=10, end=15):
        return self.open().approve(self.owner, task, body="private text", triggers=(due, due),
                                   condition_id=condition, expires_utc=end)

    def inbox(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT task, delivered FROM inbox ORDER BY rowid").fetchall()

    def drive(self, sample=None, *, limit=8):
        waits = []

        def advance(seconds):
            self.assertGreater(seconds, 0)
            self.assertLessEqual(seconds, 1)
            self.assertLess(len(waits), 8, "scheduler failed to drain")
            waits.append(seconds)
            self.now += 1
            return self.stop.is_set()

        with patch.object(self.stop, "wait", side_effect=advance):
            count = self.agenda.run_pending(self.owner, stop=self.stop, sample=sample, limit=limit)
        self.assertEqual(count, len(self.inbox()))
        return len(waits)

    def test_new_task_with_same_condition_needs_its_own_observation(self):
        self.add("first")
        requests = []

        def sample(batch):
            self.assertEqual((batch.owner, batch.generation, batch.observed_utc),
                             (self.owner, self.generation, self.now))
            self.assertNotIn("private text", repr(batch))
            requests.append(batch.tasks)
            if len(requests) == 1:
                self.add("second")
                return batch.result(("first",), expires_utc=14)
            self.open().stop(self.owner, "second", reason="completed")
            return batch.result(("second",), expires_utc=14)

        self.assertEqual(self.drive(sample), 1)
        self.assertEqual(requests, [(("first", "free"),), (("second", "free"),)])
        self.assertEqual(self.inbox(), [("first", 10)])
        self.assertEqual(self.open().inspect(self.owner, "second").state, "completed")

    def test_expired_sample_rechecked_before_commit(self):
        self.add("first")
        self.add("plain", None)

        def sample(batch):
            if self.now == 10:
                self.now = 11
                return batch.result(("first",), expires_utc=11)
            return batch.result((), expires_utc=20)

        self.assertEqual(self.drive(sample), 4)
        self.assertEqual(self.inbox(), [("plain", 11)])
        self.assertEqual(self.open().inspect(self.owner, "first").state, "expired")

    def test_cooperative_stop_during_sampling_preserves_queue(self):
        self.add("first")
        self.add("plain", None)

        def sample(batch):
            self.stop.set()
            return batch.result(("first",), expires_utc=11)

        self.assertEqual(self.drive(sample), 0)
        self.assertEqual(self.inbox(), [])
        self.assertEqual(self.open().pending(self.owner), ("first", "plain"))

    def test_stale_batch_or_duplicate_result_is_refused(self):
        self.add("first")
        saved = []

        def save(batch):
            saved.append(batch.result(("first",), expires_utc=12))
            self.stop.set()
            return saved[0]

        self.drive(save)
        self.stop.clear()
        for response in (lambda b: saved[0], lambda b: replace(b).result(("first",), expires_utc=12),
                         lambda b: b.result(("unknown",), expires_utc=12),
                         lambda b: b.result(("first", "first"), expires_utc=12),
                         lambda b: b.result(("first",), expires_utc=10), lambda b: ("free",)):
            with self.subTest(response=response), self.assertRaises(ValueError):
                self.drive(response)
        self.assertEqual(self.inbox(), [])

    def test_full_batch_cannot_sleep_through_pending_delivery_slots(self):
        for name in ("c", "a", "b"):
            self.add(name, None, end=13)
        waits = []

        def advance(seconds):
            waits.append(seconds)
            self.now += seconds

        with patch.object(self.stop, "wait", side_effect=advance):
            delivered = self.agenda.run_pending(self.owner, stop=self.stop, limit=1, poll_seconds=30)
        self.assertEqual(delivered, 3)
        self.assertEqual(self.inbox(), [("a", 10), ("b", 11), ("c", 12)])
        self.assertEqual(waits, [1, 1])

    def test_idle_sleep_is_capped_at_the_next_trigger_and_is_interruptible(self):
        self.add("later", None, due=13)
        with patch.object(self.stop, "wait", return_value=True) as wait:
            count = self.agenda.run_pending(self.owner, stop=self.stop, poll_seconds=30)
        wait.assert_called_once_with(3)
        self.assertEqual(count, 0)
        self.assertEqual(self.open().pending(self.owner), ("later",))

    def test_without_sample_delivers_only_ungated_after_its_trigger(self):
        self.add("late", None, due=12)
        self.add("gated", end=14)
        self.assertEqual(self.drive(), 4)
        self.assertEqual(self.inbox(), [("late", 12)])
        self.assertEqual(self.open().inspect(self.owner, "gated").state, "expired")

    def test_invalid_scheduler_options_and_wrong_owner_cannot_deliver(self):
        self.add("first", None)
        for change in (dict(stop=None), dict(limit=True), dict(limit=33), dict(poll_seconds=0),
                       dict(poll_seconds=True), dict(poll_seconds=float("nan")), dict(sample=False),
                       dict(owner=replace(self.owner, space="other"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.agenda.run_pending(**(dict(owner=self.owner, stop=self.stop) | change))
        self.assertEqual(self.inbox(), [])

    def test_racing_schedulers_cannot_both_close_the_same_task(self):
        self.add("first")
        ready = Barrier(2, timeout=5)

        def sample(batch):
            ready.wait()
            return batch.result(("first",), expires_utc=15)

        def drain():
            return self.open().run_pending(self.owner, stop=self.stop, sample=sample)

        with ThreadPoolExecutor(max_workers=2) as pool:
            runs = [pool.submit(drain) for _ in range(2)]
            self.assertEqual(sorted(run.result(timeout=8) for run in runs), [0, 1])
        self.assertEqual(self.inbox(), [("first", 10)])

    def test_stop_interrupts_real_wait_no_resident_worker(self):
        self.add("later", None, due=13)
        waiting = Event()
        real_wait = self.stop.wait

        def sleep(seconds):
            waiting.set()
            return real_wait(seconds)

        with patch.object(self.stop, "wait", side_effect=sleep), ThreadPoolExecutor(max_workers=1) as pool:
            run = pool.submit(self.agenda.run_pending, self.owner, stop=self.stop, poll_seconds=30)
            try:
                self.assertTrue(waiting.wait(5))
            finally:
                self.stop.set()
            self.assertEqual(run.result(timeout=1), 0)
        self.assertEqual(self.inbox(), [])

    def test_condition_failure_does_not_undo_an_independent_revocation(self):
        self.add("first")

        def fail(batch):
            self.open().stop(self.owner, "first", reason="revoked")
            raise RuntimeError("unavailable")

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.drive(fail)
        self.assertEqual(self.drive(), 0)
        self.assertEqual(self.open().inspect(self.owner, "first").state, "revoked")

    def test_clock_regression_during_sampling_cannot_reopen_a_window(self):
        self.add("first")

        def rewind(batch):
            self.now = 14
            self.open().pending(self.owner)
            self.now = 11
            return batch.result(("first",), expires_utc=12)

        with self.assertRaisesRegex(ValueError, "clock regression"):
            self.drive(rewind)
        self.assertEqual(self.inbox(), [])
        self.now = 15
        self.assertEqual(self.drive(), 0)
        self.assertEqual(self.open().inspect(self.owner, "first").state, "expired")
