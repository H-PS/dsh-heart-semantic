from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import os
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.proactive import LocalAgenda, Principal, provision


class AgendaTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "reminders"
        self.owner = Principal("fixture", "private")
        self.generation = provision(self.path, self.owner)
        self.now = 10
        self.agenda = self.reopen()

    def reopen(self):
        return LocalAgenda(self.path, self.generation, clock=lambda: self.now)

    def approve(self, task="visit", **changes):
        args = dict(body="提醒🎈", triggers=(12, 15, 15, 17), expires_utc=20)
        return self.agenda.approve(self.owner, task, **(args | changes))

    def inbox_size(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT count(*) FROM inbox").fetchone()[0]

    def test_merge_and_replay_are_one_verified_effect(self):
        pending = self.approve()
        self.assertEqual(self.approve(triggers=(17, 15, 12)), pending)
        self.assertEqual(self.agenda.tick(self.owner), ())
        with self.assertRaises(ValueError):
            self.agenda.read(self.owner, "visit")
        self.now = 16
        receipt, = self.agenda.tick(self.owner)
        self.assertEqual((receipt.state, receipt.settled_utc, receipt.coalesced), ("delivered_local", 16, 2))
        self.assertEqual(self.approve(), receipt)
        self.now = 23
        self.assertFalse(self.reopen().tick(self.owner))
        self.assertEqual(self.reopen().pending(self.owner), ())
        notice = self.reopen().read(self.owner, "visit")
        self.assertEqual(notice.receipt, receipt)
        self.assertEqual(notice.body, "提醒🎈")
        self.assertNotIn(notice.body, repr(notice))
        self.assertEqual(self.inbox_size(), 1)

    def test_conditions_and_batch_budget(self):
        self.approve("first", condition_id="available")
        self.approve("second")
        self.approve("third")
        self.now = 12
        selected, = self.agenda.tick(self.owner, satisfied=("other",), limit=1)
        self.assertEqual(selected.task, "second")
        self.assertEqual(self.agenda.pending(self.owner), ("first", "third"))
        self.assertEqual([item.task for item in self.agenda.tick(self.owner, satisfied=("available",))],
                         ["first", "third"])
        self.assertEqual(self.inbox_size(), 3)

    def test_early_revocation_and_late_duplicate_never_reopen(self):
        for reason in ("revoked", "completed"):
            first = self.agenda.stop(self.owner, reason, reason=reason)
            self.assertIsNone(first.body_digest)
            with self.assertRaisesRegex(ValueError, "task stopped"):
                self.approve(reason)
            self.approve("known" + reason)
            stop = self.agenda.stop(self.owner, "known" + reason, reason=reason)
            self.assertEqual(stop, self.approve("known" + reason))
            self.assertEqual(self.reopen().stop(self.owner, reason, reason="completed"), first)
        self.now = 15
        self.assertEqual(self.reopen().pending(self.owner), ())
        self.assertFalse(self.reopen().tick(self.owner))
        self.assertEqual(self.inbox_size(), 0)

    def test_expiry_survives_failed_action_and_clock_rollback(self):
        self.approve()
        self.now = 20
        with self.assertRaises(ValueError):
            self.approve(body="changed")
        self.now = 19
        with self.assertRaisesRegex(ValueError, "clock regression"):
            self.reopen().tick(self.owner)
        self.now = 20
        self.assertEqual(self.reopen().inspect(self.owner, "visit").state, "expired")
        self.assertEqual(self.inbox_size(), 0)

    def test_foreign_principal_or_store_and_invalid_inputs(self):
        self.approve()
        for bad in (None, replace(self.owner, actor="other"), replace(self.owner, space="group")):
            with self.assertRaises(ValueError):
                self.agenda.stop(bad, "visit", reason="completed")
            with self.assertRaises(ValueError):
                self.agenda.tick(bad)
            with self.assertRaises(ValueError):
                self.agenda.read(bad, "visit")
            with self.assertRaises(ValueError):
                self.agenda.approve(bad, "other", body="bad", triggers=(13,), expires_utc=17)
        with self.assertRaises(ValueError):
            LocalAgenda(self.path, "0" * 32).pending(self.owner)
        for change in (dict(expires_utc=True), dict(triggers=(True,)), dict(triggers=(9,)), dict(triggers=()),
                       dict(body=" "), dict(triggers=(20,)), dict(condition_id=False), dict(triggers=(12,) * 33)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.approve("other", **change)
        for change in (dict(body="other"), dict(condition_id="other"), dict(expires_utc=25), dict(triggers=(12,))):
            with self.assertRaises(ValueError):
                self.approve(**change)
        self.assertEqual(self.agenda.pending(self.owner), ("visit",))

    def test_concurrent_connections_admit_only_one(self):
        self.approve()
        self.now = 12
        with ThreadPoolExecutor(max_workers=4) as workers:
            results = list(workers.map(lambda _: self.reopen().tick(self.owner), range(8)))
        self.assertEqual(sum(map(len, results)), 1)
        self.assertEqual(self.inbox_size(), 1)

    def test_interruption_does_not_split_delivery_and_dequeue(self):
        self.approve()
        self.now = 12
        with patch.object(self.agenda, "_receipt", side_effect=RuntimeError("interruption")):
            with self.assertRaises(RuntimeError):
                self.agenda.tick(self.owner)
        self.assertEqual(self.inbox_size(), 0)
        self.assertEqual(self.reopen().pending(self.owner), ("visit",))
        self.assertEqual(len(self.reopen().tick(self.owner)), 1)
        self.assertEqual(self.inbox_size(), 1)

    def test_mismatched_inbox_is_not_success(self):
        self.approve()
        self.now = 12
        self.agenda.tick(self.owner)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE inbox SET body='other'")
            db.commit()
        with self.assertRaisesRegex(ValueError, "unverified local receipt"):
            self.reopen().inspect(self.owner, "visit")
        self.assertFalse(self.reopen().tick(self.owner))

    def test_process_exit_rolls_back_delivery_and_restart_preserves_queue(self):
        self.approve()
        self.now = 12
        child = os.fork()
        if child == 0:
            def crash(_db, _task):
                os._exit(23)

            agenda = self.reopen()
            agenda._receipt = crash
            agenda.tick(self.owner)
            os._exit(99)
        _, status = os.waitpid(child, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 23)
        restarted = self.reopen()
        self.assertEqual(restarted.pending(self.owner), ("visit",))
        self.assertEqual(self.inbox_size(), 0)
        receipt, = restarted.tick(self.owner)
        self.assertEqual(receipt.state, "delivered_local")
        self.assertEqual(restarted.pending(self.owner), ())
        self.assertEqual(self.inbox_size(), 1)

    def test_restart_keeps_condition_and_limit_queue_difference_exact(self):
        self.approve("a_merge")
        self.approve("b_gated", condition_id="available", triggers=(12, 16))
        self.approve("c_plain", triggers=(12, 18))
        self.now = 12
        delivered, = self.agenda.tick(self.owner, satisfied=("other",), limit=1)
        self.assertEqual(delivered.task, "a_merge")
        self.assertEqual(self.reopen().pending(self.owner), ("b_gated", "c_plain"))
        delivered, = self.reopen().tick(self.owner, satisfied=("other",))
        self.assertEqual(delivered.task, "c_plain")
        self.assertEqual(self.reopen().pending(self.owner), ("b_gated",))
        self.now = 13
        self.assertEqual(self.reopen().tick(self.owner, satisfied=("other",)), ())
        self.assertEqual(self.reopen().pending(self.owner), ("b_gated",))
        self.now = 16
        delivered, = self.reopen().tick(self.owner, satisfied=("available",))
        self.assertEqual(delivered.task, "b_gated")
        self.assertEqual(self.reopen().pending(self.owner), ())
        self.assertEqual(self.inbox_size(), 3)
