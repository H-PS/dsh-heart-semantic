"""Deterministic UTC boundary tests for opt-in reminder catch-up."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.catchup_agenda import CatchUpAgenda
from s90_lanes.settled_agenda import Principal, SettledAgenda, provision_settled


class CatchUpTests(TestCase):
    def setUp(self):
        self.now = 10
        self.stop = Event()
        self.owner = Principal("case", "private")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data, host = (Path(tmp.name) / p for p in ("data", "host"))
        data.mkdir()
        host.mkdir()
        identity = provision_settled(data, host, self.owner)
        self.agenda = CatchUpAgenda(data, host, identity, clock=lambda: self.now)
        self.peer = SettledAgenda(data, host, identity, clock=lambda: self.now)
        self.waits = []
        self.seen = []
        self.add("first", 10)

    def add(self, name, due, end=12, condition="free"):
        self.peer.approve(self.owner, name, body="approved", triggers=(due,),
                          condition_id=condition, expires_utc=end)

    def drive(self, callback, **kwargs):
        def sample(batch):
            self.seen.append(batch.tasks)
            self.assertLess(len(self.seen), 6)
            return callback(batch)

        def wait(seconds):
            self.assertGreater(seconds, 0)
            self.waits.append(seconds)
            self.assertLess(len(self.waits), 6)
            self.now += seconds

        with patch.object(self.stop, "wait", side_effect=wait):
            return self.agenda.run_pending(self.owner, stop=self.stop, sample=sample,
                                           poll_seconds=30, **kwargs)

    def yes(self, batch):
        self.now = 11
        return batch.result(tuple(dict(batch.tasks)), expires_utc=12)

    def test_newly_due_has_its_own_observation_before_expiry(self):
        self.add("second", 11)
        self.assertEqual(self.drive(self.yes), 2)
        self.assertEqual(self.seen, [(("first", "free"),), (("second", "free"),)])
        self.assertEqual(self.waits, [])
        for task in ("first", "second"):
            row = self.peer.inspect(self.owner, task)
            self.assertEqual((row.state, row.settled_utc), ("delivered_local", 11))

    def test_added_during_sampling_never_inherits_first_evidence(self):
        def sample(batch):
            if len(self.seen) == 1:
                self.add("second", 10)
                return self.yes(batch)
            return batch.result((), expires_utc=12)
        self.assertEqual(self.drive(sample), 1)
        self.assertEqual(self.seen, [(("first", "free"),), (("second", "free"),)])
        self.assertEqual(self.peer.inspect(self.owner, "second").state, "expired")

    def test_no_extra_admission_capacity(self):
        self.add("second", 11)
        self.add("third", 11)
        self.assertEqual(self.drive(self.yes, limit=2), 2)
        self.assertEqual(len(self.seen), 2)
        self.assertEqual(self.waits, [1])
        self.assertEqual(self.peer.inspect(self.owner, "third").state, "expired")

    def test_full_first_transaction_never_requests_a_second_batch(self):
        self.add("second", 11)
        self.assertEqual(self.drive(self.yes, limit=1), 1)
        self.assertEqual(self.seen, [(("first", "free"),)])
        self.assertEqual(self.peer.inspect(self.owner, "second").state, "expired")

    def test_no_unbounded_poll_or_retry_of_a_negative_result(self):
        def add_every_time(batch):
            self.now = 11
            self.add("next" + str(len(self.seen)), 11)
            return batch.result((), expires_utc=12)
        self.assertEqual(self.drive(add_every_time), 0)
        self.assertEqual(self.seen, [(("first", "free"),), (("next1", "free"),)])
        self.assertEqual(self.waits, [1])

    def test_cooperative_stop_between_observation_and_commit(self):
        self.add("second", 11)
        def sample(batch):
            if len(self.seen) == 2:
                self.stop.set()
            return self.yes(batch)
        self.assertEqual(self.drive(sample), 1)
        self.assertEqual(self.peer.pending(self.owner), ("second",))
        self.assertEqual(self.peer.inspect(self.owner, "first").settled_utc, 11)

    def test_completion_and_revoke_during_second_sample_win(self):
        self.add("second", 11)
        self.add("third", 11)
        def sample(batch):
            if len(self.seen) == 2:
                self.peer.stop(self.owner, "second", reason="completed")
                self.peer.stop(self.owner, "third", reason="revoked")
            return self.yes(batch)
        self.assertEqual(self.drive(sample), 1)
        self.assertEqual(self.peer.inspect(self.owner, "second").state, "completed")
        self.assertEqual(self.peer.inspect(self.owner, "third").state, "revoked")

    def test_first_receipt_survives_replayed_batch_error(self):
        self.add("second", 11)
        saved = []
        def replay(batch):
            saved.append(self.yes(batch))
            return saved[0]
        with self.assertRaisesRegex(ValueError, "wrong condition request"):
            self.drive(replay)
        self.assertEqual(self.peer.inspect(self.owner, "first").state, "delivered_local")
        self.assertEqual(self.peer.pending(self.owner), ("second",))

    def test_second_response_expired_before_write(self):
        self.add("second", 11, end=13)
        def late(batch):
            result = self.yes(batch)
            if len(self.seen) == 2:
                self.now = 12
            return result
        self.assertEqual(self.drive(late), 1)
        self.assertEqual(self.peer.inspect(self.owner, "second").state, "expired")
        self.assertEqual(self.peer.inspect(self.owner, "first").settled_utc, 11)

    def test_other_receiver_cannot_cause_a_second_delivery(self):
        self.add("second", 11)
        def race(batch):
            if len(self.seen) == 2:
                self.assertEqual(len(self.peer.tick(self.owner, satisfied=("free",))), 1)
            return self.yes(batch)
        self.assertEqual(self.drive(race), 1)
        self.assertEqual(self.peer.inspect(self.owner, "second").state, "delivered_local")

    def test_no_condition_source_preserves_original_policy(self):
        self.add("plain", 10, condition=None)
        with patch.object(self.stop, "wait", return_value=True):
            self.assertEqual(self.agenda.run_pending(self.owner, stop=self.stop), 1)
        self.assertEqual(self.peer.pending(self.owner), ("first",))

    def test_wrong_owner_and_invalid_controls_do_not_call_host(self):
        def forbidden(batch):
            self.fail("unexpected host observation")
        for opts in (dict(limit=True), dict(limit=0), dict(stop=None), dict(poll_seconds=False),
                     dict(poll_seconds=float("nan")), dict(owner=Principal("other", "private"))):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                self.agenda.run_pending(**dict(dict(owner=self.owner, stop=self.stop, sample=forbidden), **opts))
        self.assertEqual(self.peer.pending(self.owner), ("first",))

    def test_optional_slow_observer_must_not_displace_a_known_future_trigger(self):
        self.add("second", 11)
        self.add("urgent", 12, end=13)

        def observer(batch):
            names = tuple(dict(batch.tasks))
            if names == ("first",):
                self.now = 11
            if names == ("second",):
                self.now = 13
            return batch.result(names, expires_utc=14)

        self.assertEqual(self.drive(observer), 2)
        self.assertEqual(self.peer.inspect(self.owner, "urgent").settled_utc, 12)
        self.assertEqual(self.peer.inspect(self.owner, "second").state, "expired")
        self.assertEqual(self.seen, [(("first", "free"),), (("urgent", "free"),)])
