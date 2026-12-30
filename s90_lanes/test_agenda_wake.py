"""A new caller can approve an urgent job after the first poll commits."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.catchup_agenda import CatchUpAgenda
from s90_lanes.settled_agenda import Principal, SettledAgenda, provision_settled


class WakeTests(TestCase):
    def exercise(self, policy, *, elapsed=1, window=1, revoke=False, plain=False,
                 stop_after=False, malformed=False, limit=2, poll=10, burst=False, ready=False, **options):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data, book = (Path(tmp.name) / name for name in ("queue", "host"))
        data.mkdir()
        book.mkdir()
        owner = Principal("case", "private")
        generation = provision_settled(data, book, owner)
        now = 10
        scheduler = policy(data, book, generation, clock=lambda: now)
        peer = SettledAgenda(data, book, generation, clock=lambda: now)
        stop = Event()
        seen, waits, arrivals = [], [], []
        end = 11 + window

        def add(task, due, expires, condition="allowed"):
            peer.approve(owner, task, body=task, triggers=(due,), condition_id=condition, expires_utc=expires)

        add("first", 10, end)
        add("second", 11, end)

        def arrive():
            if not arrivals:
                self.assertEqual(now, 11)
                self.assertEqual(peer.read(owner, "first").receipt.settled_utc, 11)
                arrivals.append(now)
                add("urgent", 11 if ready else end, end + 1, None if plain else "allowed")
                if revoke:
                    peer.stop(owner, "urgent", reason="revoked")
                if burst:
                    add("a", end, end + 1, None)
                    add("b", end, end + 1, None)

        def sample(batch):
            nonlocal now
            self.assertEqual(batch.observed_utc, now)
            names = tuple(dict(batch.tasks))
            seen.append((now, names))
            self.assertLess(len(seen), 8)
            if names == ("first",):
                now += 1
            if names == ("second",):
                arrive()
                now += elapsed
                if malformed:
                    return batch.result(("first",), expires_utc=now + 1)
                if stop_after:
                    stop.set()
            return batch.result(names, expires_utc=now + 1)

        def wait(seconds):
            nonlocal now
            self.assertGreater(seconds, 0)
            self.assertLess(len(waits), 6)
            arrive()
            waits.append(seconds)
            now += seconds

        with patch.object(stop, "wait", side_effect=wait):
            count = scheduler.run_pending(owner, stop=stop, sample=sample, limit=limit, poll_seconds=poll, **options)
        receipts = {}
        for task in ("first", "second", "urgent") + (("a", "b") if burst else ()):
            row = peer.inspect(owner, task)
            if row.state == "delivered_local":
                self.assertEqual(peer.read(owner, task).body, task)
            receipts[task] = row.state, row.settled_utc
        return count, receipts, seen, waits

    def test_peer_due_on_return_is_sampled_before_expiry(self):
        reference = self.exercise(SettledAgenda)
        actual = self.exercise(CatchUpAgenda)
        self.assertEqual(reference[1]["urgent"], ("delivered_local", 12))
        self.assertEqual(actual[0], reference[0])
        self.assertEqual(actual[1], reference[1])
        self.assertEqual(actual[2], [(10, ("first",)), (11, ("second",)), (12, ("urgent",))])
        self.assertEqual(actual[3], [])

    def test_supplement_cannot_spend_two_poll_budgets_at_the_wake(self):
        before = self.exercise(SettledAgenda, burst=True)
        after = self.exercise(CatchUpAgenda, burst=True)
        self.assertEqual(before[0], 3)
        self.assertEqual(after[1], before[1])
        self.assertEqual(after[0], 3)

    def test_arriving_unconditional_job_waits_for_its_original_poll(self):
        after = self.exercise(CatchUpAgenda, plain=True, ready=True, elapsed=0, limit=3)
        self.assertEqual(after[1]["urgent"], ("delivered_local", 12))
        self.assertEqual(after[1]["second"], ("delivered_local", 11))

    def test_arriving_conditional_job_keeps_original_poll_even_if_already_due(self):
        after = self.exercise(CatchUpAgenda, ready=True, elapsed=0, limit=3)
        self.assertEqual(after[1]["urgent"], ("delivered_local", 12))
        self.assertEqual(after[1]["second"], ("delivered_local", 11))
        self.assertEqual(after[3], [1])

    def test_overrun_is_not_recoverable_but_cannot_justify_a_late_send(self):
        count, receipts, seen, waits = self.exercise(CatchUpAgenda, elapsed=2)
        self.assertEqual(count, 1)
        self.assertEqual(receipts["urgent"], ("expired", 13))
        self.assertEqual(len(seen), 2)
        self.assertEqual(waits, [])

    def test_partial_elapsed_time_only_waits_the_balance(self):
        count, receipts, _, waits = self.exercise(CatchUpAgenda, window=3, elapsed=1)
        self.assertEqual(count, 3)
        self.assertEqual(waits, [2])
        self.assertEqual(receipts["urgent"], ("delivered_local", 14))

    def test_revoke_and_stop_win_at_original_wake(self):
        count, receipts, seen, waits = self.exercise(CatchUpAgenda, revoke=True)
        self.assertEqual((count, receipts["urgent"], len(seen), waits), (1, ("revoked", 11), 2, []))
        count, receipts, seen, waits = self.exercise(CatchUpAgenda, stop_after=True)
        self.assertEqual((count, receipts["urgent"][0], len(seen), waits), (1, "pending", 2, []))

    def test_deadline_is_not_a_bypass_for_wrong_batch(self):
        with self.assertRaisesRegex(ValueError, "unexpected condition task"):
            self.exercise(CatchUpAgenda, malformed=True)

    def test_declared_three_tick_ceiling_skips_a_short_observation(self):
        for elapsed in (0, 3):
            actual = self.exercise(CatchUpAgenda, elapsed=elapsed, max_sample_ticks=3)
            self.assertEqual(actual, self.exercise(SettledAgenda))

    def test_exact_ceiling_never_spends_an_unusable_sample(self):
        actual = self.exercise(CatchUpAgenda, window=2, elapsed=0, max_sample_ticks=2)
        self.assertEqual(actual, self.exercise(SettledAgenda, window=2))

    def test_known_slack_still_allows_one_extra_observation(self):
        count, receipts, seen, waits = self.exercise(CatchUpAgenda, window=2, elapsed=1, max_sample_ticks=1)
        self.assertEqual(count, 3)
        self.assertEqual(receipts["second"], ("delivered_local", 12))
        self.assertEqual(receipts["urgent"], ("delivered_local", 13))
        self.assertEqual((len(seen), waits), (3, [1]))

    def test_invalid_ceiling_cannot_call_the_observer(self):
        for bound in (-1, True, 1.0, "2", float("nan")):
            with self.subTest(bound=bound), self.assertRaisesRegex(ValueError, "sample bound"):
                self.exercise(CatchUpAgenda, max_sample_ticks=bound)

    def test_zero_bound_and_a_broken_host_promise_do_not_backdate(self):
        fast = self.exercise(CatchUpAgenda, max_sample_ticks=0, elapsed=0)
        self.assertEqual(fast[0], 3)
        late = self.exercise(CatchUpAgenda, max_sample_ticks=0, elapsed=2)
        self.assertEqual(late[1]["urgent"], ("expired", 13))
