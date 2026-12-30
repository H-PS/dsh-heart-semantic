"""Review after temporary contrary or additional evidence retires."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.personality_evolution import PersonalityEvolution
from s90_lanes.test_personality_evolution import DAY, NOW, evidence


BOUND = dict(scope="private", actor="owner", audience="voice", reviewer="host")
PAIR = [evidence("a", "home", "r1"), evidence("b", "work", "r2", at_utc=DAY+10)]


class ReconsiderTests(TestCase):
    def setUp(self):
        self.book = PersonalityEvolution(**BOUND, initial_traits=dict(tone="plain", length="normal"))
        self.first = self.offer(PAIR)[0]["id"]

    def offer(self, rows, at=NOW):
        return self.book.propose(rows, audience="voice", now_utc=at)["candidates"]

    def interrupt(self, suffix="3", value="direct", at=NOW+1):
        return self.offer([dict(evidence("e"+suffix, "trip", "r"+suffix, value=value),
                                expires_utc=at+2)], at)

    def reopen(self, old=None, at=NOW+3):
        return self.book.reconsider(old or self.first, reviewer="host", at_utc=at)

    def recover(self, at):
        raw = self.book.checkpoint()
        recovered = PersonalityEvolution.restore(raw, **BOUND, expected_sha256=sha256(raw).hexdigest(), now_utc=at)
        self.assertEqual(recovered.checkpoint(), raw)
        self.assertEqual(recovered.snapshot(), self.book.snapshot())
        self.assertEqual(recovered.timeline(now_utc=at), self.book.timeline(now_utc=at))
        self.book = recovered

    def test_old_approval_cannot_publish_or_reopen_without_a_fresh_review(self):
        self.book.review(self.first, reviewer="host", decision="approve", at_utc=NOW)
        self.assertFalse(self.interrupt())
        self.book.withdraw("r3", reviewer="host", at_utc=NOW+2)
        self.assertFalse(self.offer(PAIR, NOW+3))
        next_review = self.reopen()
        self.assertNotEqual(next_review["id"], self.first)
        self.assertEqual(next_review["status"], "pending_review")
        self.assertEqual(next_review["reconsidered_from"], self.first)
        self.assertEqual(next_review["sources"], ["r1", "r2"])
        self.assertFalse(next_review["published"])
        with self.assertRaises(TypeError):
            next_review["sources"].clear()
        self.recover(NOW+3)
        self.assertEqual(self.offer(PAIR[::-1], NOW+3), [next_review])
        for proposal in (self.first, next_review["id"]):
            with self.assertRaises(ContractError):
                self.book.publish(proposal, at_utc=NOW+3)
        with self.assertRaises(ContractError):
            self.reopen()
        self.book.review(next_review["id"], reviewer="host", decision="approve", at_utc=NOW+4)
        self.assertFalse(self.offer(PAIR, NOW+4))
        current = self.book.publish(next_review["id"], at_utc=NOW+5)
        self.assertEqual((current["revision"], current["traits"]["tone"]), (2, "warm"))
        self.recover(NOW+5)
        self.book.withdraw("r1", reviewer="host", at_utc=NOW+6)
        self.assertEqual(self.book.snapshot()["current"]["traits"]["tone"], "plain")
        self.recover(NOW+6)

    def test_exact_active_set_required_and_expiry_is_exclusive(self):
        self.assertEqual(len(self.interrupt(value="warm")), 1)
        with self.assertRaises(ContractError):
            self.reopen(at=NOW+2)
        with self.assertRaises(ContractError):
            self.book.reconsider(self.first, reviewer="peer", at_utc=NOW+4)
        self.assertEqual(self.reopen()["at_utc"], NOW+3)
        self.recover(NOW+3)
        self.assertEqual([p["status"] for p in self.book.snapshot()["proposals"]],
                         ["superseded", "retired", "pending_review"])

    def test_missing_support_blocks_reconsideration(self):
        self.interrupt()
        self.book.withdraw("r1", reviewer="host", at_utc=NOW+2)
        with self.assertRaises(ContractError):
            self.reopen()

    def test_changed_base_requires_new_proposal(self):
        self.interrupt()
        rows = [dict(r, id="length"+r["id"], source_id="length"+r["source_id"], trait="length", value="brief")
                for r in PAIR]
        key = self.offer(rows, NOW+2)[0]["id"]
        self.book.review(key, reviewer="host", decision="approve", at_utc=NOW+2)
        self.book.publish(key, at_utc=NOW+2)
        with self.assertRaises(ContractError):
            self.reopen()
        self.assertEqual(self.offer(PAIR, NOW+3)[0]["base"], "edition-2")

    def test_latest_only_even_at_same_second_and_rejection_is_final(self):
        with self.assertRaises(ContractError):
            self.reopen(at=NOW)
        self.interrupt(at=NOW)
        self.book.withdraw("r3", reviewer="host", at_utc=NOW)
        second = self.reopen(at=NOW)["id"]
        self.interrupt("4", at=NOW)
        with self.assertRaises(ContractError):
            self.reopen(second, NOW)
        self.book.withdraw("r4", reviewer="host", at_utc=NOW)
        with self.assertRaises(ContractError):
            self.reopen(at=NOW)
        third = self.reopen(second, NOW)["id"]
        self.assertEqual(len({self.first, second, third}), 3)
        self.book.review(third, reviewer="host", decision="reject", at_utc=NOW)
        self.recover(NOW)
        for previous in (self.first, second, third):
            with self.assertRaises(ContractError):
                self.reopen(previous, NOW)
        self.assertFalse(self.offer(PAIR))

    def test_concurrent_attempts_have_one_successor_and_redacted_timeline(self):
        self.interrupt()

        def attempt(_):
            try:
                return self.reopen()["id"]
            except ContractError:
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            outcomes = list(pool.map(attempt, range(12)))
        self.assertEqual(sum(x is not None for x in outcomes), 1)
        self.recover(NOW+3)
        events = self.book.timeline(now_utc=NOW+3)
        self.assertEqual([e["kind"] for e in events], ["candidate", "retire", "retire", "candidate"])
        self.assertTrue(all(set(e) == {"at", "version", "kind", "evidence"} for e in events))

    def test_replay_must_revalidate_predecessor(self):
        self.interrupt()
        self.reopen()
        data = json.loads(self.book.checkpoint())
        data["commands"][-1]["proposal"] = "proposal:unknown"
        raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
        with self.assertRaises(ContractError):
            PersonalityEvolution.restore(raw, **BOUND, now_utc=NOW+3, expected_sha256=sha256(raw).hexdigest())

    def test_other_axis_changes_do_not_create_an_unrequested_review(self):
        self.interrupt()
        unrelated = dict(PAIR[0], id="len", source_id="length", trait="length", value="brief")
        self.assertFalse(self.offer([unrelated, *PAIR], NOW+3))
        self.recover(NOW+3)
        self.assertEqual(len(self.book.snapshot()["proposals"]), 1)
        new = self.reopen()
        self.assertEqual(self.offer([unrelated, *PAIR], NOW+3), [new])
        self.recover(NOW+3)

    def test_rejection_survives_interruption(self):
        self.book.review(self.first, reviewer="host", decision="reject", at_utc=NOW)
        self.interrupt()
        with self.assertRaises(ContractError):
            self.reopen()
        self.assertFalse(self.offer(PAIR, NOW+3))
        self.recover(NOW+3)

    def test_published_review_cannot_be_reopened_after_rollback(self):
        self.book.review(self.first, reviewer="host", decision="approve", at_utc=NOW)
        self.book.publish(self.first, at_utc=NOW)
        self.book.rollback("edition-1", reviewer="host", at_utc=NOW+1)
        self.recover(NOW+1)
        with self.assertRaises(ContractError):
            self.reopen()
        self.assertFalse(self.offer(PAIR, NOW+3))
