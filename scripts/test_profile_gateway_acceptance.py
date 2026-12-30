"""Controls for recovery order, durable progress and post-parse cost accounting."""
import unittest
from unittest.mock import patch

from scripts import paired_projection as paired
from scripts import profile_gateway_acceptance as audit


class IssuerExitTests(unittest.TestCase):
    def test_replay_must_be_the_first_operation_on_a_fresh_book(self):
        for edge in ("before", "after"):
            for retry in (False, True):
                with self.subTest(edge=edge, retry=retry):
                    row = audit.recover("fallback", "withdraw", edge, retry)
                    self.assertEqual(row["exit"], 71 if edge == "before" else 72)
                    self.assertIs(row["prior"], edge == "before" and not retry)
                    self.assertEqual(row["current"], "withdrawn")
                    self.assertEqual(row["order"], ["retry", "old", "latest"] if retry
                                     else ["old", "retry", "latest"])

    def test_reopening_a_conflict_must_not_clear_it(self):
        row = audit.recover("failed", "conflict", "after", True)
        self.assertIsNone(row["current"])
        self.assertFalse(row["prior"])

    def test_unknown_and_newly_known_totals_match_pinned_replies(self):
        for kind, expected in (("gap", "withdrawn"), ("charge", "valid"),
                               ("expiry", "expired"), ("replace", "replacement")):
            with self.subTest(kind=kind):
                row = audit.recover("lost", kind, "before", True)
                self.assertFalse(row["prior"])
                self.assertEqual(row["current"], expected)

    def test_reserved_gap_is_not_a_full_withdrawal(self):
        advance = audit.replay.advance
        with patch.object(audit, "interrupt", return_value=71), patch.object(
                audit.replay, "advance", lambda book, controls, kind: advance(book, controls, "withdraw")):
            with self.assertRaisesRegex(ValueError, "progress"):
                audit.recover("completed", "gap", "before", True)

    def test_lost_replay_or_wrong_exit_cannot_pass(self):
        with patch.object(audit, "interrupt", return_value=71), patch.object(audit.replay, "advance"):
            with self.assertRaisesRegex(ValueError, "old projection"):
                audit.recover("completed", "withdraw", "before", True)
        with patch.object(audit, "interrupt", return_value=72):
            with self.assertRaisesRegex(ValueError, "exit"):
                audit.recover("completed", "withdraw", "before", False)


class AccountingTests(unittest.TestCase):
    def test_two_clocks_conserve_cost_and_missing_commit_is_detected(self):
        marks = [(name, i*i, i*7) for i, name in enumerate(audit.MARKS)]
        parts = audit.partition(marks)
        self.assertEqual([sum(v[i] for v in parts.values()) for i in (0, 1)], [25, 35])
        self.assertEqual(parts["body"], (5, 7))
        with self.assertRaisesRegex(ValueError, "trace"):
            audit.partition(marks[:4]+marks[5:])
        with self.assertRaisesRegex(ValueError, "clock"):
            audit.partition([(n, 1, t) for n, _, t in marks])

    def test_costs_exclude_front_door_denials_and_match_pinned_packets(self):
        self.assertEqual(audit.samples(False)["current:full"], 68*5)
        self.assertEqual(audit.samples(False)["stale:body"], 42*5)
        self.assertEqual(audit.samples(False)["reprice:open"], 7*5)
        left, right = paired.Timings(), paired.Timings()
        first = audit.profile(left, 11, True, False)
        last = audit.profile(right, 47, True, True)
        self.assertEqual(first, last)
        self.assertEqual(first["counts"], dict(current=10, stale=12, reprice=2, denied=1))
        for timer in (left, right):
            paired.verify_samples(timer.report(), audit.samples(True))

    def test_acceptance_bypassing_the_database_is_detected(self):
        with patch.object(audit.replay.CostOffer, "accept", lambda self, reply, **kw: reply):
            with self.assertRaisesRegex(ValueError, "trace|decision"):
                audit.profile(paired.Timings(), 11, True, False)

    def test_parent_input_or_receiver_change_invalidates_the_comparison(self):
        with patch.object(paired, "inputs", return_value={}):
            with self.assertRaisesRegex(ValueError, "R77 inputs"):
                audit.reference()
        original = audit.replay.parse

        def changed(*args):
            result, peaks = original(*args)
            result["node"] = "unspecified"
            return result, peaks

        with patch.object(audit.replay, "parse", changed):
            with self.assertRaisesRegex(ValueError, "receiver"):
                audit.profile(paired.Timings(), 11, True, False)

    def test_wrong_frozen_packet_is_detected(self):
        saved = audit.reference()
        outcomes = saved["outcomes"]
        outcomes["completed:valid"]["received"] = outcomes["completed:absent"]["received"]
        with patch.object(audit, "reference", return_value=saved):
            with self.assertRaisesRegex(ValueError, "packet"):
                audit.profile(paired.Timings(), 11, True, False)
