"""Calibration for the missing-operation draft comparison."""
from copy import deepcopy
from unittest import TestCase

from . import replay_draft_transition as replay


class ComparisonTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [replay.trial(case) for case in replay.CASES]

    def test_replay(self):
        result = replay.score(self.rows)
        self.assertEqual(result["blocked"], {"lost": 3, "known": 0, "transition": 0})
        self.assertEqual(result["writes"], 5)
        self.assertEqual(result["dispatches"], 0)

    def test_missing_or_reordered_exits(self):
        for rows in [self.rows[1:], self.rows[::-1], self.rows + self.rows[:1]]:
            with self.assertRaises(AssertionError):
                replay.score(rows)

    def test_confusing_a_cancelled_sibling_with_the_winner(self):
        rows = deepcopy(self.rows)
        item = next(r for r in rows if r["case"] == "replacement")
        item["arms"]["transition"]["operation"] = "abandoned"
        with self.assertRaises(AssertionError):
            replay.score(rows)

    def test_redispatch_and_boolean_counts_fail(self):
        for n in (True, False, 1, -1):
            rows = deepcopy(self.rows)
            rows[0]["arms"]["known"]["dispatches"] = n
            with self.assertRaises(AssertionError):
                replay.score(rows)

    def test_unblocked_parent_would_disprove_mechanism(self):
        rows = deepcopy(self.rows)
        item = next(r for r in rows if r["case"] == "written")
        item["arms"]["lost"]["blocked"] = False
        with self.assertRaises(AssertionError):
            replay.score(rows)


class CostTests(TestCase):
    def test_nearest_rank_and_paired_ratio(self):
        known = list(range(1, 121))
        summary = replay.costs({"known": known, "transition": [3*n for n in known]})
        self.assertEqual(summary["known"], {"50": 60, "95": 114, "99": 119})
        self.assertEqual(summary["ratio"], {"50": 3, "95": 3, "99": 3})
        self.assertEqual(summary["paired_median"], 3)

    def test_reject_invalid_sample_or_missing_pair(self):
        times = [1] * 120
        for other in (times[1:], [0] + times[1:], times + [1], [True] + times[1:]):
            with self.assertRaises(AssertionError):
                replay.costs({"known": times, "transition": other})
