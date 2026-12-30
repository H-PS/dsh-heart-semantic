"""Check the raw crash outcomes as well as the independent scoring rules."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_draft_contention as replay


class CommitBoundaryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = replay.trial("written")

    def test_competing_receiver_does_not_see_uncommitted_settlement(self):
        before, after = self.rows
        self.assertEqual([row["exit"] for row in self.rows], [71, 72])
        for row in self.rows:
            self.assertTrue(row["busy"])
        self.assertEqual((before["status"], before["settled"]), ("unknown", None))
        self.assertEqual((after["status"], after["settled"]), ("verified_local", 11))
        self.assertTrue(before["arms"]["lost"]["blocked"])
        self.assertFalse(after["arms"]["lost"]["blocked"])

    def test_recovery_preserves_first_settlement_and_operation(self):
        for row, when in zip(self.rows, (12, 11), strict=True):
            for arm in ("known", "transition"):
                result = row["arms"][arm]
                self.assertEqual(result["settled"], when)
                self.assertEqual(result["verified"], 2)
                self.assertFalse(result["blocked"])
                self.assertEqual(result["dispatches"], 0)
            self.assertEqual(row["arms"]["transition"], row["arms"]["known"])

    def test_scoring_rejects_false_acknowledgement_and_duplicate_effect(self):
        for name, value in (("settled", 12), ("dispatches", 1), ("verified", 3),
                            ("blocked", 0), ("operation", None)):
            with self.subTest(field=name):
                row = deepcopy(self.rows[1])
                row["arms"]["transition"][name] = value
                with self.assertRaises(AssertionError):
                    replay.check_row(row, "written", "after")

    def test_crash_position_is_not_inferred_from_the_last_receipt(self):
        for name, value in (("watermark", 11), ("settled", 11), ("busy", 1),
                            ("prior_exits", [65, 66]), ("exit", 72), ("status", "verified_local")):
            with self.subTest(field=name):
                row = deepcopy(self.rows[0])
                row[name] = value
                with self.assertRaises(AssertionError):
                    replay.check_row(row, "written", "before")

    def test_control_cannot_claim_a_recovered_operation(self):
        for cut, observed in zip(replay.CUTS, self.rows, strict=True):
            row = deepcopy(observed)
            row["arms"]["lost"] = row["arms"]["transition"]
            with self.assertRaises(AssertionError):
                replay.check_row(row, "written", cut)


class PanelTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [row for case in replay.LOST for row in replay.trial(case, reverse=True)[::-1]]

    def test_reversed_arms_recover_each_effect_without_resettling(self):
        self.assertEqual(replay.score(self.rows),
                         dict(blocked=dict(lost=3, known=0, transition=0), busy=6,
                              preserved=3, recovered=3, dispatches=0))
        for row in self.rows:
            self.assertEqual(row["arms"]["transition"]["verified"], 3 if row["case"] == "undo" else 2)

    def test_cut_order_and_completeness(self):
        for panel in (self.rows[:-1], self.rows[::-1], self.rows + self.rows[:1],
                      self.rows[:1] + self.rows[:1] + self.rows[2:]):
            with self.assertRaises(AssertionError):
                replay.score(panel)

    def test_dual_process_measurements_require_real_timings_and_seeds(self):
        samples = {arm: list(range(1, 121)) for arm in ("known", "transition")}
        report = dict(seed=11, rows=self.rows, cpu_ns=samples, cold_ns=1, wall_ns=2,
                      own_kib=3, child_kib=4)
        self.assertEqual(replay.summarize(report, 11)["cost"]["known"]["95"], 114)
        for field, value in (("cold_ns", 2), ("child_kib", False), ("seed", 23),
                             ("own_kib", -1), ("cpu_ns", dict(samples, known=[1]*119))):
            with self.subTest(field=field), self.assertRaises(AssertionError):
                replay.summarize(dict(report, **{field: value}), 11)


class JournalTests(TestCase):
    def test_consistent_but_wrong_receipt_metadata_fails_against_the_journal(self):
        from dataclasses import replace
        from unittest.mock import patch
        settle = replay.settle

        def shifted(*args):
            result = settle(*args)
            return replace(result, confirmed_utc=result.confirmed_utc - 1)

        with patch.object(replay, "settle", shifted), self.assertRaisesRegex(AssertionError, "receipt"):
            replay.trial("written")
