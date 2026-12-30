"""Counterfactual checks for the last available observation."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import calibrate_agenda_catchup as replay
from s90_lanes import catchup_agenda as policy


class CalibrationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = replay.panel()

    def test_paired_observations_and_admissions(self):
        for arm, deliveries, samples in (("settled", 9, 9), ("catchup", 11, 12)):
            self.assertEqual(sum(row[arm]["count"] for row in self.rows.values()), deliveries)
            self.assertEqual(sum(len(row[arm]["seen"]) for row in self.rows.values()), samples)

    def test_refuse_unobserved_or_duplicate_delivery(self):
        for field, value in (("seen", [[10, ["first"]]]), ("count", 3), ("waits", [0])):
            row = deepcopy(self.rows["future"]["catchup"])
            row[field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                replay.validate("future", "catchup", row)

    def test_ablation_of_next_wake_guard_misses_original_delivery(self):
        with patch.object(policy, "_last_chance", return_value=True):
            early = replay.trial("slow", replay.CatchUpAgenda)
        self.assertEqual(early["observed"]["urgent"], ["expired", 13])
        self.assertEqual(self.rows["slow"]["settled"]["observed"]["urgent"], ["delivered_local", 12])
        with self.assertRaises(AssertionError):
            replay.validate("slow", "catchup", early)

    def test_equal_counts_do_not_excuse_wrong_recipient_or_time(self):
        for value in (["expired", 12], ["delivered_local", 12]):
            row = deepcopy(self.rows["future"]["catchup"])
            row["observed"]["second"] = value
            with self.assertRaises(AssertionError):
                replay.validate("future", "catchup", row)
