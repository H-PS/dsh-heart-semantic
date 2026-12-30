from copy import deepcopy
from unittest import TestCase

from scripts import replay_reflection_recovery as study


class Recount(TestCase):
    def test_four_relation_calibration(self):
        summary = study.sample(True)
        totals = summary["evidence"]
        self.assertEqual(totals["cases"], 4)
        self.assertEqual(totals["valid_reads"], 60)
        self.assertEqual(totals["changed_views"], 4)
        self.assertEqual(totals["support_revivals"], 3)
        self.assertEqual(totals["refused"], {"same_length": 4, "short": 4, "expiry": 4, "stale": 4})
        self.assertEqual(totals["unsafe"], {"fresh": 12, "length_clock": 4, "pinned": 0})

    def test_corrupt_counts_and_costs_do_not_verify(self):
        runs = [study.sample(True)]
        for bucket, key, value in (("evidence", "valid_reads", 59),
                                   ("evidence", "support_revivals", True),
                                   ("pinned", "cpu_p95_ms", -1),
                                   ("fresh", "samples", 61)):
            altered = deepcopy(runs)
            altered[0][bucket][key] = value
            with self.assertRaises(ValueError):
                study.check_runs(altered, runs[0]["evidence"], 1)
