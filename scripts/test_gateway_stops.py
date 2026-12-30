from copy import deepcopy
from unittest import TestCase

from scripts import replay_gateway_stops as replay


class GatewayComparison(TestCase):
    def test_calibration_counts_actual_calls_not_blocked_names(self):
        evidence = replay.compare(smoke=True)["evidence"]
        self.assertEqual(evidence["pairs"], 4)
        totals = evidence["arms"]
        self.assertEqual(totals["legacy"]["later_calls"], 3)
        self.assertEqual(totals["wrong_scope"]["later_calls"], 3)
        self.assertEqual(totals["bound"]["later_calls"], 0)
        self.assertEqual(totals["bound"]["accepted"], 3)
        self.assertEqual(totals["wrong_scope"]["rejected"], 4)
        self.assertEqual(evidence["preserved"], 3)
        self.assertEqual(evidence["prevented_by_depth"], {"3": 1})
        self.assertEqual(evidence["preserved_unknown_cost"], 2)
        for arm in totals.values():
            self.assertEqual(arm["unknown_cost"], 2)
            self.assertEqual(arm["duplicates"], 4)

    def test_missing_and_over_budget_are_not_calls(self):
        receipt, calls, _, _ = replay.exercise(("missing", "budget"), "failed", "bound")
        self.assertEqual(calls, ["third"])
        self.assertEqual((receipt["calls"], receipt["cost_units"], receipt["used_units"]), (1, 3, 2))
        self.assertEqual(receipt["blocked_fallbacks"], ["last"])
        self.assertEqual([attempt["status"] for attempt in receipt["attempts"]],
                         ["unavailable", "budget_exhausted", "failed"])

    def test_scope_counts_and_timing_must_be_verifiable(self):
        report = replay.measure(smoke=True)
        replay.verify(report, smoke=True)
        for change in (lambda row: row.update(host="PASS"), lambda row: row.update(external_calls=False),
                       lambda row: row["source_sha256"].clear(), lambda row: row["runs"].clear(),
                       lambda row: row["runs"][0]["evidence"]["arms"]["bound"].update(later_calls=1),
                       lambda row: row["runs"][0]["cpu_ms"].update(legacy=[1, 4, 2]),
                       lambda row: row["runs"][0].update(rss_kib=0)):
            altered = deepcopy(report)
            change(altered)
            with self.assertRaises(ValueError):
                replay.verify(altered, smoke=True)
        with self.assertRaises(ValueError):
            replay.verify(report)
