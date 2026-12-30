from unittest import TestCase

from s90_lanes.integration.history_eval import compare, panel


class PublicHistoryComparison(TestCase):
    def test_controls_and_daily_use_the_real_worker(self):
        for name, size in (("crossturn", 55), ("dev", 80)):
            report = compare(name)
            before, after = report["external_b"], report["candidate"]
            for arm in (before, report["history_only"], report["proposition_only"], after):
                self.assertEqual(arm["runtime"]["predictor_calls"], size)
                self.assertEqual(arm["samples"], size)
                self.assertGreater(arm["historical_role_hit"], 0)
                parts = arm["history_breakdown"]
                self.assertEqual(parts["spurious_predicate"] + parts["wrong_reference"],
                                 arm["historical_errors"])
                self.assertEqual(parts["absent_predicate"] + parts["missing_argument"] + parts["wrong_choice"],
                                 arm["historical_role_gold"] - arm["historical_role_hit"])
                self.assertEqual(parts["gained"] - parts["lost"],
                                 arm["historical_role_hit"] - before["historical_role_hit"])
            self.assertEqual(before["refused"], after["refused"])
            self.assertGreaterEqual(after["historical_role_hit"], before["historical_role_hit"])
            if name == "crossturn":
                self.assertEqual(before["historical_role_gold"], 34)
                self.assertLess(after["historical_errors"], before["historical_errors"])
                self.assertEqual(after["attribute_breakdown"], {})
            else:
                self.assertEqual(before["daily"]["samples"], 35)
                self.assertGreaterEqual(after["daily"]["role_precision"], before["daily"]["role_precision"])
                self.assertGreater(after["historical_role_hit"], report["proposition_only"]["historical_role_hit"])
                self.assertGreater(after["matched_status_accuracy"], report["history_only"]["matched_status_accuracy"])
                self.assertEqual(after["attribute_breakdown"]["source_span"]["absent_predicate"], 10)

    def test_public_repairs_improve_matched_claims_without_changing_predicate_selection(self):
        report = compare("train")
        before, after = report["external_b"], report["candidate"]
        self.assertFalse(report["independent_validation"])
        self.assertEqual(after["runtime"]["predictor_calls"], 200)
        self.assertEqual(before["predicate_hit"], after["predicate_hit"])
        self.assertEqual(before["refused"], after["refused"])
        self.assertGreater(after["matched_status_accuracy"], report["proposition_only"]["matched_status_accuracy"])
        self.assertGreater(after["source_span_accuracy"], before["source_span_accuracy"])
        for field, counts in after["attribute_breakdown"].items():
            previous = before["attribute_breakdown"][field]
            self.assertEqual(counts["correct"] - previous["correct"], counts["gained"] - counts["lost"])
            self.assertEqual(counts["absent_predicate"], previous["absent_predicate"])
            self.assertEqual(counts["correct"] + counts["incorrect"] + counts["absent_predicate"], counts["total"])
            self.assertEqual(round(counts["correct"] / counts["total"], 6), after[field + "_accuracy"])

    def test_only_fixed_public_panels(self):
        with self.assertRaises(ValueError):
            panel("not-a-public-panel")
