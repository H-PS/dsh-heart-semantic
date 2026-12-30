from unittest import TestCase
import json

from scripts.audit_m2_101 import audit, CHART


class RejectionTest(TestCase):
    def setUp(self):
        self.data = json.loads(CHART.with_name("M2-101.json").read_bytes())
        self.ref, self.runs = self.data["study"], self.data["resources"]

    def test_dev_rejection_and_accounting(self):
        gates = audit(self.ref, self.runs)
        self.assertEqual(gates, self.data["audit"])
        self.assertTrue(gates["predicate"]["primary_pass"])
        self.assertFalse(gates["joint"]["primary_pass"])
        for arm, v in gates.items():
            counts = self.ref["dev"][arm]["vs_pos"]["counts"]
            self.assertEqual([counts[k] for k in ("correct", "chart_hit", "selected_hit",
                                                 "extra_role_hit", "added_false_assertion")], [18, 5, 0, 0, 12])
            self.assertFalse(v["resource_pass"])

    def test_reject_mutated_or_duplicated_measurements(self):
        with self.assertRaisesRegex(ValueError, "three measurements"):
            audit(self.ref, self.runs[:2]+self.runs[:1])
        self.runs[0]["arms"]["pos"]["calls"] -= 1
        with self.assertRaisesRegex(ValueError, "incomplete"):
            audit(self.ref, self.runs)

    def test_reject_lost_safety_counts(self):
        self.ref["dev"]["joint"]["vs_pos"]["counts"]["added_false_assertion"] -= 1
        with self.assertRaisesRegex(ValueError, "family sums"):
            audit(self.ref, self.runs)
