"""Correlate each simulation step independently of operation reuse."""
from unittest import TestCase

from .benchmark_receipts import CHANGES, POSITIONS, measure


class ReceiptPairs(TestCase):
    def test_stale_responses_stop_the_graph_and_isolate_the_unresolved_step(self):
        results = measure(1)
        self.assertEqual(results["pairs"], 32)
        for label in CHANGES:
            fresh = results["cases"][label + ".fresh"]
            self.assertEqual(fresh["status"], "simulated_only")
            self.assertEqual((fresh["completed"], fresh["regrant_calls"]), (3, 3))
            for index, position in enumerate(POSITIONS):
                with self.subTest(label=label, position=position):
                    case = results["cases"][label + "." + position]
                    self.assertEqual(case["status"], "unknown")
                    self.assertEqual((case["attempts"], case["completed"]), (index + 1, index))
                    self.assertEqual(case["downstream"], 0)
                    self.assertTrue(case["regrant_blocked"])
                    self.assertEqual(case["regrant_calls"], 0)
