"""Verify an actual local JSON.parse round trip and a precise rejection path."""
from unittest import TestCase
from unittest.mock import patch

from scripts import replay_gateway_cost_json as replay


class CostReplayTests(TestCase):
    def test_receipts_exact_and_controls_invariant_in_reverse(self):
        forward, costs = replay.measure(11, True, False)
        reverse, second = replay.measure(47, True, True)
        self.assertEqual(forward, reverse)
        for readings in (costs, second):
            replay.paired.verify_samples(readings, replay.samples(True))
        self.assertEqual(forward["repeats"], 0)
        self.assertEqual(len(forward["cases"]), 10)
        for key, item in forward["cases"].items():
            changes = item["changes"]
            self.assertFalse(changes["decimal"])
            if "near-" in key:
                self.assertEqual(changes["numbers"], ["cost_units", "known_partial"])
                self.assertFalse(changes["totals"])
            elif key.startswith("large_version"):
                self.assertEqual(changes["totals"], ["item.version"])
            elif key.startswith("large_"):
                self.assertIn("item.cost_units", changes["totals"])
            else:
                self.assertFalse(any(changes.values()))

    def test_previously_denied_cases_are_present(self):
        panel = list(replay.cases(False))
        self.assertEqual(len(set(panel)), 211)
        self.assertEqual(panel[:195], list(replay.base.panel(False)))
        self.assertEqual(sum(replay.base.expected(f, r) == "denied" for f, r in panel[:195]), 143)
        self.assertEqual(sum(replay.samples(False).values()), 633)

    def test_missing_decimal_or_released_denial_is_detected(self):
        with patch.object(replay, "export_cost", return_value=b"null"):
            with self.assertRaisesRegex(ValueError, "loss before"):
                replay.measure(11, True, False)
        with self.assertRaisesRegex(ValueError, "denied view"):
            replay.compare("denied", dict(numbers=b"null", totals=b"null", decimal=b"{}"),
                           dict(numbers=None, totals=None, decimal={}))
