"""Independent gold counts and tamper checks for local late acceptance."""
import unittest
from unittest.mock import patch

from scripts import paired_projection as paired
from scripts import replay_gateway_acceptance as replay


class AcceptancePanelTests(unittest.TestCase):
    def test_panel_has_all_previous_deliveries_and_originals(self):
        cases = list(replay.panel(False))
        self.assertEqual(len(cases), len(set(cases)))
        self.assertEqual(len(cases), 211 + 7*7)
        self.assertEqual(cases[:211], list(replay.previous.panel(False)))
        self.assertEqual(len(replay.samples(False)), 6)

    def test_reverse_order_agrees_and_only_full_check_keeps_every_decision(self):
        first, costs, memory = replay.measure(11, True, False)
        last, other, peak = replay.measure(47, True, True)
        self.assertEqual(first, last)
        for timings, node in ((costs, memory), (other, peak)):
            paired.verify_samples(timings, replay.samples(True))
            replay.check_node(node, True)
        self.assertEqual(first["allowed"], 10)
        self.assertEqual(first["denied"], 1)
        self.assertEqual(first["invalid_accepted"], dict(parent=14, payload=12, progress=2, full=0))
        self.assertEqual(first["repeats"], 0)
        self.assertEqual(len(first["outcomes"]), 25)

    def test_failed_release_is_detected_per_scenario(self):
        with patch.object(replay.CostOffer, "accept", lambda self, raw, **kw: raw):
            with self.assertRaisesRegex(ValueError, "decision drift"):
                replay.measure(11, True, False)

    def test_missing_or_aliased_node_peak_is_invalid(self):
        for value in (None, True, 0, -1, 1.0, "12"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replay.check_node([value], True)
        for series in [1, 1], [], [1]:
            with self.assertRaises(ValueError):
                replay.check_node(series, False)

    def test_batch_costs_use_corresponding_traversals_without_summing_percentiles(self):
        names = ("node", *replay.ARMS)
        costs = {key: {"cpu_ms": [4, 8] if key == "node" else [1, 2, 5, 6],
                       "wall_ms": [9, 16] if key == "node" else [2, 3, 8, 10]} for key in names}
        report = replay.batches(costs, 2)
        for name in replay.ARMS:
            self.assertEqual(report[name]["cpu_ms"], [4+1+5, 8+2+6])
            self.assertEqual(report[name]["wall_ms"], [9+2+8, 16+3+10])
        costs["full"]["cpu_ms"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete traversal"):
            replay.batches(costs, 2)
