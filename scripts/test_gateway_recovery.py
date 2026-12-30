"""Offline restart comparison and real local process exits."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_gateway_recovery as replay


class RecoveryComparison(TestCase):
    def test_hard_exit_before_dispatch_and_after_effect_are_distinct(self):
        cuts = replay.crash_controls()
        self.assertEqual(cuts["reserved"]["effects"], [])
        self.assertEqual(cuts["first"]["effects"], ["first"])
        self.assertEqual(cuts["fallback"]["effects"], ["first", "second"])
        self.assertEqual(cuts["stopped"]["blocked"], ["second"])
        self.assertEqual(cuts["torn"], "refused")
        self.assertEqual(cuts["inherited"], "refused")
        self.assertEqual(cuts["settled"]["fee"], 5)
        self.assertEqual(cuts["cancel"]["status"], "cancelled")
        for key in ("reserved", "first", "fallback", "stopped"):
            self.assertEqual(cuts[key]["status"], "unknown")
            self.assertIsNone(cuts[key]["fee"])

    def test_four_calibrations_detect_interruption_and_unsubmitted_cancel(self):
        result = replay.compare(True)
        arms = result["evidence"]["arms"]
        self.assertEqual([arms[arm]["extra_replay_calls"] for arm in replay.ARMS], [4, 2, 0])
        self.assertEqual([arms[arm]["unknown_to_known"] for arm in replay.ARMS], [3, 2, 0])
        self.assertEqual(arms["reserved"]["budget_extra"], 0)
        self.assertEqual(arms["reserved"]["receipt_drift"], 0)
        self.assertEqual(arms["reserved"]["usage_drift"], 0)
        self.assertEqual(len(replay.panel(False)), 76)

    def test_scope_and_timing_corruption_are_rejected(self):
        doc = replay.measure(True)
        evidence = replay.recount(True)
        replay.verify(doc, True, evidence)
        for change in (lambda d: d.update(host="PASS"), lambda d: d.update(external_calls=False),
                       lambda d: d["inputs"].clear(), lambda d: d["runs"].clear(),
                       lambda d: d["runs"][0]["evidence"]["arms"]["reserved"].update(extra_replay_calls=False),
                       lambda d: d["runs"][0]["evidence"]["cuts"].clear(),
                       lambda d: d["runs"][0].update(seed=11.0),
                       lambda d: d["runs"][0]["resources"]["fresh"].update(samples=True),
                       lambda d: d["runs"][0]["resources"]["fresh"].update(cpu_p99_ms=0),
                       lambda d: d["runs"][0]["resources"]["fresh"].update(wall_p50_ms=float("inf"))):
            altered = deepcopy(doc)
            change(altered)
            with self.assertRaises(ValueError):
                replay.verify(altered, True, evidence)
        with self.assertRaises(ValueError):
            replay.verify(doc, False, evidence)
