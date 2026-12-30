"""Independent counts for the condition sampling replay."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_agenda_runner as replay


class SchedulerEvidence(TestCase):
    def test_missing_input_drift_late_delivery_and_missing_run_are_detected(self):
        doc = replay.measure(smoke=True)
        replay.verify(doc, smoke=True)
        for edit in (lambda d: d["source_sha256"].clear(), lambda d: d.update(host="PASS"),
                     lambda d: d["runs"].clear(), lambda d: d["runs"][0].update(seed=11.0),
                     lambda d: d["runs"][0]["evidence"]["arms"]["bounded"].update(extra=False),
                     lambda d: d["runs"][0]["live"].update(delivered=3),
                     lambda d: d["runs"][0]["live"].update(lag_s=[0, 8]),
                     lambda d: d["runs"][0]["live"].update(cancelled=0),
                     lambda d: d["runs"][0]["costs_ms"]["names"].update(cpu=[1, 2, 1]),
                     lambda d: d["runs"][0].update(triples_per_second=float("nan"))):
            changed = deepcopy(doc)
            edit(changed)
            with self.assertRaises(ValueError):
                replay.verify(changed, smoke=True)

    def test_four_calibration_triples(self):
        result = replay.compare(smoke=True)
        self.assertEqual(result["evidence"]["cases"], 4)
        for arm, errors in (("names", 3), ("batch", 1), ("bounded", 0)):
            with self.subTest(arm=arm):
                observation = result["evidence"]["arms"][arm]
                self.assertEqual(observation["plain"], 4)
                self.assertEqual(observation["required"], 2)
                self.assertEqual(observation["extra"], errors)
        self.assertEqual(result["evidence"], replay.compare(smoke=True, reverse=True)["evidence"])
