"""The denominator is requests, not claims, receipt stages or hash seeds."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_feedback_group as study


class GroupComparison(TestCase):
    def test_calibration_has_both_live_and_retired_conflicts(self):
        result = study.worker(True)
        data = result["evidence"]
        self.assertEqual(data["cases"], 4)
        self.assertEqual(data["clean"], 47)
        self.assertEqual(data["conflicts"], {"display": 47, "operation": 26})
        self.assertEqual(data["wrong"], {"independent": 73, "visible": 67, "group": 0})
        self.assertEqual(data["restart_controls"], 43)
        self.assertEqual(data["rejected_rewrites"], 43)
        self.assertEqual(data["clean_equal"], 47)
        for arm in study.ARMS:
            self.assertEqual(result["resources"][arm]["samples"], 47)

    def test_locked_run_rejects_changed_counts_inputs_or_timing(self):
        doc = study.measure(True)
        study.verify(doc, True)
        for change in (lambda d: d.update(host="PASS"),
                       lambda d: d.update(source_commit="invalid"),
                       lambda d: d["inputs"].clear(),
                       lambda d: d["runs"][0]["evidence"]["wrong"].update(group=False),
                       lambda d: d["runs"][0]["evidence"]["wrong"].update(visible=66),
                       lambda d: d["runs"][0]["resources"]["group"].update(samples=46),
                       lambda d: d["runs"][0]["resources"]["visible"].pop("wall_p50_ms"),
                       lambda d: d["runs"][0]["resources"]["independent"].update(cpu_p95_ms=0),
                       lambda d: d["runs"][0].update(cold_total_ms=float("inf")),
                       lambda d: d["runs"][0].update(rss_kib=True),
                       lambda d: d["runs"].append(deepcopy(d["runs"][0]))):
            bad = deepcopy(doc)
            change(bad)
            with self.assertRaises(ValueError):
                study.verify(bad, True)
        with self.assertRaises(ValueError):
            study.verify(doc, False)
