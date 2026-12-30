from copy import deepcopy
import unittest

from scripts import replay_self_origin as replay


class OriginReplayTests(unittest.TestCase):
    def test_calibration_and_expected_failures(self):
        small = replay.panel(True)
        self.assertEqual(len(small), 4)
        result = replay.worker(small, 11)["evidence"]
        self.assertEqual(result["accepted"]["parent"], {"principal": 1, "lineage": 1})
        self.assertEqual(result["accepted"]["full"], {})
        self.assertEqual(result["controls"], 2)

    def test_ablations_localize_three_distinct_gaps(self):
        panel = replay.panel(False)
        run = replay.worker(panel, 23)
        evidence = run["evidence"]
        self.assertEqual(set(evidence["accepted"]["parent"]), {"principal", "lineage", "race"})
        for name, missing in (("principal", "lineage"), ("lineage", "principal"), ("entry", "race")):
            self.assertEqual(evidence["accepted"][name], {missing: evidence["cases"][missing]})
        self.assertGreaterEqual(evidence["controls"], 112)
        self.assertEqual(evidence["accepted"]["full"], {})
        self.assertEqual(evidence["false_experiences"]["full"], 0)
        self.assertGreater(evidence["false_experiences"]["parent"], 0)
        self.assertEqual(evidence["min_drop"], sum(evidence["cases"].values()) - max(evidence["cases"].values()))

    def test_record_rejects_changed_scope_counts_or_cost(self):
        doc = replay.measure(True)
        replay.verify(doc, True)
        for mutate in (
            lambda d: d.update(host="PASS"),
            lambda d: d["runs"].append(d["runs"][0]),
            lambda d: d["runs"][0]["evidence"]["accepted"]["full"].update(principal=1),
            lambda d: d["runs"][0]["cost"]["full"].update(cpu_p95_ms=-1.0),
            lambda d: d["runs"][0]["cost"]["full"].update(samples=True),
            lambda d: d["runs"][0].update(rss_kib=True),
        ):
            altered = deepcopy(doc)
            mutate(altered)
            with self.assertRaises(ValueError):
                replay.verify(altered, True)

    def test_same_length_recomputation_cannot_hide_a_missing_control(self):
        panel = replay.panel(False)
        self.assertEqual(len(panel), 180)
        run = replay.worker(panel, 11)
        e = run["evidence"]
        self.assertEqual(e["controls"], 120)
        self.assertEqual(e["cases"], dict(principal=32, lineage=16, race=12))
        self.assertEqual(e["false_experiences"], dict(parent=56, principal=16, lineage=28, entry=12, full=0))
        self.assertEqual(e["min_drop"], 28)
        with self.assertRaisesRegex(ValueError, "duplicate replay key"):
            replay.worker([panel[0], *panel[:-1]], 11)

    def test_check_detects_wrong_experience_even_when_number_matches(self):
        from unittest.mock import patch
        from s90_lanes.self_origin import OriginHistory

        original = OriginHistory.project

        def changed(self, *args, **kwargs):
            value = original(self, *args, **kwargs)
            return dict(value, permission="revoked")

        with patch.object(OriginHistory, "project", changed):
            with self.assertRaisesRegex(ValueError, "view drift"):
                replay.worker(replay.panel(True), 11)
