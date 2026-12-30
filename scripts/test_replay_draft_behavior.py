from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import replay_draft_behavior as replay


class DraftComparison(TestCase):
    def test_seed_and_sample_count_must_be_recorded_as_integers(self):
        doc = replay.measure(smoke=True)
        run = doc["runs"][0]
        for record, values in ((run, dict(seed=False)), (run["resources"]["bound"], dict(samples=4.0))):
            with self.subTest(values=values), patch.dict(record, values), self.assertRaises(ValueError):
                replay.verify(doc, smoke=True)

    def test_drift_during_measurement_is_not_attributed_to_last_revision(self):
        initial = replay.inputs()
        later = dict(initial, changed="different")
        with patch.object(replay, "inputs", side_effect=[initial, later]), self.assertRaisesRegex(
                ValueError, "changed during replay"):
            replay.measure(smoke=True)

    def test_same_input_controls_and_late_draft_dispatch(self):
        result = replay.worker(smoke=True)
        self.assertGreater(result["cold_pas_ms"], 0)
        evidence = result["evidence"]
        self.assertEqual(evidence["pairs"], 4)
        self.assertEqual(evidence["closed"], 3)
        self.assertEqual(evidence["writes"], {"separate": 4, "bound": 1})
        self.assertEqual(evidence["pas_equal"], 4)
        self.assertEqual(evidence["generation_calls"], 0)
        self.assertEqual(replay.worker(smoke=True)["evidence"], evidence)

    def test_changed_effects_inputs_or_resources_fail_verification(self):
        doc = replay.measure(smoke=True)
        replay.verify(doc, smoke=True)
        for key, bad in (("closed", 2), ("pas_equal", 3), ("generation_calls", False),
                         ("trace_sha256", "a" * 64), ("writes", {"separate": 4, "bound": 0})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                changed = deepcopy(doc)
                changed["runs"][0]["evidence"][key] = bad
                replay.verify(changed, smoke=True)
        for key, bad in (("source_sha256", {}), ("host", "PASS"), ("runs", [])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.verify(dict(doc, **{key: bad}), smoke=True)
        with self.assertRaises(ValueError):
            replay.verify(dict(doc, runs=[dict(doc["runs"][0], cold_pas_ms=0)]), smoke=True)
        doc["runs"][0]["resources"]["bound"]["cpu_p95_ms"] = float("nan")
        with self.assertRaises(ValueError):
            replay.verify(doc, smoke=True)
