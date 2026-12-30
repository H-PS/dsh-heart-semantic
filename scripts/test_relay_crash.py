from unittest import TestCase

from scripts import replay_relay_crash as crash
from scripts import replay_relay_history as history


class CrashTests(TestCase):
    def test_reader_rebuilds_after_ungraceful_exit(self):
        for sample in ((0, 1, True, "peer"), (1, 0, False, "reader")):
            result = crash.story(*sample)
            self.assertEqual(result["writer_exit"], 73)
            self.assertEqual(result["continued"], history.attempt(*sample[:3], "continuous", sample[3])[0])
            self.assertFalse(result["continued"]["replayed"])
            self.assertFalse(result["continued"]["revised_edit"])
            self.assertTrue(result["continued"]["fresh_edit"])
            self.assertEqual(result["altered"], "wrong draft relay checkpoint")

    def test_boundary_failures_do_not_recover_or_lose_the_old_head(self):
        for case, reason in (("advanced", "superseded draft delivery"),
                             ("missing_profile", "wrong draft relay profile prefix")):
            with self.subTest(case=case):
                row = crash.story(0, 0, True, "reader", fault=case)
                self.assertEqual(row["refusal"], reason)
                self.assertEqual(row["writer_exit"], 74 if case == "advanced" else 73)
                self.assertEqual(row["head"], 4 if case == "advanced" else 3)
                self.assertEqual(row["repaired"], case == "missing_profile")

    def test_reexport_requires_exact_current_clock_and_original_evidence(self):
        from s90_lanes.integration.focus_checkpoint import _encode
        from s90_lanes.draft_relay import _encode as outer

        def sample(time, ids):
            report = _encode(dict(watermark=time, prefix="same")).decode()
            return outer(dict(pas=dict(report=report), text_only_ids=ids))

        before = sample(10.0, ["edit"])
        self.assertTrue(crash.matches(before, before, 10.0))
        self.assertTrue(crash.matches(before, sample(11.0, ["edit"]), 11.0))
        self.assertFalse(crash.matches(before, sample(9.0, ["edit"]), 9.0))
        self.assertFalse(crash.matches(before, sample(11.0, []), 11.0))
        self.assertFalse(crash.matches(before, sample(11.0, ["edit"]), 12.0))

    def test_checks_actual_fingerprints_boundary_causes_and_counts(self):
        from copy import deepcopy
        sample = (0, 0, True, "reader")
        pair = history.attempt(*sample[:3], "continuous", sample[3])[0]
        row = dict(writer_exit=73, continued=pair, altered="wrong draft relay checkpoint")
        failures = dict(advanced=dict(refusal="superseded draft delivery", writer_exit=74, head=4, repaired=False),
                        missing_profile=dict(refusal="wrong draft relay profile prefix", writer_exit=73,
                                             head=3, repaired=True))
        self.assertEqual(crash.score([row], [pair], failures)["matched"], 1)
        for key, value in (("replayed", True), ("decisions", "changed"), ("fresh_edit", False)):
            bad = deepcopy(row)
            bad["continued"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                crash.score([bad], [pair], failures)
        for case, field, value in (("advanced", "writer_exit", 73), ("advanced", "head", 3),
                                   ("missing_profile", "repaired", 1), ("missing_profile", "refusal", "")):
            bad = deepcopy(failures)
            bad[case][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                crash.score([row], [pair], bad)
        with self.assertRaises(ValueError):
            crash.score([], [pair], failures)
