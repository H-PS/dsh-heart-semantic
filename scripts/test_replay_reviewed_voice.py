from copy import deepcopy
from unittest import TestCase

from scripts import replay_reviewed_voice as study


class VoiceReplayTests(TestCase):
    def test_control_cases_require_both_pins_and_matching_defaults(self):
        result = study.panel(smoke=True)
        self.assertEqual(result["evidence"]["scenes"], 4)
        self.assertEqual(result["evidence"]["wrong"], {"catalog": 3, "revision": 1, "joint": 0})
        self.assertEqual(result["evidence"]["valid"], 1)

    def test_unknown_case_is_not_an_acceptance(self):
        with self.assertRaises(ValueError):
            study.trial("other", "daily", "joint")

    def test_false_counters_and_invalid_times_cannot_pass(self):
        run = study.panel(smoke=True)
        runs = [dict(run, seed=seed, cold_ms=10000., rss_kib=20000) for seed in study.SEEDS]
        doc = dict(study.SCOPE, inputs=study.files(), source_commit="f"*40, runs=runs)
        study.verify(doc, run["evidence"])
        for mutate in (lambda d: d.update(host="PASS"), lambda d: d["runs"].pop(),
                       lambda d: d["runs"][0].update(seed=True), lambda d: d["inputs"].clear(),
                       lambda d: d["runs"][0]["evidence"]["wrong"].update(joint=False),
                       lambda d: d["runs"][1].update(cold_ms=0)):
            changed = deepcopy(doc)
            mutate(changed)
            with self.assertRaises(ValueError):
                study.verify(changed,run["evidence"])
