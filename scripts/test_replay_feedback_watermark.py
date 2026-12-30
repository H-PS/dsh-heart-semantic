"""The loss of a host checkpoint is distinct from a failed complete read."""
from unittest import TestCase


class WatermarkStudyTests(TestCase):
    def test_four_calibration_traces_cover_both_kinds_of_loss(self):
        from scripts import replay_feedback_watermark as study
        report = study.worker(11, smoke=True)
        result = report["evidence"]
        self.assertEqual((result["cases"], result["controls"]), (4, 43))
        self.assertEqual(result["rebound"], {
            "complete": {"old": [43, 4, 0, 0], "replacement": [43, 43, 0, 0]},
            "partial": {"old": [43, 0, 43, 0], "replacement": [43, 43, 43, 0]}})
        self.assertEqual(result["continuations"], 172)
        self.assertEqual(result["denied_partial"], [43] * 4)
        self.assertEqual(result["exit_codes"], [51, 52, 51, 52])
        for kind in ("complete", "partial"):
            for arm in study.ARMS:
                self.assertEqual(report["metrics"][kind][arm]["samples"], 43)

    def test_metrics_and_evidence_are_bound_to_jobs_and_inputs(self):
        from copy import deepcopy
        from scripts import replay_feedback_watermark as study
        doc = study.measure(smoke=True)
        evidence = doc["runs"][0]["evidence"]
        study.verify(doc, evidence, smoke=True)
        for mutate in (
                lambda d, r: d.update(host="done"),
                lambda d, r: d.update(source_commit="short"),
                lambda d, r: d["inputs"].pop("s90_lanes/feedback.py"),
                lambda d, r: d["arms"].reverse(),
                lambda d, r: r.update(seed=23),
                lambda d, r: r.update(max_store_bytes=True),
                lambda d, r: r.update(rss_kib=-2),
                lambda d, r: r.update(cold_ms=0),
                lambda d, r: r["evidence"]["rebound"]["partial"]["old"].__setitem__(3, False),
                lambda d, r: r["evidence"].update(continuations=170),
                lambda d, r: r["metrics"].pop("partial"),
                lambda d, r: r["metrics"]["partial"].pop("length"),
                lambda d, r: r["metrics"]["complete"]["progress"].update(samples=44),
                lambda d, r: r["metrics"]["complete"]["last"].update(cpu_p95_ms=float("inf")),
                lambda d, r: r["metrics"]["complete"]["last"].update(wall_p99_ms=0.00001),
                lambda d, r: r["metrics"]["partial"]["replica"].update(per_second=0.000001)):
            altered = deepcopy(doc)
            mutate(altered, altered["runs"][0])
            with self.assertRaises(ValueError):
                study.verify(altered, evidence, smoke=True)
        with self.assertRaises(ValueError):
            study.verify(doc, evidence, smoke=False)

    def test_cannot_substitute_a_probe_without_applying_its_new_history(self):
        from unittest.mock import patch
        from scripts import replay_feedback_watermark as study
        project = study.projected

        def ignore(path, creation, rows, now, who="left", high=None):
            if high is not None and high != study.counts(rows):
                raise study.ContractError("omitted observation")
            return project(path, creation, rows, now, who, high)
        with patch.object(study, "projected", ignore), self.assertRaisesRegex(ValueError, "rollback"):
            study.worker(11, smoke=True)
