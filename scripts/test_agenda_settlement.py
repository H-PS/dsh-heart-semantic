"""Controls for recovery, including rejection by an over-restrictive arm."""
from copy import deepcopy
from unittest import TestCase


class SettlementStudy(TestCase):
    def test_panel_is_crossed_without_duplicate_cases(self):
        from scripts import replay_agenda_settlement as study
        cases = study.panel(False)
        self.assertEqual(len(set(cases)), len(cases))
        self.assertEqual([sum(c[0] == kind for c in cases) for kind in ("sample", "stop", "clock")],
                         [64, 8, 4])

    def test_four_cases_preserve_valid_work_and_count_before_retry(self):
        from scripts import replay_agenda_settlement as study
        data = study.worker(11, smoke=True)
        proof = data["evidence"]
        self.assertEqual(proof["late"], dict(single=4, sealed=0, volatile=1, settled=0))
        self.assertEqual(proof["blocked"], dict(single=0, sealed=1, volatile=0, settled=0))
        self.assertEqual(proof["preserved"], dict.fromkeys(study.ARMS, 4))
        self.assertTrue(all(m["samples"] == 4 for m in data["metrics"].values()))

    def test_evidence_loss_and_cost_drift_fail_verification(self):
        from scripts import replay_agenda_settlement as study
        data = study.worker(11, smoke=True)
        data.update(cold_ms=1, elapsed_ms=10000)
        proof = data["evidence"]
        study.verify(data, 11, proof, True)
        for mutate in (lambda x: x["evidence"]["rows"].pop(),
                       lambda x: x["evidence"]["late"].update(settled=False),
                       lambda x: x["evidence"]["preserved"].update(settled=3),
                       lambda x: x["metrics"]["sealed"].update(samples=3),
                       lambda x: x["metrics"]["settled"].update(cpu=[2, 1, 3]),
                       lambda x: x["metrics"]["volatile"].update(per_second=float("inf")),
                       lambda x: x.update(rss_kib=0)):
            changed = deepcopy(data)
            mutate(changed)
            with self.assertRaises(ValueError):
                study.verify(changed, 11, proof, True)

    def test_smoke_collects_the_child_start_marker(self):
        from scripts import replay_agenda_settlement as study
        run = study.spawn(11, True)
        self.assertNotIn("ready", run)
        self.assertGreater(run["cold_ms"], 0)
        self.assertLess(run["cold_ms"], run["elapsed_ms"])
        self.assertEqual(len(run["evidence"]["rows"]), 4)

    def test_clock_case_distinguishes_unknown_from_not_delivered(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from scripts import replay_agenda_settlement as study
        for task, expected in (("plain", "unknown task"), ("first", "not in local inbox")):
            for arm in study.ARMS:
                with self.subTest(arm=arm, task=task), TemporaryDirectory() as temp, study.ablate(arm):
                    row, _, _ = study.attempt(Path(temp), arm, ("clock", task, True))
                    self.assertEqual(row["refusal"], expected if arm == "single" else "pending mismatch")
                    self.assertEqual(row["late"], 2 if arm == "single" else 0)
