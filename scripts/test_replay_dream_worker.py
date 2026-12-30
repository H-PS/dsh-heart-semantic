from copy import deepcopy
from unittest import TestCase


class BackgroundStudy(TestCase):
    def test_expected_coverage_and_stale_rejections(self):
        from scripts import replay_dream_worker as study
        self.assertEqual(len(list(study.panel())), 108)
        data = study.worker(smoke=True)
        self.assertEqual(data["evidence"]["coverage"], dict(empty=0, pair=12, planned=14, background=14))
        self.assertEqual(data["evidence"]["stale"], dict(blind=28, time=12, revision=4, background=0))
        self.assertEqual(data["evidence"]["valid"], dict.fromkeys(study.GATES, 4))
        for item in data["costs"].values():
            self.assertEqual(item["samples"], 4)

    def test_no_silent_loss_of_rows_or_metrics(self):
        from scripts import replay_dream_worker as study
        data = study.worker(smoke=True)
        proof = data["evidence"]
        study.verify(data, proof, 4)
        for edit in (lambda r:r["evidence"]["valid"].update(background=3),
                     lambda r:r["evidence"]["stale"].update(background=False),
                     lambda r:r["costs"]["background"].update(samples=3),
                     lambda r:r["costs"]["planned"].update(cpu=[1,3,2])):
            changed = deepcopy(data)
            edit(changed)
            with self.assertRaises(ValueError):
                study.verify(changed, proof, 4)

    def test_independently_check_r35_ids(self):
        from scripts import replay_dream_worker as study
        packet = study.sync(study.DreamSession(**study.BINDING), study.EVENTS)
        changed = study.json.loads(study.encode(packet))
        changed["candidates"][1]["id"] = changed["candidates"][0]["id"]
        with self.assertRaises(ValueError):
            study.inspect_packet(study.EVENTS, changed)

    def test_reject_impossible_timing_and_truncated_panel(self):
        from scripts import replay_dream_worker as study
        data = dict(study.worker(smoke=True), cold_ms=20, elapsed_ms=30000)
        proof = data["evidence"]
        study.verify_process(data, 11, proof, 4)
        for edit in (lambda r: r["evidence"]["rows"].pop(),
                     lambda r: r["evidence"]["deliveries"].pop(),
                     lambda r: r["costs"]["background"].update(wall=[30000]*3)):
            changed = deepcopy(data)
            edit(changed)
            with self.assertRaises(ValueError):
                study.verify_process(changed, 11, proof, 4)
