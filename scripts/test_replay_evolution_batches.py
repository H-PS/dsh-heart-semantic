"""The dense panel must count individual sources, not just the latest approval."""
import json
from unittest import TestCase
from unittest.mock import patch


class DenseReplay(TestCase):
    def test_smoke_pins_both_arrivals_and_rechecks_withdrawal(self):
        from scripts import replay_evolution_batches as study
        from scripts.paired_projection import verify_samples
        report, data = study.measure(11, True, False)
        self.assertEqual([(r["claims"], r["late"], r["parent_accepted"], r["nominations"])
                          for r in report["dense"]],
                         [(64, False, True, 63), (64, True, True, 1),
                          (65, False, False, 64), (65, True, False, 1)])
        self.assertEqual([r["prefixes"] for r in report["dense"]], [138, 138, 140, 140])
        self.assertEqual([r["rollback"] for r in report["dense"]], ["undo"]*4)
        self.assertEqual(report["controls"], 4)
        self.assertEqual(report["interrupted"]["index"], ["invalid evidence batch", "clock regression"])
        self.assertEqual(report["interrupted"]["batch"], [2, 3])
        self.assertEqual(len(report["negatives"]), 8)
        verify_samples(data, study.counts(True))
        data["65:1:batch"]["wall_ms"][0] = 0
        with self.assertRaisesRegex(ValueError, "invalid sample"):
            verify_samples(data, study.counts(True))

    def test_correct_size_cannot_hide_swapped_identity(self):
        from scripts import replay_evolution_batches as study
        rows = study.history(65, True)
        packet = study.observe(study.indexed.session(study.BatchedFeedbackEvolution), rows)
        packet = json.loads(json.dumps(packet))
        packet["pending"][0]["sources"][0] = "unrelated"
        with self.assertRaisesRegex(ValueError, "source drift"):
            study.verify_packet(packet, study.identities(rows), 1)

    def test_premature_nomination_cannot_hide_in_last_packet(self):
        from scripts import replay_evolution_batches as study
        rows = study.history(65, True)
        project = study.parent.project

        def injected(book, records, *args, **kwargs):
            packet = project(book, records, *args, **kwargs)
            if len(records) == 138:
                packet = dict(packet, pending=[{"sources": []}])
            return packet

        with patch.object(study.parent, "project", injected):
            with self.assertRaisesRegex(ValueError, "premature"):
                study.stepped(rows, True)
