"""Independent invariants for the stage-27 evidence replay."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import replay_evolution27 as replay


class EvolutionReplayTests(TestCase):
    def test_new_records_are_separate_and_do_not_replace_history(self):
        self.assertEqual(replay.OUTPUT.name, "EVOLUTION27-r35.json")
        with TemporaryDirectory() as temp:
            previous = Path(temp) / replay.OUTPUT.name
            previous.write_bytes(b"original")
            with patch.object(replay, "OUTPUT", previous), self.assertRaises(FileExistsError):
                replay.record(dict(source_sha256=replay.inputs(), source_commit=replay.head()))
            self.assertEqual(previous.read_bytes(), b"original")

    def test_input_change_during_replay_cannot_be_attested(self):
        with TemporaryDirectory() as temp:
            new = Path(temp) / "record.json"
            with patch.object(replay, "OUTPUT", new), self.assertRaisesRegex(ValueError, "changed"):
                replay.record(dict(source_sha256={}, source_commit=replay.head()))
            self.assertFalse(new.exists())

    def test_restore_panel_is_order_independent(self):
        result = replay.reconsiderations()
        self.assertEqual(result, replay.reconsiderations(reverse=True))
        self.assertEqual(result["cases"], 96)
        self.assertEqual(result["old_reoffered"], 0)
        self.assertEqual(result["new_reviews"], 16)
        self.assertEqual(result["blocked"], 80)
        self.assertEqual(result["verified_restore"], 96)
        self.assertEqual(result["fresh_publications"], 16)

    def test_four_controls_hold_and_clock_binding_changes_candidate(self):
        controls = replay.controls()
        self.assertEqual([item["revision"] for item in controls], [1, 1, 2, 1])
        self.assertEqual([item["candidates"] for item in controls], [0, 0, 1, 1])
        self.assertEqual([item["denied"] for item in controls], [False, False, False, True])
        self.assertEqual(controls, replay.controls(reverse=True))

    def test_all_withdrawal_orders_agree_with_independent_target(self):
        result = replay.lineage()
        self.assertEqual(result["prefixes"], 384)
        self.assertEqual(result["verified_restore"], result["prefixes"])
        self.assertEqual(result["expected_traits"], result["prefixes"])
        self.assertEqual(result["invalid_targets_accepted"], 0)
        self.assertEqual(result["last_states"], {"plain/normal": 96})

    def test_evidence_verifier_rejects_stale_or_rewritten_results(self):
        report = replay.measure()
        replay.verify(report)
        for mutate in (lambda r: r["controls"][1].update(revision=2),
                       lambda r: r["controls"][0].update(denied=0),
                       lambda r: r["resources"][0].update(seed=11.0),
                       lambda r: r["resources"][0].update(samples=120.0),
                       lambda r: r["resources"][0]["reconsiderations"].update(new_reviews=0),
                       lambda r: r["lineage"].update(invalid_targets_accepted=1),
                       lambda r: r["source_sha256"].clear(),
                       lambda r: r["resources"].pop(),
                       lambda r: r["resources"][0].update(p99_ms=0),
                       lambda r: r["resources"][0].update(replay_sha256="0"*64),
                       lambda r: r.update(host="PASS")):
            changed = deepcopy(report)
            mutate(changed)
            with self.assertRaises(ValueError):
                replay.verify(changed)
