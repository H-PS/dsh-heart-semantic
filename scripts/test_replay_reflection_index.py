"""Matched histories and an intentionally broken eligibility decision."""
from unittest import TestCase
from unittest.mock import patch

from scripts import replay_reflection_index as replay
from scripts import audit_reflection_index as audit


class IndexReplayTests(TestCase):
    def test_reversed_panel_and_measured_order(self):
        first, costs = replay.measure(11, True, False)
        reverse, other = replay.measure(47, True, True)
        self.assertEqual(first, reverse)
        for series in (costs, other):
            replay.paired.verify_samples(series, replay.samples(True))
        self.assertEqual(len(first["views"])*3, sum(replay.samples(True).values()))
        self.assertEqual(sum(replay.samples(False).values()), (105+51+3*24)*3*12)

    def test_parent_substitution_cannot_pass_replay(self):
        class Unlinked(replay.StageReflection):
            def project(self, records, **opts):
                plain = [{k: v for k, v in r.items() if k != "parents"} for r in records]
                return super().project(plain, **opts)
        with patch.dict(replay.ENTRIES, indexed=Unlinked):
            with self.assertRaisesRegex(ValueError, "changed R73"):
                replay.measure(23, True, False)

    def test_dense_withdrawal_and_length_extremes(self):
        self.assertEqual([lost for lost, _ in audit.dense()], [1, 2, 3, 64, 128, 255])
        for stage in replay.PAIRS:
            for size in replay.LENGTHS:
                for mode in replay.LOSSES:
                    rows, now = replay.chain(stage, size, mode)
                    self.assertEqual(len(rows), size)
                    packet = audit.outcome(replay.IndexedReflection, rows, now)
                    self.assertEqual(len(packet["comparisons"]), 3 if mode == "retain" else 1)
                    case = packet["comparisons"][0]
                    self.assertEqual(case["status"], "disputed" if mode == "retain" else "mismatch")

    def test_ledger_covers_old_panel_and_both_comparators(self):
        self.assertTrue(set(replay.reference.files()) < set(replay.files()))
        self.assertEqual(len(replay.files()), len(set(replay.files())))
        self.assertEqual(len(list(replay.cases(False))), 228)
