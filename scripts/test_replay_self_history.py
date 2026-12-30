from copy import deepcopy
from unittest import TestCase

from scripts import replay_self_history as replay


class SelfHistoryReplay(TestCase):
    def test_calibration_includes_expiry_withdrawal_removal_and_upgrade(self):
        panel = replay.panel(True)
        self.assertEqual(len(panel), 4)
        marks = replay.seals(panel)
        result = replay.worker(panel, marks, 11)["evidence"]
        self.assertEqual(result["stale"], dict(fresh=4, position=3, pinned=0))
        self.assertEqual(result["legal"], 4)
        self.assertEqual(result["revived_permission"], dict(fresh=3, position=2, pinned=0))
        self.assertEqual(result["revived_experience"], dict(fresh=1, position=1, pinned=0))
        self.assertEqual(result["repartition"], dict(fresh=4, position=4, pinned=0))
        self.assertEqual(result["truncated"], dict(fresh=4, position=0, pinned=0))
        self.assertEqual(result["races_rejected"], 4)

    def test_wrong_parent_receipts_are_not_reissued_by_the_worker(self):
        panel = replay.panel(True)
        marks = replay.seals(panel)
        marks.reverse()
        with self.assertRaises(ValueError):
            replay.worker(panel, marks, 11)

    def test_reverse_replay_matches_without_reusing_a_recorded_score(self):
        panel = replay.panel(True)
        marks = replay.seals(panel)
        forward = replay.worker(panel, marks, 11)
        backward = replay.worker(panel[::-1], marks[::-1], 47)
        self.assertEqual(forward["evidence"], backward["evidence"])
        self.assertEqual(set(forward["cost"]), {"fresh", "position", "pinned", "checkpoint"})
        replay.validate_cost(forward, 4)
        for field, value in (("samples", True), ("cpu_p95_ms", -1),
                             ("wall_p99_ms", float("inf")), ("cpu_p50_ms", 1e7)):
            bad = deepcopy(forward)
            bad["cost"]["pinned"][field] = value
            with self.assertRaises(ValueError):
                replay.validate_cost(bad, 4)

    def test_report_cannot_change_the_witnesses_or_turn_simulation_into_host_evidence(self):
        doc = replay.measure(True)
        replay.verify(doc, True)
        for key, value in (("host", "RUN"), ("generation_calls", False), ("sources", {}),
                           ("runs", doc["runs"] * 2)):
            with self.assertRaises(ValueError):
                replay.verify(dict(doc, **{key: value}), True)
        changed = deepcopy(doc)
        changed["runs"][0]["evidence"]["stale"]["pinned"] = False
        with self.assertRaises(ValueError):
            replay.verify(changed, True)
