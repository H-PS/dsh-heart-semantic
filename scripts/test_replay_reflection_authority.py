"""Verify the restart panel independently of the timed arm order."""
from copy import deepcopy
from unittest import TestCase

from scripts import paired_projection as paired
from scripts import replay_reflection_authority as replay
from s90_lanes.test_reflection_stages import PAIRS


class RecoveryPanelTests(TestCase):
    def test_panel_and_costs_cover_each_family(self):
        panel = list(replay.cases(False))
        self.assertEqual(len(panel), 162)
        keys = {k for k, *_ in panel}
        self.assertEqual(len(keys), len(panel))
        for stage in PAIRS:
            for n in (7, 52, 256):
                self.assertEqual(sum(k.startswith(f"{stage}:{n}:") for k in keys), 9)
        self.assertEqual(sum(replay.samples(False).values()), 162 * (4 * replay.REPEATS + 1))

    def test_ablation_specific_losses_and_full_reverse(self):
        first, costs = replay.measure(11, True, False)
        second, other = replay.measure(47, True, True)
        for measured in costs, other:
            paired.verify_samples(measured, replay.samples(True))
        self.assertEqual(first, second)
        self.assertEqual(first["admitted_stale"], dict(parent=10, length_clock=2,
                                                        length_content=2, authority=0))
        self.assertEqual(first["accepted_current"], 8)

    def test_shared_false_rejection_or_unchanged_stale_output_is_detected(self):
        proof, _ = replay.measure(23, True, False)
        for key, row in proof["views"].items():
            broken = deepcopy(row)
            kind = key.split(":")[-1]
            if kind.startswith("current"):
                broken = dict.fromkeys(row)
            else:
                broken["authority"] = row["parent"]
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.check(kind, broken)

    def test_observation_survives_exit_only_after_commit_and_reread_stops_race(self):
        from scripts import audit_reflection_authority as audit
        result = audit.audit(True)
        self.assertEqual(result["late_release"], dict(full=0, without_reread=1))
        self.assertEqual(sorted(result["exits"]), ["memory:after", "memory:before", "memory:gap"])
        for key, facts in result["exits"].items():
            self.assertEqual(facts["old_accepted"], key.endswith(":before"))
            self.assertEqual(facts["current_accepted"], key.endswith(":after"))
            self.assertEqual(facts["after_retry"], "mismatch")
