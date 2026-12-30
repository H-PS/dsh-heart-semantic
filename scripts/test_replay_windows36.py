from copy import deepcopy
from unittest import TestCase

from scripts import replay_windows36 as replay


class Windows(TestCase):
    def test_four_calibration_trajectories_distinguish_the_two_conditions(self):
        for arm, flags in {"parent": (1, 1, 1, 1), "instance": (1, 0, 1, 0),
                           "position": (1, 1, 0, 0), "both": (1, 0, 0, 0)}.items():
            test = replay.reuse_for(arm)
            for edit, accepted in zip(("same", "rebuilt", "moved", "rebuilt_moved"), flags):
                with self.subTest(arm=arm, edit=edit):
                    outcome = replay.case(test, ("level", "power", "mute"), 2, "stop", edit)
                    self.assertIs(outcome, bool(accepted))

    def test_unchanged_proofs_and_negative_controls(self):
        test = replay.reuse_for("both")
        for edit in replay.EDITS:
            with self.subTest(edit=edit):
                self.assertIs(replay.case(test, ("mute", "level", "power"), 1, "takeover", edit),
                              edit in {"same", "reordered", "unrelated"})

    def test_unknown_arm_cannot_fall_back_to_the_parent(self):
        with self.assertRaises(ValueError):
            replay.reuse_for("unknown")

    def test_results_must_include_the_complete_experiment(self):
        summary = replay.panel()
        self.assertEqual({k: v["unexpected"] for k, v in summary.items()},
                         dict(parent=216, instance=72, position=72, both=0))
        for row in summary.values():
            self.assertEqual((row["cases"], row["compatible"], row["missed"]), (984, 192, 0))
            self.assertEqual(row["rejected_old_objects"], 984 * 3)
        for field in ("cases", "compatible", "unexpected", "missed", "rejected_old_objects"):
            with self.subTest(field=field):
                tampered = deepcopy(summary)
                tampered["both"][field] = False
                with self.assertRaises(ValueError):
                    replay.validate_panel(tampered)

    def test_per_process_replay_ties_the_timing_to_each_arm_and_trace(self):
        sample = replay.worker(11, 0)
        replay.validate_worker(sample, 11, sample["panel"])
        for edit in ("missing", "infinite", "order", "trace", "count", "seed", "arm"):
            with self.subTest(edit=edit):
                changed = deepcopy(sample)
                row = changed["resources"]["both"]
                if edit == "missing":
                    del changed["resources"]["instance"]
                elif edit == "infinite":
                    row["p99_ns"] = float("inf")
                elif edit == "order":
                    row["cpu_p95_ns"] = row["cpu_p99_ns"] + 1
                elif edit == "trace":
                    changed["panel"]["instance"]["trace_sha256"] = "0" * 64
                elif edit == "count":
                    row["samples"] = 983
                elif edit == "seed":
                    changed["seed"] = 11.0
                else:
                    changed["resources"]["both"] = changed["resources"]["parent"]
                with self.assertRaises(ValueError):
                    replay.validate_worker(changed, 11, sample["panel"])
