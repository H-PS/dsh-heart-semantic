from copy import deepcopy
from unittest import TestCase

from scripts import replay_policy_progress as replay


class ProgressPanel(TestCase):
    def test_refused_plan_cannot_change_either_file(self):
        rows = replay.panel(True)
        rows["full"]["2/1/spent"]["book_changed"] = True
        with self.assertRaisesRegex(ValueError, "progress drift"):
            replay.validate(rows, True)

    def test_reversed_order_and_damage(self):
        rows = replay.panel(True, True)
        self.assertEqual(rows, replay.panel(True))
        for event, field, wrong in (("spent", "warm", 0), ("spent", "attempts", False),
                                    ("resume", "status", "simulated_only"), ("spare", "calls", []),
                                    ("dual", "attempts", 0), ("dual", "receipt", "confirmed")):
            changed = deepcopy(rows)
            changed["full"]["2/1/" + event][field] = wrong
            with self.subTest(event=event, field=field), self.assertRaises(ValueError):
                replay.validate(changed, True)
        del rows["usage"]["2/1/spent"]
        with self.assertRaisesRegex(ValueError, "cases"):
            replay.validate(rows, True)
        del rows["usage"]
        with self.assertRaisesRegex(ValueError, "arm"):
            replay.validate(rows, True)

    def test_arms_retain_distinct_information(self):
        self.assertEqual(len(set(replay.cases(False))), 132)
        for event, expected in (("unknown", [3, 3, 0, 0]), ("rejoin", [3, 3, 0, 0]),
                                ("cut", [3, 0, 3, 0]), ("other", [3] * 4),
                                ("disabled", [0] * 4), ("intact", [0] * 4)):
            rows = [replay.exercise(arm, 3, 1, event) for arm in replay.ARMS]
            self.assertEqual([r["attempts"] for r in rows], expected, event)
            if event == "unknown":
                self.assertEqual([r["warm"] for r in rows], [2] * 4)

    def test_uninstrumented_timings_only(self):
        rows, timing = replay.measure(11, True, False)
        replay.paired.verify_samples(timing, {"prior": 3, "full": 3})
        self.assertEqual(len(rows["prior"]), 4)
