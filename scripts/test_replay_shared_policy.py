from copy import deepcopy
from unittest import TestCase

from scripts import replay_shared_policy as replay


class SharedPanel(TestCase):
    def test_aborted_plan_cannot_charge_its_prefix(self):
        rows = replay.panel(True)
        rows["both"]["2/1/quota"]["after"][0] += 1
        with self.assertRaisesRegex(ValueError, "policy drift"):
            replay.validate(rows, True)

    def test_both_orders_and_damaged_evidence(self):
        rows = replay.panel(True, True)
        self.assertEqual(rows, replay.panel(True))
        for scenario, key, wrong in (("resume", "status", "simulated_only"),
                                     ("quota", "calls", ["node_0"]),
                                     ("unknown", "warm", 0),
                                     ("clean", "after", [True, True]),
                                     ("clean", "receipt", "confirmed")):
            altered = deepcopy(rows)
            altered["both"]["2/1/" + scenario][key] = wrong
            with self.subTest(scenario=scenario, key=key), self.assertRaises(ValueError):
                replay.validate(altered, True)
        del rows["prior"]["2/1/clean"]
        with self.assertRaisesRegex(ValueError, "scenario"):
            replay.validate(rows, True)
        del rows["prior"]
        with self.assertRaisesRegex(ValueError, "arms"):
            replay.validate(rows, True)

    def test_interventions_have_separate_effects(self):
        self.assertEqual(len(set(replay.cases(False))), 121)
        cases = {"stop": [3, 0, 3, 0], "cut": [3, 0, 3, 0], "restart": [3, 3, 0, 0],
                 "spare": [3] * 4, "unrelated": [3] * 4, "withdraw": [0] * 4, "local": [0] * 4}
        for case, attempts in cases.items():
            rows = [replay.exercise(a, 3, 0, case) for a in replay.ARMS]
            with self.subTest(case=case):
                self.assertEqual([r["attempted"] for r in rows], attempts)
                if case == "spare":
                    self.assertEqual(rows[-1]["after"], [2] * 3)

    def test_timing_counts_and_last_slot(self):
        rows, costs = replay.measure(11, True, False)
        replay.paired.verify_samples(costs, replay.counts(True))
        self.assertEqual(len(rows["both"]), 4)

    def test_recovery_controls_include_positive_same_generation_rollback(self):
        self.assertEqual(replay.recovery_control("intact"), ("plan exceeds shared budget", 0))
        for case in ("missing", "foreign"):
            self.assertEqual(replay.recovery_control(case), ("unavailable", 0))
        # This arm lacks an independent progress witness. It is deliberately
        # excluded from claims of protection against backup rollback.
        self.assertEqual(replay.recovery_control("restored"), ("simulated_only", 2))
