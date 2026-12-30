from copy import deepcopy
from unittest import TestCase

from scripts import replay_governance as replay


class GovernancePanel(TestCase):
    def test_budget_refusal_cannot_charge_an_upstream_step(self):
        rows = replay.panel(True)
        rows["both"]["2/1/exhausted"]["reserved"][0] += 1
        with self.assertRaisesRegex(ValueError, "policy outcome drift"):
            replay.validate(rows, True)

    def test_order_source_receipt_and_scope_are_independently_checked(self):
        proof = replay.panel(True)
        self.assertEqual(proof, replay.panel(True, reverse=True))
        for case, field, wrong in (
                ("stop", "stamps", None), ("clean", "calls", ["node_1", "node_0"]),
                ("space", "state", "simulated_only"), ("unknown", "complete", 2),
                ("clean", "reserved", [True, True]), ("resume", "state", "outside rollout")):
            rows = deepcopy(proof)
            rows["both"]["2/1/" + case][field] = wrong
            with self.subTest(case=case), self.assertRaises(ValueError):
                replay.validate(rows, True)

    def test_missing_arbitrary_case_or_arm_is_not_evidence(self):
        rows = replay.panel(True)
        del rows["rollout"]["2/1/withdraw"]
        with self.assertRaisesRegex(ValueError, "scenarios"):
            replay.validate(rows, True)
        del rows["rollout"]
        with self.assertRaisesRegex(ValueError, "arms"):
            replay.validate(rows, True)

    def test_full_chain_positions_and_ablation_effects(self):
        self.assertEqual(len(set(replay.cases(False))), 143)
        for case, calls in (("outside", [3, 0, 3, 0]), ("resume", [3, 0, 3, 0]),
                            ("exhausted", [3, 3, 0, 0]), ("unknown", [2, 2, 2, 2]),
                            ("peer", [3, 3, 3, 3]), ("upgrade", [0, 0, 0, 0])):
            rows = [replay.exercise(arm, 3, 1, case) for arm in replay.ARMS]
            self.assertEqual([row["attempted"] for row in rows], calls)

        # Independent boundary check at the manager's ten-candidate limit.
        for arm in replay.ARMS:
            for index in range(10):
                for case in ("clean", "resume", "outside", "exhausted", "unknown", "upgrade"):
                    row = replay.exercise(arm, 10, index, case)
                    blocked = (case == "upgrade"
                               or case == "exhausted" and arm in ("budget", "both")
                               or case in ("outside", "resume") and arm in ("rollout", "both"))
                    steps = 0 if blocked else index + 1 if case == "unknown" else 10
                    self.assertEqual(row["calls"], [f"node_{i}" for i in range(steps)])
                    self.assertEqual(row["attempted"], steps)
                    self.assertEqual(row["complete"], steps - int(case == "unknown"))
                    if arm != "prior":
                        reserved = int(not blocked) + int(case == "exhausted")
                        self.assertEqual(row["reserved"], [reserved] * 10)

    def test_timing_uses_all_arms_and_distinct_legal_plans(self):
        rows, times = replay.measure(47, True, True)
        self.assertEqual(len(rows["both"]), 13)
        replay.paired.verify_samples(times, replay.counts(True))
