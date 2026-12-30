"""Keep derivation and loss ablations separate from the independent controls."""
from unittest import TestCase
from unittest.mock import patch

from scripts import replay_reflection_lineage as replay


class LineageReplayTests(TestCase):
    def test_all_stages_have_positive_and_adverse_controls(self):
        proofs, costs = replay.measure(11, False, False)
        replay.paired.verify_samples(costs, replay.samples(False))
        self.assertEqual(len(proofs["controls"]), 105)
        cases = proofs["challenges"]
        self.assertEqual(len(cases), 51)
        for stage, roles in replay.PAIRS.items():
            panel = {k.split(":")[1]: v for k, v in cases.items() if k.startswith(stage + ":")}
            self.assertEqual(len(panel), 8 + int(len(roles) == 3))
            for name, values in panel.items():
                statuses = tuple(values[a]["status"] for a in replay.ARMS)
                if name == "alternative":
                    self.assertEqual(statuses, ("mismatch",) * 4)
                    self.assertNotIn(2, values["full"]["sources"])
                elif name in ("withdraw", "expiry", "revision", "merge"):
                    self.assertEqual(statuses, ("disputed", "disputed", "mismatch", "mismatch"))
                else:
                    decision = "match" if name == "agreement" else "mismatch"
                    self.assertEqual(statuses, (decision, "ambiguous", decision, "ambiguous"))

    def test_order_independence_and_witness_mutation(self):
        reference, _ = replay.measure(11, True, False)
        reverse, _ = replay.measure(47, True, True)
        self.assertEqual(reference, reverse)
        original = replay.lineage._lineage

        def leak(rows, links, active):
            live, _ = original(rows, links, active)
            return live, set()

        with patch.object(replay.lineage, "_lineage", leak):
            with self.assertRaisesRegex(ValueError, "unsupported independent"):
                replay.measure(23, True, False)
