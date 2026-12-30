"""No weaker group may stand in for the final check."""
from unittest import TestCase
from unittest.mock import patch

from scripts.paired_projection import verify_samples


class GroupStudyTests(TestCase):
    def test_balanced_controls_and_isolated_faults(self):
        from scripts import replay_evolution_group as study
        proof, costs = study.measure(11, True, False)
        verify_samples(costs, study.counts(True))
        self.assertEqual(proof["controls"], 2)
        self.assertEqual(proof["attempts_per_arm"], 12)
        self.assertEqual(proof["published"], dict(private=12, snapshot=10, observed=2, group=0))
        self.assertEqual(len(proof["cases"]), 2)
        for case in proof["cases"]:
            self.assertEqual(case["size"], 2)
            self.assertEqual(case["revisions"], [1, 1, 2, 3])
            self.assertEqual(case["released"]["observed"], ["in_flight"])
            self.assertEqual(case["released"]["group"], [])
            self.assertNotIn("collision", case["released"]["snapshot"])
        self.assertEqual(study.measure(47, True, True)[0], proof)

    def test_skipping_the_last_read_changes_a_real_decision(self):
        from scripts import replay_evolution_group as study
        saved = study.invoke

        def bypass(arm, *args, **kwargs):
            return saved("observed" if arm == "group" else arm, *args, **kwargs)

        with patch.object(study, "invoke", bypass), self.assertRaisesRegex(ValueError, "in_flight"):
            study.measure(23, True, False)

    def test_samples_pin_the_panel_and_costs(self):
        from scripts import replay_evolution_group as study
        expected = study.counts(False)
        self.assertEqual(len(expected), 12)
        self.assertEqual(set(expected.values()), {10})
        with self.assertRaises(ValueError):
            verify_samples({}, expected)
