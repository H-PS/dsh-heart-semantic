import unittest

from scripts.replay_proactive21 import _scenario


class ProactiveEvidenceTests(unittest.TestCase):
    def test_replay_has_independent_resource_runs_and_all_contract_witnesses(self):
        evidence = _scenario()
        self.assertEqual(evidence["schema"], "heart.proactive21.evidence.v1")
        self.assertEqual(len(evidence["resource_runs"]), 3)
        self.assertTrue(all(evidence["assertions"].values()))
        self.assertEqual(evidence["process_interruption"]["child_exit"], 23)
        self.assertEqual(evidence["queue"]["after_restart"], ["b_gated", "c_plain"])


if __name__ == "__main__":
    unittest.main()
