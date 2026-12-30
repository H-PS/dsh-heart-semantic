import unittest

from scripts.replay_dreaming26 import _scenario


class DreamingEvidenceTests(unittest.TestCase):
    def test_replay_proves_isolation_and_rejection(self):
        evidence = _scenario()
        self.assertEqual(evidence["schema"], "heart.dreaming26.evidence.v1")
        self.assertEqual(len(evidence["resource_runs"]), 3)
        self.assertTrue(all(evidence["assertions"].values()))
        self.assertEqual(evidence["invalid_branch_rejections"], 3)


if __name__ == "__main__":
    unittest.main()
