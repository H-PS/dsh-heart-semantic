from copy import deepcopy
from unittest import TestCase

from scripts import replay_reflection_sources as replay


class SourceComparison(TestCase):
    def test_one_pair_distinguishes_overclaim_and_overblocking(self):
        result = replay.compare(smoke=True)["evidence"]
        self.assertEqual(result["cases"], 4)
        self.assertEqual(result["counts"]["separate"]["overclaim"], 4)
        self.assertEqual(result["counts"]["leaf"]["overclaim"], 2)
        self.assertEqual(result["counts"]["global_root"]["overblock"], 2)
        self.assertEqual(result["counts"]["current"],
                         dict(supported=4, ambiguous=4, overclaim=0, overblock=0))
        self.assertEqual(result["restored_ambiguity"], 2)
        self.assertEqual(result["root_withdrawals"], 4)
        self.assertGreater(result["prefix_checks"], 40)

    def test_different_types_and_scope_controls(self):
        groups = list(replay.pairs(False))
        self.assertEqual(len(set(groups)), 30)
        self.assertTrue(all(left != right for left, right in groups))
        self.assertTrue(all((right, left) in groups for left, right in groups))

    def test_evidence_and_counts_cannot_diverge(self):
        doc = replay.measure(smoke=True)
        replay.verify(doc, smoke=True)
        for change in (lambda d: d["runs"].clear(), lambda d: d.update(host="PASS"),
                       lambda d: d["runs"][0]["evidence"].update(prefix_checks=0),
                       lambda d: d["runs"][0]["evidence"]["counts"]["current"].update(overclaim=1),
                       lambda d: d["runs"][0].update(cpu_ms=[1.0, 0.5, 2.0]),
                       lambda d: d["source_sha256"].clear()):
            bad = deepcopy(doc)
            change(bad)
            with self.assertRaises(ValueError):
                replay.verify(bad, smoke=True)
        with self.assertRaises(ValueError):
            replay.verify(doc, smoke=False)
