from copy import deepcopy
from unittest import TestCase

from scripts import replay_dream_lineage as replay


class DreamLineageReplayTests(TestCase):
    def test_paired_edits_distinguish_binding_from_support(self):
        parent = replay.sources()[replay.MODULE] == replay.PARENT_HASH
        evidence, costs = replay.compare(parent)
        self.assertEqual(replay.compare(parent, reverse=True)[0], evidence)
        self.assertEqual(evidence["comparisons"], 78)
        self.assertEqual(evidence["required"], 30)
        self.assertEqual(evidence["missed"], {"parent": 22, "binding": 10, "observed": 22 if parent else 0})
        self.assertEqual(evidence["changes"]["shared"]["binding"], ["association", "recombination"])
        self.assertEqual(evidence["changes"]["actor"]["parent"], [])
        self.assertEqual(len(costs["cpu"]), 26)

    def test_invalid_measurements_or_missing_witnesses_fail(self):
        reference = {"unexpected": 0, "rejected": 2}
        runs = [dict(seed=s, samples=260, evidence=reference.copy(), rss_kib=100, projections_per_second=1,
                     costs_ms={"cpu": [1, 2, 3], "wall": [1, 2, 4]}, cold_total_ms=500) for s in replay.SEEDS]
        doc = dict(schema="s90.dream.lineage.v1", source_sha256={}, host="NOT_RUN",
                   runs=runs, source_commit="a"*40)
        replay.verify(doc, reference, {})
        for change in (dict(seed=11.0), dict(samples=259), dict(evidence={"unexpected": False, "rejected": 2}),
                       dict(projections_per_second=float("inf")), dict(cold_total_ms=True), dict(rss_kib=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                invalid = deepcopy(doc)
                invalid["runs"][0].update(change)
                replay.verify(invalid, reference, {})
        with self.assertRaises(ValueError):
            replay.verify(dict(doc, runs=runs[:-1]), reference, {})
        with self.assertRaises(ValueError):
            replay.verify(doc, reference, {"input": "changed"})
