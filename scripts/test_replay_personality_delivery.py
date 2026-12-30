"""Negative controls for the independently replayable delivery comparison."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_personality_delivery as replay
from scripts.replay_personality_epoch import distribution


class EvidenceTests(TestCase):
    def setUp(self):
        self.controls = dict(prefixes=4, trajectories=1, turns=2, life_uses=1,
                             continuation_sha256="x")
        samples = {arm: [[i, 20000+i+j, 10000+i+j] for i in range(4)]
                   for j, arm in enumerate(("parent", "delivery"))}
        costs = {arm: distribution([row[1:] for row in rows]) for arm, rows in samples.items()}
        self.run = dict(seed=11, elapsed_ms=100., rss_kib=1234, prefixes_per_s=40.,
                        samples=samples, costs=costs,
                        evidence=dict(matches=3, suppressed=4, identical_state=4, published=7,
                                      continuation_sha256="x", stale=["head", "domain", "busy"]))

    def check(self, run):
        replay.validate_run(run, self.controls, 11)

    def test_missing_or_misordered_attempts_are_detected(self):
        self.check(self.run)
        for key, value in (("stale", ["domain", "head", "head"]), ("published", 6),
                           ("matches", 2), ("continuation_sha256", "z")):
            bad = deepcopy(self.run)
            bad["evidence"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(bad)

    def test_missing_arm_wrong_seed_and_ordinal_alias_are_detected(self):
        self.check(self.run)
        for key, value in (("seed", 23), ("rss_kib", True), ("elapsed_ms", 0.), ("costs", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(dict(self.run, **{key: value}))
        for index, value in ((0, False), (0, 1), (1, -1), (2, 100_000_001)):
            bad = deepcopy(self.run)
            bad["samples"]["parent"][0][index] = value
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                self.check(bad)

    def test_recompute_even_off_percentile_input_and_scope(self):
        doc = dict(replay.SCOPE, source_commit="a"*40, sources={}, controls=self.controls,
                   runs=[self.run])
        replay.verify(doc, self.controls, {}, True)
        for bad in (dict(doc, generation_calls=1), dict(doc, runs=[]), dict(doc, host="live"),
                    dict(doc, source_commit="missing"), dict(doc, sources={"other": 1})):
            with self.assertRaises(ValueError):
                replay.verify(bad, self.controls, {}, True)
        altered = deepcopy(self.run)
        altered["costs"]["delivery"]["cpu_p99_ms"] += .001
        with self.assertRaisesRegex(ValueError, "cost mismatch"):
            self.check(altered)
