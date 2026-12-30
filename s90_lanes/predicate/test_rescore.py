"""Public controls for the optional train-only ranker and the shared dialogue budget."""
from copy import deepcopy
import unittest

from s90_integrated.schema import validate_span
from s90_lanes.predicate.api import predict_candidates
from s90_lanes.predicate.rescore import rescore
from s90_lanes.ranking import probability


class RankingTests(unittest.TestCase):
    def test_model_only_changes_scores_on_request(self):
        turns = [{"speaker": "A", "text": "🎈我给她寄了两箱橘子。"}]
        base = predict_candidates(turns)
        self.assertEqual(base, predict_candidates(turns, rerank=False))
        before = deepcopy(base)
        actual = predict_candidates(turns, rerank=True)
        self.assertEqual(actual, list(rescore(turns, base)))
        self.assertEqual(base, before)
        self.assertEqual([c["span"] for c in base], [c["span"] for c in actual])
        last_end = -1
        for c in actual:
            validate_span(c["span"], turns)
            self.assertIn("rank:predicate-v3", c["evidence"])
            if "fusion:alternative" in c["evidence"]:
                self.assertLessEqual(c["score"], .45)
            else:
                self.assertGreaterEqual(c["span"][1], last_end)
                last_end = c["span"][2]
        for options in (dict(route="a"), dict(route="b"), dict(fusion=False)):
            self.assertEqual(predict_candidates(turns, **options),
                             predict_candidates(turns, rerank=True, **options))

    def test_budget_does_not_starve_last_turn(self):
        turns = [{"speaker": "A", "text": "我跑步，买花，再去吃饭。"} for _ in range(50)]
        pool = predict_candidates(turns)
        self.assertLessEqual(len(pool), 192)
        self.assertEqual(set(range(50)), {c["span"][0] for c in pool})
        self.assertEqual([48, 49], [c["span"][0] for c in predict_candidates(turns, max_candidates=2)])
        self.assertEqual(len(pool), len({tuple(c["span"]) for c in pool}))

    def test_probability_is_bounded(self):
        self.assertEqual(probability({"bias": 0}, {"unseen": 1}), .5)
        self.assertGreater(probability({"bias": -1000}, {}), 0)
        self.assertLessEqual(probability({"bias": 1000}, {}), 1)
