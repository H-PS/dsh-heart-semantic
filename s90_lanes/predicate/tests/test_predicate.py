"""Unit tests for the S90 predicate candidate lane."""
from __future__ import annotations

import math
import unittest

from s90_integrated.schema import ContractError, validate_span, utf16_offsets
from s90_lanes.predicate.api import (
    evaluate_dev,
    oracle_recall,
    predict_candidates,
    reset_models,
    threshold_scan,
)
from s90_lanes.predicate.data import SCENARIOS, load_split


class PredicateContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reset_models()

    def test_public_shape_and_utf16_validation(self):
        turns = [{"speaker": "A", "text": "😀请把门打开，再取回来。"}]
        rows = predict_candidates(turns)
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(set(row), {"span", "score", "kind", "evidence"})
            self.assertEqual(validate_span(row["span"], turns), row["span"])
            self.assertTrue(math.isfinite(row["score"]))
            self.assertGreaterEqual(row["score"], 0.0)
            self.assertLessEqual(row["score"], 1.0)
            self.assertIn(row["kind"], {"explicit", "state", "implicit", "ellipsis", "compound"})
            self.assertIsInstance(row["evidence"], list)

    def test_emoji_coordinate_is_utf16_not_codepoint(self):
        turns = [{"speaker": "A", "text": "😀请烧水。"}]
        rows = predict_candidates(turns, route="a")
        spans = {tuple(row["span"]) for row in rows}
        self.assertIn((0, 3, 4), spans)
        self.assertEqual(utf16_offsets(turns[0]["text"])[2], 3)

    def test_extension_b_character_keeps_surrogate_boundary_legal(self):
        turns = [{"speaker": "A", "text": "𠀀请烧水。"}]
        rows = predict_candidates(turns, route="a")
        burn = next(row for row in rows if row["span"] == [0, 3, 4])
        self.assertEqual(validate_span(burn["span"], turns), [0, 3, 4])
        self.assertEqual(utf16_offsets(turns[0]["text"])[1], 2)

    def test_bad_turns_are_rejected(self):
        with self.assertRaises(ContractError):
            predict_candidates([])
        with self.assertRaises(ContractError):
            predict_candidates([{"speaker": "A", "text": ""}])

    def test_routes_are_explicit_and_deterministic(self):
        turns = [{"speaker": "A", "text": "请留下来，再取回来。"}]
        a = predict_candidates(turns, route="a")
        b = predict_candidates(turns, route="b")
        self.assertNotEqual(a, b)
        self.assertEqual(a, predict_candidates(turns, route="a"))
        with self.assertRaises(ValueError):
            predict_candidates(turns, route="unknown")

    def test_max_candidates_and_threshold_validation(self):
        turns = [{"speaker": "A", "text": "我想去吃饭，然后整理房间，再取回来。"}]
        self.assertLessEqual(len(predict_candidates(turns, max_candidates=2)), 2)
        with self.assertRaises(ValueError):
            predict_candidates(turns, max_candidates=0)
        with self.assertRaises(ValueError):
            predict_candidates(turns, threshold=1.1)


class PredicatePhenomenonTests(unittest.TestCase):
    def _surfaces(self, turns, **kw):
        result = predict_candidates(turns, **kw)
        return {turns[span[0]]["text"][span[1] // 1:span[2] // 1] for span in []}, result

    def test_compound_direction_and_possible_complements(self):
        turns = [{"speaker": "A", "text": "我想留下来，取回来，做出来，但睡不着。"}]
        rows = predict_candidates(turns, route="a")
        text = turns[0]["text"]
        surfaces = {text[row["span"][1]:row["span"][2]] for row in rows}
        self.assertTrue({"留下来", "取回来", "做出来", "睡不着"}.issubset(surfaces))
        self.assertTrue(any(row["kind"] == "compound" for row in rows))

    def test_state_predicates_have_state_kind(self):
        turns = [{"speaker": "A", "text": "我担心天气，也喜欢这首歌。"}]
        rows = predict_candidates(turns, route="a")
        text = turns[0]["text"]
        states = {text[row["span"][1]:row["span"][2]]: row["kind"] for row in rows}
        self.assertEqual(states["担心"], "state")
        self.assertEqual(states["喜欢"], "state")

    def test_implicit_ba_and_resultative_evidence(self):
        turns = [{"speaker": "A", "text": "请把门打开，杯子摔了。"}]
        rows = predict_candidates(turns, route="a")
        implicit = [row for row in rows if row["kind"] == "implicit"]
        self.assertGreaterEqual(len(implicit), 2)
        evidence = {item for row in implicit for item in row["evidence"]}
        self.assertIn("implicit_cause", evidence)
        self.assertIn("resultative_event", evidence)

    def test_cross_turn_ellipsis_kind(self):
        turns = [{"speaker": "A", "text": "谁来收拾？"}, {"speaker": "B", "text": "我来。"}]
        rows = predict_candidates(turns, route="a")
        reply = [row for row in rows if row["span"][0] == 1]
        self.assertTrue(reply)
        self.assertTrue(any(row["kind"] == "ellipsis" for row in reply))
        self.assertTrue(any("cross_turn_ellipsis" in row["evidence"] for row in reply))

    def test_continuous_events_are_separate(self):
        turns = [{"speaker": "A", "text": "我先洗手，再做饭，最后出门。"}]
        rows = predict_candidates(turns, route="a")
        text = turns[0]["text"]
        surfaces = {text[row["span"][1]:row["span"][2]] for row in rows}
        self.assertIn("洗", surfaces)
        self.assertIn("做饭", surfaces)
        self.assertIn("出门", surfaces)

    def test_one_predicate_multiple_objects_is_not_duplicated(self):
        turns = [{"speaker": "A", "text": "我买了书和笔。"}]
        rows = predict_candidates(turns, route="a")
        text = turns[0]["text"]
        buy = [row for row in rows if text[row["span"][1]:row["span"][2]] == "买"]
        self.assertEqual(len(buy), 1)

    def test_open_class_single_character_verbs(self):
        turns = [{"speaker": "A", "text": "请拉一下窗帘，再烧水。"}]
        rows = predict_candidates(turns, route="a")
        text = turns[0]["text"]
        surfaces = {text[row["span"][1]:row["span"][2]] for row in rows}
        self.assertIn("拉", surfaces)
        self.assertIn("烧", surfaces)

    def test_no_duplicate_spans(self):
        turns = [{"speaker": "A", "text": "请取回来。"}]
        rows = predict_candidates(turns)
        spans = [tuple(row["span"]) for row in rows]
        self.assertEqual(len(spans), len(set(spans)))


class PredicateEvaluationTests(unittest.TestCase):
    def test_dataset_has_required_size_and_splits(self):
        self.assertGreaterEqual(len(SCENARIOS), 60)
        self.assertGreaterEqual(len(load_split("train")), 40)
        self.assertGreaterEqual(len(load_split("dev")), 15)
        self.assertGreaterEqual(len({row["family"] for row in SCENARIOS}), 10)

    def test_dev_candidate_recall_target(self):
        metrics = evaluate_dev()
        self.assertGreaterEqual(metrics["a"]["recall"], 0.90)
        self.assertGreaterEqual(metrics["ensemble"]["recall"], 0.90)

    def test_oracle_pool_recall(self):
        metrics = oracle_recall()
        self.assertGreaterEqual(metrics["a"]["oracle_recall"], 0.90)
        self.assertGreaterEqual(metrics["b"]["oracle_recall"], 0.95)
        self.assertGreaterEqual(metrics["ensemble"]["oracle_recall"], 0.95)

    def test_threshold_scan_contains_recall_precision_curve(self):
        scan = threshold_scan(route="a", thresholds=(0.3, 0.6, 0.9))
        self.assertEqual(len(scan), 3)
        self.assertEqual([row["threshold"] for row in scan], [0.3, 0.6, 0.9])
        self.assertTrue(all(0.0 <= row["precision"] <= 1.0 for row in scan))
        self.assertTrue(all(0.0 <= row["recall"] <= 1.0 for row in scan))
        self.assertGreaterEqual(scan[0]["recall"], scan[-1]["recall"])

    def test_route_comparison_is_not_identical(self):
        metrics = evaluate_dev()
        self.assertNotEqual(metrics["a"]["f1"], metrics["b"]["f1"])
        self.assertGreater(metrics["a"]["recall"], metrics["b"]["recall"])

    def test_every_public_score_is_finite(self):
        for row in predict_candidates([{ "speaker": "A", "text": "我想留下来并取回来。" }]):
            self.assertTrue(math.isfinite(row["score"]))


if __name__ == "__main__":
    unittest.main()
