"""The public predicate stage supplies UTF-16 proposals, not event frames."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, validate_span
from s90_lanes.integration import api as integration
from s90_lanes.predicate import api, predict_candidates


class CandidateRows(TestCase):
    def setUp(self):
        self.turns = [dict(speaker="甲", text="🧵我喜欢旅行。"),
                      dict(speaker="乙", text="🌿我也是。"),
                      dict(speaker="甲", text="𠀀请烧水。")]

    def test_public_routes_are_already_normalized_for_integration(self):
        before = deepcopy(self.turns)
        for route in ("a", "b", "ensemble", "boundary-integrated"):
            with self.subTest(route=route):
                # Include the low-scoring n-grams on the isolated B route.
                options = dict(route=route, threshold=0) if route == "b" else dict(route=route)
                rows = predict_candidates(self.turns, **options)
                self.assertTrue(rows)
                self.assertEqual(rows, integration._predicates(deepcopy(rows), self.turns))
                self.assertEqual(len({tuple(row["span"]) for row in rows}), len(rows))
                for row in rows:
                    self.assertEqual(set(row), {"span", "score", "kind", "evidence"})
                    self.assertEqual(row["span"], validate_span(row["span"], self.turns))
                    self.assertIsInstance(row["score"], float)
                    self.assertTrue(0 <= row["score"] <= 1)
                    self.assertIn(row["kind"], {"explicit", "state", "implicit", "ellipsis", "compound"})
                    self.assertIsInstance(row["evidence"], list)
                    self.assertTrue(all(isinstance(tag, str) for tag in row["evidence"]))
                self.assertEqual(self.turns, before)

    def test_explicit_none_uses_the_route_default(self):
        for route in ("a", "b", "ensemble", "boundary-integrated"):
            with self.subTest(route=route):
                self.assertEqual(predict_candidates(self.turns, route=route, max_candidates=None),
                                 predict_candidates(self.turns, route=route))

    def test_boundary_view_preserves_label_and_owns_its_lists(self):
        decoded = api.decode_boundary(self.turns)
        original = deepcopy(decoded)
        with patch.object(api, "decode_boundary", return_value=decoded):
            rows = predict_candidates(self.turns, route="boundary-integrated")
        self.assertIn(([0, 3, 5], "state"), [(r["span"], r["kind"]) for r in rows])
        reply = next(r for r in rows if r["span"] == [1, 3, 5])
        self.assertEqual(reply["kind"], "ellipsis")
        self.assertIn("antecedent:0:3:5", reply["evidence"])
        reply["span"][1] = 0
        reply["evidence"].clear()
        self.assertEqual(decoded, original)

    def test_malformed_candidates_do_not_cross_either_public_path(self):
        candidate = dict(span=[0, 3, 5], score=.75, kind="state", evidence=["lex"])
        for change in (dict(span=[0, 1, 5]), dict(span=[False, 3, 5]), dict(span=[0, 3, 3]),
                       dict(kind="mental"), dict(evidence="lex")):
            row = dict(candidate, **change)
            decoded = dict(predicate=row["span"], confidence=row["score"],
                           kind=row["kind"], evidence=row["evidence"])
            with self.subTest(route="a", change=change), patch.object(api, "_models") as models:
                models.return_value.score.return_value = [row]
                with self.assertRaises(ContractError):
                    predict_candidates(self.turns, route="a")
            with self.subTest(route="boundary", change=change), patch.object(
                    api, "decode_boundary", return_value=dict(candidates=[decoded])):
                with self.assertRaises(ContractError):
                    predict_candidates(self.turns, route="boundary-integrated")

    def test_scores_follow_the_same_normalization_as_the_integration_stage(self):
        for score in (True, float("nan"), float("inf"), -1.0, 1.5):
            row = dict(span=[0, 3, 5], score=score, kind="state", evidence=["lex"])
            with self.subTest(score=score), patch.object(api, "_models") as models:
                models.return_value.score.return_value = [row]
                actual = predict_candidates(self.turns, route="a")
                self.assertEqual(actual, integration._predicates([dict(row)], self.turns))
                self.assertIsInstance(actual[0]["score"], float)
