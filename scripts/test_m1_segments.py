"""Contract tests for the isolated M1 segment study."""
import unittest

from s90_integrated.schema import utf16_offsets
from scripts.m1_segments import SegmentModel, _family_fold, fit_model


class _Vectorizer:
    def transform(self, rows):
        return rows


class _Classifier:
    def decision_function(self, rows):
        return [2.0 if row.get("width:2") else -1.0 for row in rows]


class M1SegmentTests(unittest.TestCase):
    def test_top_three_paths_are_disjoint_and_deterministic(self):
        model = SegmentModel(2, _Vectorizer(), _Classifier(), {})
        first = model.top_paths("甲乙丙", top_k=3)
        second = model.top_paths("甲乙丙", top_k=3)
        self.assertEqual(first, second)
        for _, path in first:
            for left, right in path:
                self.assertLessEqual(right - left, 2)
            for (_, right), (left, _) in zip(path, path[1:]):
                self.assertLessEqual(right, left)

    def test_union_keeps_alternative_path_segments(self):
        model = SegmentModel(2, _Vectorizer(), _Classifier(), {})
        proposed = {tuple(row["span"]) for row in model.propose("甲乙丙")}
        self.assertIn((0, 2), proposed)
        self.assertTrue(proposed.issubset({(0, 1), (0, 2), (1, 2), (1, 3)}))

    def test_utf16_offsets_do_not_use_python_codepoint_offsets(self):
        offsets = utf16_offsets("🌊甲")
        self.assertEqual(offsets, [0, 2, 3])

    def test_fit_preserves_overlap_as_layered_training_evidence(self):
        row = {
            "family": "tiny",
            "turns": [{"speaker": "A", "text": "甲乙丙丁"}],
            "gold": {"events": [{
                "predicate": [0, 0, 1],
                "roles": {"theme": [0, 0, 2], "actor": [0, 1, 3]},
            }]},
        }
        model = fit_model([row])
        self.assertEqual(model.width, 2)
        self.assertEqual(model.overlap_turns, 1)

    def test_family_fold_is_stable(self):
        self.assertEqual(_family_fold("月报纠错"), _family_fold("月报纠错"))


if __name__ == "__main__":
    unittest.main()
