"""TDD checks for strict86 predicate-bound gold frames and grouped folds."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "model86")]


def T(p, role, s):
    return {"predicate": list(p), "role": role, "span": list(s)}


class GoldBindingTests(unittest.TestCase):
    def setUp(self):
        import gold
        self.gold = gold

    def test_cross_predicate_pairs_are_not_invented(self):
        triples = [
            T((0, 4, 5), "actor", (0, 0, 1)), T((0, 4, 5), "theme", (0, 5, 9)),
            T((0, 10, 12), "actor", (0, 2, 3)), T((0, 10, 12), "theme", (0, 12, 15)),
        ]
        frames = self.gold.bind_turn_frames(triples, 0)
        self.assertEqual(frames, {
            ((0, 4, 5), (0, 0, 1), (0, 5, 9)),
            ((0, 10, 12), (0, 2, 3), (0, 12, 15)),
        })
        self.assertNotIn(((0, 4, 5), (0, 0, 1), (0, 12, 15)), frames)
        self.assertNotIn(((0, 10, 12), (0, 2, 3), (0, 5, 9)), frames)

    def test_actor_and_theme_are_not_swapped(self):
        triples = [
            T((0, 8, 10), "actor", (0, 0, 3)), T((0, 8, 10), "theme", (0, 5, 7)),
        ]
        frames = self.gold.bind_turn_frames(triples, 0)
        self.assertEqual(frames, {((0, 8, 10), (0, 0, 3), (0, 5, 7))})
        self.assertNotIn(((0, 8, 10), (0, 5, 7), (0, 0, 3)), frames)

    def test_historical_role_is_skipped_not_cross_bound(self):
        triples = [
            T((1, 4, 6), "actor", (0, 0, 2)), T((1, 4, 6), "theme", (1, 6, 9)),
        ]
        self.assertIsNone(self.gold.bind_turn_frames(triples, 1))

    def test_ambiguous_multiple_actors_or_themes_safely_skipped(self):
        triples = [
            T((0, 9, 11), "actor", (0, 0, 2)), T((0, 9, 11), "actor", (0, 3, 5)),
            T((0, 9, 11), "theme", (0, 11, 13)),
        ]
        self.assertIsNone(self.gold.bind_turn_frames(triples, 0))
        triples2 = [
            T((0, 8, 10), "actor", (0, 0, 2)),
            T((0, 8, 10), "theme", (0, 10, 12)), T((0, 8, 10), "theme", (0, 12, 14)),
        ]
        self.assertIsNone(self.gold.bind_turn_frames(triples2, 0))

    def test_missing_role_safely_skipped_but_no_event_is_empty(self):
        self.assertIsNone(self.gold.bind_turn_frames([T((0, 4, 6), "actor", (0, 0, 2))], 0))
        self.assertEqual(self.gold.bind_turn_frames([], 0), set())
        self.assertEqual(self.gold.bind_turn_frames([T((1, 4, 6), "actor", (1, 0, 2))], 0), set())

    def test_duplicate_identical_triple_is_deduped(self):
        triples = [
            T((0, 8, 10), "actor", (0, 0, 2)), T((0, 8, 10), "actor", (0, 0, 2)),
            T((0, 8, 10), "theme", (0, 10, 12)),
        ]
        self.assertEqual(self.gold.bind_turn_frames(triples, 0),
                         {((0, 8, 10), (0, 0, 2), (0, 10, 12))})


class GroupFoldTests(unittest.TestCase):
    def test_grouped_folds_keep_dialogues_together_and_deterministic(self):
        import gold
        groups = [f"d{i}" for i in range(7) for _ in range((i % 3) + 1)]
        folds = gold.assign_group_folds(groups, 5)
        self.assertEqual(len(folds), len(groups))
        self.assertEqual(folds, gold.assign_group_folds(groups, 5))
        by_group = {}
        for g, f in zip(groups, folds, strict=True):
            self.assertEqual(by_group.setdefault(g, f), f)
        self.assertTrue(set(folds).issubset(set(range(5))))


if __name__ == "__main__":
    unittest.main()
