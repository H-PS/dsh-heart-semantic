"""Isolated checks for exact expected utilities and family separation."""
from itertools import combinations
from math import exp, log
from unittest import TestCase

from scripts.research_path14 import changes, decision, expected, splits


class RiskTest(TestCase):
    def test_set_utility_matches_exhaustive_pairs(self):
        paths = {p: {'s': (sum(p) - 2) / 3} for n in range(5) for p in combinations(range(4), n)}
        weights = {'s': 1.}
        masses = {p: exp(f['s']) for p, f in paths.items()}
        total = sum(masses.values())
        for p, actual in expected(paths, weights, 'set_f1').items():
            brute = sum(value * (2 * len(set(p) & set(q)) / (len(p) + len(q)) if p or q else 1.)
                        for q, value in masses.items()) / total
            self.assertAlmostEqual(actual, brute)

    def test_decisions_can_differ_on_the_same_lattice(self):
        # MAP chooses one. Each marginal < .5, but the pair maximizes expected F1.
        dist = {(): .2, (0,): .37, (1,): .33, (0, 1): .10}
        paths = {p: {'x': log(v)} for p, v in dist.items()}
        winners = {loss: set(decision(paths, {'x': 1.}, loss=loss))
                   for loss in ('exact', 'hamming', 'set_f1')}
        self.assertEqual(winners, {'exact': {0}, 'hamming': set(), 'set_f1': {0, 1}})

    def test_budget_and_extreme_scores(self):
        for loss in ('exact', 'hamming', 'set_f1'):
            with self.assertRaises(ValueError):
                expected({(0,): {}}, {}, loss)
            paths = {(): {}, (1,): {'x': 1.}, (2,): {'x': -1.}}
            self.assertEqual(decision(paths, {'x': 1e6}, loss=loss), {1: 1.})
            self.assertEqual(decision({(): {}}, {}, loss=loss), {})
        with self.assertRaises(ValueError):
            expected({(): {}, **{(i,): {} for i in range(256)}}, {}, 'exact')
        with self.assertRaises(ValueError):
            expected({(): {}}, {}, 'other')

    def test_geometry_change_counts(self):
        def events(*predicates):
            return dict(events=[dict(predicate=p) for p in predicates])
        old = events((0, 1, 2), (0, 4, 5))
        new = events((0, 0, 2), (1, 1, 2), (0, 3, 4))
        gold = events((0, 0, 2), (1, 1, 2), (0, 4, 5))
        self.assertEqual(changes([dict(gold=gold)], [old], [new]),
                         dict(new_tp=1, new_fp=1, lost_tp=1, replacement_tp=1, removed_fp=1))

    def test_each_family_is_held_once(self):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest('optional fitting stack')
        rows = [dict(family=i // 2, index=i) for i in range(24)]
        held = []
        for fit, test in splits(rows):
            self.assertFalse({r['family'] for r in fit} & {r['family'] for r in test})
            held.extend(test)
        self.assertCountEqual(rows, held)
