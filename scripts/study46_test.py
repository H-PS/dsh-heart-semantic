"""Run with python -B -m unittest scripts.study46_test."""
from itertools import product
from unittest import TestCase

from scripts.study46_consensus import ACTIONS, revise, signature
from s90_lanes.predicate import segments


class Consent(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='A', text='🍵去买菜')]
        self.pool = [dict(span=[0, a, b], kind='explicit', score=.8, evidence=[])
                     for a, b in [(2, 3), (3, 4), (4, 5), (2, 4), (3, 5), (2, 5)]]

    def test_disagreement_null_and_local_veto(self):
        old = {0, 1, 2}
        self.assertEqual(revise(self.pool, old, [{0, 1}, {1}], 'drop'), {0, 1})
        self.assertEqual(revise(self.pool, old, [{0, 1}, {1}], 'veto', {2}), old)
        self.assertEqual(revise(self.pool, old, [{0}, {4}], 'drop'), old)
        for action in ACTIONS:
            self.assertEqual(revise(self.pool, old, [set(), {0}], action), old)
            self.assertEqual(revise(self.pool, set(), [{0}, {0}], action), set())

    def test_adjacent_merge_split_and_boundary(self):
        self.assertEqual(revise(self.pool, {0}, [{1, 2}, {2}], 'add'), {0, 2})
        self.assertEqual(revise(self.pool, {0}, [{3}, {3}], 'add'), {0})
        self.assertEqual(revise(self.pool, {0}, [{3}, {3}], 'swap'), {3})
        self.assertEqual(revise(self.pool, {0, 1}, [{3}, {3}], 'swap'), {0, 1})
        self.assertEqual(revise(self.pool, {3}, [{0, 1}, {0, 1}], 'swap'), {3})
        self.assertEqual(revise(self.pool, {0}, [{3}, {5}], 'swap'), {0})

    def test_all_ordered_path_pairs_preserve_validity(self):
        [(members, paths)] = segments.lattice(self.turns, self.pool)
        for prior, first, second in product(map(set, paths), repeat=3):
            for action in ACTIONS:
                winner = revise(self.pool, prior, [first, second], action, {1})
                self.assertIn(tuple(i for i in members if i in winner), paths)
                self.assertEqual(bool(winner), bool(prior))
                self.assertEqual(winner, revise(self.pool, prior, [second, first], action, {1}))

    def test_combined_drop_add_and_split_votes(self):
        self.assertEqual(revise(self.pool, {0, 1, 2}, [{0}, {1}], 'drop_add'), {0, 1})
        self.assertEqual(revise(self.pool, {0}, [{1, 2}, {2}], 'drop_add'), {0, 2})
        self.assertEqual(revise(self.pool, {3}, [{1}, {1}], 'drop_add'), {3})
        with self.assertRaises(ValueError):
            revise(self.pool, {0}, [], 'drop_add')
        with self.assertRaises(ValueError):
            revise(self.pool, {0}, [{1}], 'refit')

    def test_replay_binds_risk_and_lattice_decisions(self):
        output = dict(events=[dict(predicate=[0, 2, 3], negated=False)], triples=[],
                      candidates=[dict(predicate=[0, 2, 3], evidence=[])])
        expected = signature([output])
        output['events'][0]['negated'] = True
        self.assertNotEqual(expected, signature([output]))
        output['events'][0]['negated'] = False
        output['candidates'][0]['evidence'].append('fusion:alternative')
        self.assertNotEqual(expected, signature([output]))
