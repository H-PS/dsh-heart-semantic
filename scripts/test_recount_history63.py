"""Synthetic failure paths and conservative voting controls for the independent replay."""
from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from scripts import recount_history63 as audit


class Replay(TestCase):
    def setUp(self):
        self.p = (2, 0, 1)
        self.x = self.p, 'theme', (0, 2, 4)
        self.y = self.p, 'theme', (0, 4, 6)
        self.actor = self.p, 'actor', (1, 0, 1)
        self.turns = [dict(speaker='A', text='🌺地图画册'),
                      dict(speaker='B', text='我带着'),
                      dict(speaker='B', text='带')]
        self.frame = dict(memory_eligible=False, status='asserted', source='speaker',
                          quoted=False, hypothetical=False)
        self.options = [({'x': 1}, {}, {})]
        self.models = {k: {'x': -1} for k in (*audit.FEATURES, *audit.FOLDS)}

    def test_disjoint_keys_are_independently_checked(self):
        base = dict(id=1, family=1, turns=self.turns)
        other = dict(id=2, family=2, turns=[])
        audit.disjoint([base], [other])
        for field in base:
            with self.assertRaisesRegex(ValueError, 'partitions'):
                audit.disjoint([base], [dict(other, **{field: base[field]})])

    def test_archive_and_numeric_type_drift(self):
        with patch.dict(audit.HASHES, DIAG63='wrong'):
            with self.assertRaisesRegex(ValueError, 'DIAG63'):
                audit.archive('DIAG63', 'diagnose_history63.py')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            audit.check('count', dict(hit=1), dict(hit=True))

    def test_gold_capacity_respects_overlaps_and_shared_slot(self):
        group = [self.actor, (self.p, 'experiencer', (0, 0, 2)), self.x, self.y]
        self.assertEqual(audit.capacity(group, []), 2)
        self.assertEqual(audit.capacity(group, [(self.p, 'location', (0, 3, 5))]), 1)
        self.assertTrue(audit.feasible([self.x, (self.p, 'location', (0, 4, 5))]))

    def test_first_block_going_backwards_and_eligibility(self):
        turns = [dict(self.turns[0], text='据说有地图'), dict(self.turns[1], text='撤销'), self.turns[2]]
        frames = {self.p: self.frame, (1, 0, 1): dict(self.frame, retracted=True)}
        cues, veto = audit.signals(turns, frames)
        self.assertEqual(audit.reason(turns, frames, cues, veto, self.p, [self.x]), 'context_between_both')
        self.assertEqual(audit.reason(turns, frames, cues, veto, self.p, [self.actor]), 'context_origin_both')
        frames[self.p]['memory_eligible'] = True
        self.assertEqual(audit.reason(turns, frames, cues, veto, self.p, [self.x]), 'eligible')

    def test_no_drop_if_any_choice_ties_null(self):
        self.assertEqual(audit.drops(self.options + [({'x': 0}, {}, {})], self.models), set())
        self.models['fold3']['x'] = 0
        result = audit.drops(self.options, self.models)
        self.assertIn('unanimous', result)
        self.assertNotIn('stable', result)
        self.models['fold3']['x'] = -1
        self.models['slot']['x'] = 0
        result = audit.drops(self.options, self.models)
        self.assertNotIn('unanimous', result)
        self.assertIn('stable', result)

    def test_nonfinite_vote_and_duplicate_feature_rejected(self):
        self.models['both']['x'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            audit.drops(self.options, self.models)
        with self.assertRaisesRegex(ValueError, 'colliding'):
            audit.expand(({}, {'x': 1}, {'x': 1}), 'both')

    def test_swap_wins_over_pruning_only_for_unambiguous_witness(self):
        q = (1, 1, 2)
        frames = {self.p: self.frame, q: self.frame}
        witness = (q, 'theme', self.y[2])
        known = {self.p: (set(), {self.x}, 'open'), q: (set(), {witness}, 'open')}
        scene = [(self.x, {self.x: self.options[0], self.y: self.options[0]})]
        args = self.turns, frames, scene, (known, {self.y: dict(confidence=.1)}, {}, {}), self.models
        chosen = audit.decide(*args)
        self.assertEqual(chosen['joint'], {self.x: self.y})
        self.assertEqual(chosen['unanimous'], {self.x: None})
        self.assertEqual(chosen['mixed'], {})
        self.turns[1]['text'] = '我带带'
        frames[(1, 2, 3)] = self.frame
        chosen = audit.decide(*args)
        self.assertEqual(chosen['joint'], {self.x: None})
        self.assertEqual(chosen['swap'], {})

    def test_status_and_roles_must_match_same_predicate(self):
        gold = {self.p: dict(factuality='asserted')}
        frames = {self.p: self.frame}
        self.assertEqual(audit.joint_effect({self.y}, {self.x}, {self.y}, frames, gold, {self.p}),
                         dict(strict_and_status=0, gained=0, lost=0))
        self.assertEqual(audit.joint_effect({self.y}, {self.y}, set(), frames, gold, {self.p}),
                         dict(strict_and_status=0, gained=0, lost=1))

    def test_leave_one_family_out_uses_whole_group_and_changed_denominator(self):
        rows = dict(a=Counter(before=3, size=8, after=3, new_size=7),
                    b=Counter(before=0, size=2, after=0, new_size=2))
        summary = audit.family_effect(rows)
        self.assertEqual(summary['leave_one_out'], [0., round(6/7 - 6/8, 6)])
        self.assertEqual(summary['families_improved'], 1)
