"""Lattice invariants, independent of fitted coefficients."""
from copy import deepcopy
import unittest

from s90_lanes.predicate.segments import decide, lattice, rerank


def proposal(left, right, active=False):
    return dict(span=[0, left, right], score=.8 if active else .4, kind='explicit',
                evidence=[] if active else ['fusion:alternative'])


def active(rows):
    return [item['span'] for item in rows if 'fusion:alternative' not in item['evidence']]


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.turns = [dict(speaker='a', text='🍀跳舞，喝茶。')]
        self.pool = [proposal(2, 3, True), proposal(2, 4), proposal(3, 4), proposal(5, 6)]
        self.model = dict(prior=False, structure=True, weights={'count': 2.})

    def test_disjoint_paths_and_non_bmp_offsets(self):
        parts = list(lattice(self.turns, self.pool))
        self.assertEqual(len(parts), 2)
        self.assertEqual(set(parts[0][1]), {(), (0,), (1,), (2,), (0, 2)})
        self.assertEqual(parts[0][1][(0, 2)]['gap:0'], 1)
        self.assertEqual(parts[0][1][(1,)]['last_char:舞'], 1)
        self.assertEqual(set(parts[1][1]), {(), (3,)})
        self.assertEqual(decide(parts[0][1], {}), {})
        self.assertEqual(decide(parts[0][1], {'count': 1000}), {0: 1., 2: 1.})

    def test_empty_clause_only_preserves_pool_and_first_decision(self):
        before = deepcopy(self.pool)
        result = rerank(self.turns, self.pool, self.pool, self.model, policy='empty')
        self.assertEqual(result[:3], before[:3])
        self.assertEqual(active(result), [[0, 2, 3], [0, 5, 6]])
        self.assertIn('rank:segment', result[3]['evidence'])
        self.assertEqual(self.pool, before)
        self.assertEqual(len(result), len(before))

    def test_overlap_outside_han_run(self):
        turns = [dict(speaker='a', text='A跳舞')]
        pool = [proposal(0, 2, True), proposal(1, 2), proposal(2, 3)]
        self.assertEqual(active(rerank(turns, pool, pool, self.model)), [[0, 0, 2], [0, 2, 3]])

    def test_structure_and_prior_ablations(self):
        _, paths = next(lattice(self.turns, self.pool, structure=False, prior=False))
        self.assertEqual(paths[()], {'count': 0})
        self.assertTrue({'seed', 'origin:fusion:alternative', 'size:2', 'gap:0'}.isdisjoint(paths[0, 2]))

    def test_budget(self):
        turns = [dict(speaker='a', text='甲乙丙丁戊己庚辛壬')]
        pool = [proposal(i, i + 1) for i in range(9)]
        self.assertEqual(len(next(lattice(turns, pool[:8]))[1]), 256)
        with self.assertRaises(ValueError):
            list(lattice(turns, pool))

    def test_invalid_input(self):
        for bad in ([proposal(1, 3)], [proposal(2, 3)] * 2):
            with self.assertRaises(ValueError):
                list(lattice(self.turns, bad))
        with self.assertRaises(ValueError):
            rerank(self.turns, self.pool, self.pool[::-1], self.model)
        with self.assertRaises(ValueError):
            rerank(self.turns, [], [], self.model, policy='new')

class EngineSegmentTests(unittest.TestCase):
    def test_active_seed_preservation_and_empty_clause_only(self):
        from s90_lanes.predicate.api import predict_competition_candidates, predict_engine_candidates
        for text in ['🌊我查了班次，路灯亮了。', '𠀀甲，刚出门。', '今天地板干净。']:
            turns = [dict(speaker='a', text=text)]
            reference = predict_competition_candidates(turns)
            actual = predict_engine_candidates(turns)
            for old, new in zip(reference, actual, strict=True):
                self.assertEqual(old['span'], new['span'])
                if 'fusion:alternative' not in old['evidence']:
                    self.assertEqual(old, new)

    def test_missing_model_blocks_eligibility_and_default_unchanged(self):
        from unittest.mock import patch
        from s90_integrated import decode_dialogue
        from s90_lanes.ranking import coefficients
        turns = [dict(speaker='a', text='我吃了苹果。')]
        baseline = decode_dialogue(turns)
        def missing(name):
            if name == 'segments':
                raise FileNotFoundError
            return coefficients(name)
        with patch('s90_lanes.ranking.coefficients', side_effect=missing):
            degraded = decode_dialogue(turns, route='s90-engine')
            self.assertEqual(baseline, decode_dialogue(turns))
        self.assertIsNone(degraded['diagnostics']['segment_decoder'])
        self.assertIn('predicate', degraded['diagnostics']['errors'])
        self.assertFalse(any(e.get('memory_eligible') for e in degraded['events']))
        actual = decode_dialogue(turns, route='s90-engine')
        self.assertEqual(actual['diagnostics']['segment_decoder'], 'rank:segment-empty')
        from s90_lanes.integration.api import ENGINE_VERSION
        self.assertEqual(actual['engine_version'], ENGINE_VERSION)
        self.assertEqual(actual['provenance']['artifact'], ENGINE_VERSION)
