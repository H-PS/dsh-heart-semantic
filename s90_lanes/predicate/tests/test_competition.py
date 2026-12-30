"""Check interval replacement, unsupported additions, and observable degradation."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import validate_span
from s90_lanes.predicate.api import predict_candidates, predict_engine_candidates
from s90_lanes.predicate.competition import compete


def candidate(start, end, *, active=False):
    return dict(span=[0, start, end], kind='explicit', score=.85 if active else .4,
                evidence=[] if active else ['fusion:alternative'])


class CompetitionTests(unittest.TestCase):
    def setUp(self):
        self.turns = [dict(speaker='one', text='🍃跳舞后喝茶。')]
        self.pool = [candidate(2, 3, active=True), candidate(2, 4),
                     candidate(5, 6, active=True), candidate(6, 7)]

    def test_no_disjoint_additions_or_loss_by_abstention(self):
        prior = deepcopy(self.pool)
        with patch('s90_lanes.predicate.competition.probability', side_effect=[.1, .91, .1, .99]):
            output = list(compete(self.turns, self.pool, {}))
        self.assertEqual(self.pool, prior)
        self.assertEqual([item['span'] for item in output], [item['span'] for item in prior])
        self.assertEqual([item['score'] for item in output], [.1, .91, .85, .45])
        self.assertEqual([item['span'] for item in output if 'fusion:alternative' not in item['evidence']],
                         [[0, 2, 4], [0, 5, 6]])

    def test_empty_and_alternative_only_never_promoted(self):
        for pool in ([], [self.pool[1]]):
            result = list(compete(self.turns, pool, {'bias': 50}))
            self.assertTrue(all(item['score'] < .5 and 'fusion:alternative' in item['evidence']
                                for item in result))
        with self.assertRaises(ValueError):
            list(compete(self.turns, [], {}, mode='unknown'))

    def test_real_long_pool_is_deterministic_bounded_and_disjoint(self):
        turns = [dict(speaker=str(index % 3), text='🌧我说他又想去公园散步了。') for index in range(50)]
        pool = predict_engine_candidates(turns)
        self.assertEqual(pool, predict_engine_candidates(turns))
        self.assertLessEqual(len(pool), 192)
        self.assertEqual([item['span'] for item in pool], [item['span'] for item in predict_candidates(turns)])
        ends = {}
        for item in pool:
            turn, left, right = validate_span(item['span'], turns)
            self.assertIn('rank:competition', item['evidence'])
            if 'fusion:alternative' not in item['evidence']:
                self.assertLessEqual(ends.get(turn, 0), left)
                ends[turn] = right

    def test_weight_failure_visible_to_consumers(self):
        with patch('s90_lanes.predicate.competition.compete', side_effect=FileNotFoundError):
            result = decode_dialogue(self.turns, route='s90-engine')
        self.assertEqual(result['diagnostics']['predicate_decoder'], 'fallback')
        self.assertIn('predicate', result['diagnostics']['errors'])
        self.assertFalse(any(event['memory_eligible'] for event in result['events']))
