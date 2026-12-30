"""Boundary and no-write checks for the scoring-only agreement projections."""
from copy import deepcopy
from unittest import TestCase

from scripts import history61 as trial
from s90_integrated.schema import ContractError


class Agreement(TestCase):
    def setUp(self):
        self.turns = [dict(text='🌧车窗有裂痕', speaker='A'), dict(text='修一下吧', speaker='B'),
                      dict(text='我修不好', speaker='A')]
        self.left, self.right = [0, 2, 4], [0, 5, 7]
        self.p, self.q = [1, 0, 1], [2, 1, 4]
        self.edges = [dict(predicate=p, role='theme', span=s, confidence=.8)
                      for p, s in ((self.p, self.left), (self.q, self.right), (self.q, self.left))]
        self.out = dict(candidates=[], argument_candidates=self.edges, triples=self.edges[:2],
                        events=[dict(predicate=a['predicate'], arguments=[a], source='speaker',
                                     status='unknown', quoted=False, hypothetical=False, negated=False,
                                     memory_eligible=False, unresolved=False) for a in self.edges[:2]])

    def test_change_is_read_only_and_strictly_uses_previous_theme(self):
        original = deepcopy(self.out)
        trial.check_decisions(self.turns, self.out)
        self.assertFalse(trial.proposed(self.turns, self.out, 'exact'))
        result = trial.project(self.turns, self.out, 'guard')
        self.assertEqual(self.out, original)
        self.assertEqual(result['triples'][1]['span'], self.left)
        self.assertEqual(result['events'][1]['status'], 'unknown')
        self.assertTrue(result['events'][1]['unresolved'])
        self.assertFalse(result['events'][1]['memory_eligible'])
        self.assertNotIn('consumer_views', result)
        self.out['argument_candidates'].pop()
        self.assertFalse(trial.proposed(self.turns, self.out, 'guard'))

    def test_invalid_witness_or_changed_topic_cannot_be_used(self):
        for prop in ('unresolved', 'negated', 'quoted', 'hypothetical', 'retracted', 'cancelled'):
            altered = deepcopy(self.out)
            altered['events'][0][prop] = True
            self.assertFalse(trial.proposed(self.turns, altered, 'resolved'), prop)
        for suffix in ('算了', '更正', '另外', '如果', '听说'):
            turns = deepcopy(self.turns)
            turns[1]['text'] += suffix
            self.assertFalse(trial.proposed(turns, self.out, 'guard'))
        self.turns[-1]['speaker'] = 'C'
        self.assertFalse(trial.proposed(self.turns, self.out, 'guard'))

    def test_no_overwrite_and_no_overlap(self):
        self.out['events'][1]['memory_eligible'] = True
        self.assertFalse(trial.proposed(self.turns, self.out, 'stem'))
        self.out['events'][1]['memory_eligible'] = False
        self.out['events'][1]['arguments'].append(dict(role='location', span=[0, 2, 3]))
        self.assertFalse(trial.proposed(self.turns, self.out, 'stem'))

    def test_fail_on_stale_duplicate_or_invalid_span(self):
        for args in (self.edges + self.edges, self.edges + [dict(self.edges[-1], confidence=float('nan'),
                                                               span=[0, 2, 3])]):
            with self.assertRaises(ValueError):
                trial.proposed(self.turns, dict(self.out, argument_candidates=args), 'stem')
        with self.assertRaises(ContractError):
            trial.proposed(self.turns, dict(self.out, argument_candidates=[dict(self.edges[0],
                                                                               span=[0, 1, 3])]), 'guard')
        with self.assertRaisesRegex(ValueError, 'stale'):
            trial.check_decisions(self.turns, dict(self.out, triples=[]))
        self.out['events'][0]['arguments'].append(self.edges[0])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            trial.check_decisions(self.turns, self.out)
