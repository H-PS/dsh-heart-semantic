"""Integrity checks for the inherited selection and null-slot experiments."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import research_slots16 as slots
from scripts import research_support16 as support
from s90_lanes.eval.dataset import read_rows
from s90_lanes.ranking import probability


class SlotTests(unittest.TestCase):
    def test_null_competition_and_invalid_supervision(self):
        data = [(1, {'signal': 1}, 1), (1, {'signal': -1}, 0), (2, {'signal': -1}, 0)]
        for method in slots.METHODS:
            w = slots.fit_slots(data, method)
            self.assertGreater(probability(w, data[0][1]), .5)
            self.assertLess(probability(w, data[1][1]), .5)
        for method, samples in (('other', data), ('binary', []), ('root', data[:1]),
                                ('equal', data + data[:1])):
            with self.assertRaises(ValueError):
                slots.fit_slots(samples, method)

    def test_auxiliary_masked_overlap_and_partial_runs_rejected(self):
        rows = read_rows('dev')[:1]
        aux = deepcopy(rows)
        for event in aux[0]['gold']['events']:
            event['arguments'] = [dict(role=k, span=v) for k, v in event.pop('roles').items()]
        with patch.object(slots, 'load', return_value=aux), self.assertRaisesRegex(ValueError, 'overlap'):
            slots.check_auxiliary(rows)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            slots.collect(rows, {'binary': ([], [])})

    def test_full_route_replay_and_unmatched_pool(self):
        rows = read_rows('dev')[:3]
        before = [support.competition_only(r['turns']) for r in rows]
        after = [support.live(r['turns']) for r in rows]
        study = support.inspect(rows, before, after)
        self.assertEqual(sum(study['old_not_selected'].values()),
                         support.summary(rows, before)['role_misses']['not_selected'])
        self.assertEqual(study['total']['roles'],
                         support.summary(rows, after)['role_misses']['not_selected'])
        after[0]['candidates'].pop()
        with self.assertRaisesRegex(RuntimeError, 'drift'):
            support.inspect(rows, before, after)

    def test_exchange_counts_all_overlapping_old_predicates_and_can_abstain(self):
        left, right, proposed = (0, 0, 1), (0, 1, 2), (0, 0, 2)
        argument = ('actor', (0, 2, 3))
        item = support.Proposal(proposed, 'occupied', .45, frozenset(), frozenset(),
                                frozenset({argument}), .2, (left, right), False)
        gold = {left: {argument}, right: {argument}}
        result = support.exchange(item, gold, gold)
        self.assertEqual((result['lost_tp'], result['added_fp'], result['net_tp']), (2, 1, -2))
        self.assertFalse(list(support.shortlist([item], allow_swap=False)))
        self.assertEqual(len(list(support.shortlist([item], allow_swap=True))), 1)
