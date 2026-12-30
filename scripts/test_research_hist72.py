"""Regression tests for the interrupted dev-only graph study."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import research_hist72 as study
from scripts.audit_hist72 import inspect, ROUTES, analyze_dialogue, digest


class MentionGraph(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='A', text='四组的周报你看过吗？'),
                      dict(speaker='B', text='扫了一眼。')]
        self.out = analyze_dialogue(self.turns, ROUTES['1.16.0'])
        self.prior = study.aligned(self.turns, self.out)
        self.edits = study.graph(self.turns, self.out, self.prior)

    def test_paired_repair_uses_future_reply_but_answer_is_one_way(self):
        before = digest([self.out, self.prior])
        pair, answer = [study.project(self.turns, self.prior, self.edits, arm)
                        for arm in ('pair', 'answer')]
        for view in (pair, answer):
            inspect(self.turns, view, self.out)
            self.assertNotIn('consumer_views', view)
        self.assertEqual(answer['events'][0], self.prior['events'][0])
        self.assertNotEqual(pair['events'][0], self.prior['events'][0])
        self.assertEqual(answer['events'][1], pair['events'][1])
        self.assertEqual(digest([self.out, self.prior]), before)

    def test_preserve_eligible_or_competing_candidates(self):
        old = deepcopy(self.prior)
        old['events'][1]['memory_eligible'] = True
        with self.assertRaisesRegex(ValueError, 'invalid edit'):
            study.project(self.turns, old, self.edits, 'pair')
        duplicate = {'pair': self.edits['pair'] * 2}
        self.assertEqual(study.project(self.turns, self.prior, duplicate, 'pair')['events'],
                         self.prior['events'])

    def test_recount_actual_event_not_predicate_set(self):
        target = deepcopy(self.prior['events'][0])
        target['roles'] = {a['role']: a['span'] for a in target.pop('arguments')}
        row = dict(turns=self.turns, gold=dict(events=[target]), family='one')
        other = dict(row, family='two')
        after = study.project(self.turns, self.prior, self.edits, 'pair')
        # Stub only the aggregate scorer. Joint-match and family deltas are real.
        from collections import defaultdict
        with patch.object(study.base, 'score_all', return_value=defaultdict(int, by_domain={})):
            report = study.report([row, other], [self.prior]*2, [after]*2, [1000, 1200])
        self.assertEqual(report['joint'], dict(before=2, after=0, gained=0, lost=2))
        self.assertEqual(report['delta_vs_aligned']['lost'], 2)

    def test_no_unrequested_partitions_or_unknown_arm(self):
        with self.assertRaises(ValueError):
            study.study([], 'unregistered')
        with self.assertRaises(ValueError):
            study.project(self.turns, self.prior, self.edits, 'unregistered')
