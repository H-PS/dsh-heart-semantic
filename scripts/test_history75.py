"""Public, train/dev-free checks for the history boundary study."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from scripts import history75 as trial


def dialogue():
    return [dict(speaker=who, text=text) for who, text in zip(
        'ABA', ('小晴昨晚失眠了。', '又喝红茶了？', '😀她说没有。'), strict=True)]


class ReportedAnswer(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = trial.peer73.analyze(dialogue(), dyad=trial.DYAD)

    def setUp(self):
        self.turns = dialogue()
        self.prior = deepcopy(self.original)
        self.options = trial.graph(self.turns, self.prior, trial.DYAD)
        self.edit, = self.options
        self.events = {tuple(e['predicate']): e for e in self.prior['events']}
        self.row = dict(id='probe', family='probe', turns=self.turns, gold=dict(events=[]))

    def run_arm(self, arm):
        out = trial.project(self.turns, self.prior, self.options, arm, dyad=trial.DYAD)
        trial.audit(self.row, self.prior, out, trial.select(self.options, arm), arm)
        return out

    def test_all_arms_preserve_source_and_only_change_expected_offsets(self):
        x = self.edit
        self.assertEqual(x, trial.Offer((2, 5, 6), (2, 4, 6), (2, 3, 4), True, True))
        for arm in trial.ARMS:
            with self.subTest(arm=arm):
                result = self.run_arm(arm)
                self.assertNotIn('consumer_views', result)
                events = {tuple(e['predicate']): e for e in result['events']}
                p = x.old if arm in ('peer', 'strip') else x.new
                e = events[p]
                self.assertEqual(trial.roles(e), trial.roles(self.events[x.old]))
                self.assertTrue(e['negated'] and e['quoted'] and e['unresolved'])
                self.assertEqual((e['memory_eligible'], e['status'], e['source'], e['source_span']),
                                 (False, 'unknown', 'reported', [2, 2, 3]))
                self.assertEqual(e['attribution']['evidence']['quoted'], [list(x.operator)])
                if arm in trial.FOLD:
                    self.assertNotIn(x.operator, events)
                elif arm in trial.STRIP:
                    self.assertFalse(events[x.operator]['arguments'])
                else:
                    self.assertEqual(self.events[x.operator], events[x.operator])
                result['argument_candidates'][0]['span'][0] = 99
                e['attribution']['evidence']['quoted'].clear()
                self.assertEqual(self.original, self.prior)

    def test_no_transfer_on_repair_cancel_hypothesis_or_protected_claim(self):
        for span in (self.edit.old, self.edit.operator):
            for key in ('cancelled', 'retracted', 'revision_provenance', 'hypothetical',
                        'memory_eligible', 'unresolved'):
                with self.subTest(span=span, key=key):
                    event = self.events[span]
                    with patch.dict(event, {key: key != 'unresolved'}):
                        self.assertFalse(trial.select(trial.graph(self.turns, self.prior, trial.DYAD), 'anchored'))
                        with self.assertRaisesRegex(ValueError, 'stale'):
                            self.run_arm('anchored')
        self.prior['diagnostics']['changes'].append(dict(predicate=[1, 1, 2]))
        self.assertFalse(trial.graph(self.turns, self.prior, trial.DYAD))

    def test_binding_is_explicit_and_limited_to_a_prefix(self):
        self.assertFalse(trial.graph(self.turns, self.prior, None))
        for pair in (('A', 'B'), frozenset(('A', '')), frozenset(('A', 'C'))):
            with self.assertRaises(ValueError):
                trial.graph(self.turns, self.prior, pair)
        for n in (20, 50):
            prefix = [dict(speaker='C', text='嗯。')] + [dict(speaker='A', text='哦。')] * (n-4)
            for rows, expected in ((prefix + self.turns, []), (self.turns + prefix, self.options)):
                view = trial.peer73.analyze(rows, dyad=trial.DYAD)
                self.assertEqual(trial.graph(rows, view, trial.DYAD), expected)

    def test_no_new_witness_from_future_or_unbound_evidence(self):
        with self.assertRaisesRegex(ValueError, 'stale'):
            trial.project(self.turns, self.prior, self.options, 'anchored', dyad=None)
        with self.assertRaisesRegex(ValueError, 'stale'):
            trial.project(self.turns, self.prior, [], 'anchored', dyad=trial.DYAD)
        self.turns[1]['speaker'] = 'A'
        offers = trial.graph(self.turns, self.prior, trial.DYAD)
        self.assertFalse(trial.select(offers, 'question'))
        self.assertTrue(trial.select(offers, 'fold'))

    def test_same_role_and_full_polarity_evidence_required(self):
        for option in self.prior['argument_candidates']:
            if tuple(option['predicate']) == self.edit.new:
                option['confidence'] = 0.
        self.assertFalse(trial.graph(self.turns, self.prior, trial.DYAD))
        self.prior['argument_candidates'] = self.original['argument_candidates']
        event = self.events[self.edit.old]
        for key, value in (('negated', False), ('source_span', [2, 3, 4]), ('factuality', 'asserted')):
            with patch.dict(event, {key: value}):
                self.assertFalse(trial.graph(self.turns, self.prior, trial.DYAD))
        event['attribution']['evidence']['quoted'].clear()
        self.assertFalse(trial.graph(self.turns, self.prior, trial.DYAD))

    def test_malformed_geometry_score_and_duplicate_rejected(self):
        for key in ('events', 'candidates'):
            self.prior[key].append(self.prior[key][0])
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                trial.graph(self.turns, self.prior, trial.DYAD)
            self.prior[key].pop()
        for score in (float('nan'), True, -0.1, 1.1):
            with patch.dict(self.prior['argument_candidates'][0], confidence=score):
                with self.assertRaisesRegex(ValueError, 'score'):
                    trial.graph(self.turns, self.prior, trial.DYAD)
        self.prior['candidates'][0]['predicate'] = [2, 1, 2]
        with self.assertRaisesRegex(ValueError, 'surrogate'):
            trial.graph(self.turns, self.prior, trial.DYAD)

    def test_all_proposals_need_rank_evidence_and_valid_arguments_before_selection(self):
        for pool in ('candidates', 'argument_candidates'):
            new = next(c for c in self.prior[pool] if tuple(c['predicate']) == self.edit.new)
            for evidence in ([], [' '], [None], None, 'label'):
                with self.subTest(pool=pool, evidence=evidence), patch.dict(new, evidence=evidence):
                    with self.assertRaisesRegex(ValueError, 'evidence'):
                        self.run_arm('anchored')
            with patch.dict(new, confidence=float('inf')):
                with self.assertRaisesRegex(ValueError, 'score'):
                    self.run_arm('anchored')
        with patch.dict(self.prior['argument_candidates'][0], span=[2, 1, 2]):
            with self.assertRaisesRegex(ValueError, 'surrogate'):
                trial.graph(self.turns, self.prior, trial.DYAD)
        with patch.dict(self.prior, triples=[]):
            with self.assertRaisesRegex(ValueError, 'triples'):
                self.run_arm('anchored')

    def test_separate_audit_rejects_drift_and_unprotected_replacements(self):
        for mutation in (lambda out: out.update(consumer_views={}),
                         lambda out: out['triples'].pop(),
                         lambda out: out['candidates'].pop(),
                         lambda out: out['events'][-1].update(memory_eligible=True),
                         lambda out: out['events'][-1].update(confidence=1.),
                         lambda out: out['events'][-1]['arguments'][0].update(status='asserted'),
                         lambda out: out['events'][-1].update(source='speaker'),
                         lambda out: out['events'][0].update(source='reported')):
            edited = self.run_arm('anchored')
            mutation(edited)
            with self.assertRaises(ValueError):
                trial.audit(self.row, self.prior, edited, self.options, 'anchored')
        with self.assertRaisesRegex(ValueError, 'unwitnessed'):
            trial.audit(self.row, self.prior, self.run_arm('anchored'),
                        [replace(self.edit, anchored=False)], 'anchored')

    def test_ties_overlap_and_shared_carriers_are_order_independent(self):
        x = self.edit
        for y in (replace(x, new=(2, 5, 7)),
                  replace(x, old=(2, 6, 7), new=(2, 5, 7), operator=None),
                  replace(x, old=(2, 7, 8), new=(2, 6, 8)),
                  replace(x, old=x.operator, new=(2, 2, 4), operator=None)):
            for choices in ([x, y], [y, x]):
                self.assertFalse(trial.select(choices, 'longest'))
        with self.assertRaisesRegex(ValueError, 'invalid study arm'):
            trial.select([], 'other')

    def test_signature_gate_and_single_family_diagnostic(self):
        with self.assertRaisesRegex(ValueError, 'peer decisions changed'):
            trial.study([self.row], 'train')
        result = trial.report([self.row], [self.prior], [self.run_arm('anchored')], [self.options], 'anchored')
        self.assertEqual(result['leave_one_family_out_delta'], [])
