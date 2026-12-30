"""Synthetic validation faults and live participant controls for audit_hist72."""
from copy import deepcopy
from unittest import TestCase

from scripts import audit_hist72 as audit


class Integrity(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='A', text='🪁球。'), dict(speaker='B', text='我洗。')]
        p = [1, 1, 2]
        a = dict(role='theme', span=[0, 2, 3])
        self.gold = dict(predicate=p, roles={'theme': a['span']}, source='speaker', factuality='asserted',
                         negated=False, quoted=False, hypothetical=False, memory_eligible=True)
        self.row = dict(turns=self.turns, gold=dict(events=[self.gold]))
        e = {k: v for k, v in self.gold.items() if k != 'roles'}
        e.update(arguments=[a], status='asserted', memory_eligible=False)
        self.view = dict(candidates=[dict(predicate=p)], events=[e], triples=[dict(a, predicate=p)],
                         argument_candidates=[dict(a, predicate=p, confidence=.8, evidence=['test'])])
        self.base = deepcopy(self.view)

    def test_independent_gold_and_memory(self):
        c = audit.counts(self.row, self.view, self.base)
        self.assertEqual((c['historical_role_hit'], c['strict'], c['joint'], c['joint_with_eligibility']),
                         (1, 1, 1, 0))
        self.view['events'][0]['status'] = 'unknown'
        c = audit.counts(self.row, self.view, self.base)
        self.assertEqual((c['strict'], c['joint']), (1, 0))

    def test_triples_and_pool_faults(self):
        for field in ('triples', 'argument_candidates'):
            for extra in (False, True):
                view = deepcopy(self.view)
                view[field] = view[field] * 2 if extra else []
                with self.assertRaises(ValueError):
                    audit.inspect(self.turns, view, self.base)

    def test_surrogate_future_and_overlap(self):
        for span in ([0, 1, 3], [1, 0, 2], [2, 0, 1]):
            view = deepcopy(self.view)
            turns = self.turns + [dict(speaker='A', text='嗯。')]
            for a in [view['events'][0]['arguments'][0], view['triples'][0], view['argument_candidates'][0]]:
                a['span'] = span
            with self.assertRaises(ValueError):
                audit.inspect(turns, view, view)

    def test_unlicensed_claim_or_write(self):
        blank = dict(self.base, events=[], triples=[])
        with self.assertRaisesRegex(ValueError, 'unprotected'):
            audit.inspect(self.turns, self.view, blank)
        self.view['events'][0].update(status='unknown', unresolved=True)
        with self.assertRaisesRegex(ValueError, 'unlicensed'):
            audit.inspect(self.turns, self.view, blank)
        self.view['events'][0].update(source='unknown', factuality='unknown')
        audit.inspect(self.turns, self.view, blank)
        self.view['events'][0]['memory_eligible'] = True
        with self.assertRaisesRegex(ValueError, 'unprotected'):
            audit.inspect(self.turns, self.view, blank)


class ParticipantReplay(TestCase):
    def test_legacy_dyad_is_window_dependent(self):
        turns = [dict(speaker='A', text='四组的周报你看过吗？'), dict(speaker='B', text='扫了一眼。'),
                 dict(speaker='A', text='请把五万改成八万。')]
        for version in audit.ROUTES:
            base = audit.replay(turns, version)
            report = audit.probes([turns], [base], version)
            self.assertEqual(report['append_C_base_changed'], 0)
            self.assertEqual(report['append_C_aligned_changed'], 1)
            self.assertEqual(report['append_A_aligned_changed'], 0)
            self.assertEqual(report['rename_unbound_aligned_changed'], 1)
            self.assertEqual(report['rename_bound_aligned_changed'], 0)
            self.assertEqual(report['prefix_calls'], 2)
