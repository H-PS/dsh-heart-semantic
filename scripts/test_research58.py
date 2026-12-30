"""Structural vetoes must preserve protected evidence, geometry and input identity."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import research58 as study
from s90_integrated.schema import ContractError


def event(start, *spans):
    return dict(predicate=[0, start, start + 1], arguments=[dict(role='theme', span=list(s)) for s in spans],
                confidence=.7, memory_eligible=False, unresolved=False, source='speaker',
                factuality='asserted', quoted=False, negated=False, hypothetical=False)


def select(events, policy='subsumed_claim'):
    return study.structural(events, [(0, 0)] * len(events), policy)


class Structural(TestCase):
    def setUp(self):
        self.outer = event(0, (0, 1, 2))
        self.inner = event(1)

    def test_utf16_clock_and_clause_grouping(self):
        turns = [dict(speaker='A', text='🌰12:30到，等。')]
        a, b, c = event(4), event(5), event(9)
        self.assertEqual(study.clauses_for(turns, [a, b, c]), [(0, 0), (0, 0), (0, 1)])
        with self.assertRaises(ContractError):
            study.clauses_for(turns, [event(1)])
        with self.assertRaises(ValueError):
            study.structural([a], [(1, 0)], 'exact')
        self.assertEqual(study.structural([self.outer, self.inner], [(0, 0), (0, 1)], 'exact'), [True, True])

    def test_cancellation_prevents_reuse(self):
        for name in ('revision_provenance', 'cancelled', 'retracted'):
            for index in (0, 1):
                with self.subTest(name=name, index=index):
                    frames = deepcopy([self.outer, self.inner])
                    frames[index][name] = True
                    for arm in set(study.STRUCTURAL) - {'shape_only'}:
                        self.assertEqual(select(frames, arm), [True, True])
                    if index == 1:
                        self.assertEqual(select(frames, 'shape_only'), [False, True])

    def test_nontransitive_witness_and_cycles(self):
        middle = event(1, (0, 2, 3))
        chain = [self.outer, middle, event(2)]
        self.assertEqual(select(chain), [True, False, True])
        self.assertEqual(select(list(reversed(chain))), [True, False, True])
        self.assertEqual(select([self.outer, event(1, (0, 0, 1))]), [True, True])
        self.assertEqual(select([self.outer, self.inner]), [False, True])
        self.assertEqual(select([self.inner, self.outer]), [True, False])

    def test_claim_boundaries_and_unexplained_support(self):
        for name, value in (('memory_eligible', True), ('unresolved', True), ('source', 'reported'),
                            ('quoted', True), ('negated', True), ('hypothetical', True),
                            ('factuality', 'possible')):
            self.assertEqual(select([dict(self.outer, **{name: value}), self.inner]), [True, True])
        outer = event(0, (0, 1, 2), (0, 3, 4))
        self.assertEqual(select([outer, self.inner]), [True, True])
        linked = event(1, (0, 3, 4))
        self.assertEqual(select([outer, linked]), [False, True])
        linked['arguments'][0]['role'] = 'actor'
        self.assertEqual(select([outer, linked]), [True, True])

    def test_nested_feeling_exposes_exact_veto(self):
        turns = [dict(speaker='A', text='我害怕打针。')]
        out = study.analyze_dialogue(turns, study.BASE.copy())
        nodes = out['events']
        self.assertEqual([e['predicate'] for e in nodes], [[0, 1, 3], [0, 3, 5]])
        self.assertTrue(nodes[0]['memory_eligible'])
        self.assertEqual(select(nodes, 'exact'), [False, True])
        self.assertEqual(select(nodes), [True, True])

    def test_projection_rejects_missing_edges_and_does_not_mutate(self):
        out = dict(events=[self.outer, self.inner], candidates=[], argument_candidates=[],
                   triples=[dict(predicate=[0, 0, 1], span=[0, 1, 2], role='theme')])
        original = deepcopy(out)
        self.assertEqual(study.project(out, [False, True])['triples'], [])
        self.assertEqual(original, out)
        for mask in ([True, 0], [True], [False, True, True]):
            with self.assertRaises(ValueError):
                study.project(out, mask)
        with self.assertRaises(ValueError):
            study.project(dict(out, triples=[]), [True, True])

    def test_invalid_vote_or_changed_partition_is_rejected(self):
        for row in ([.1] * 6, [.2] * 6 + [float('nan')]):
            with self.assertRaises(ValueError):
                study.retain([self.outer], [(0, 0)], [row], 'stable')
        self.assertEqual(study.retain([self.outer], [(0, 0)], [[.5] * 7], 'stable'), [True])
        with patch.object(study, 'datasets', return_value=([], [])), patch.object(study, 'infer') as infer:
            with self.assertRaisesRegex(ValueError, 'inputs'):
                study.experiment()
            infer.assert_not_called()

    def test_wrong_route_does_not_count(self):
        turns = [dict(speaker='A', text='我买了咖啡。')]
        out = study.analyze_dialogue(turns, study.BASE.copy())
        for field in ('state_subjects', 'subject_types', 'history_transfer', 'segment_consensus'):
            with self.subTest(field=field), patch.object(study, 'analyze_dialogue', return_value=out), \
                    patch.dict(out['diagnostics'], {field: {}}):
                with self.assertRaisesRegex(ValueError, 'strategy'):
                    study.infer([turns], 'dev')
