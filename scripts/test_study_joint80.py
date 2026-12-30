"""Check local evidence, boundary competition, and witnessed attribution."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import study_joint80 as s


def candidate(a, b, active=False):
    return dict(span=[0, a, b], kind='explicit', score=.7 if active else .3,
                evidence=[] if active else [s.tag.ALT])


def distribution(event, role=0.):
    return dict(event=event, role=role, boundary=0., other=1. - event - role)


def active(pool):
    return [tuple(c['span']) for c in pool if s.tag.ALT not in c['evidence']]


class LocalEvidence(TestCase):
    turns = [dict(speaker='甲', text='🌸送了花'), dict(speaker='乙', text='收到了')]

    def test_training_ignores_later_reference_and_prefers_event(self):
        row = dict(gold=dict(events=[dict(predicate=[0, 2, 3], roles={'theme': [0, 3, 5]}),
                                     dict(predicate=[1, 0, 2], roles={'actor': [0, 0, 2]})]))
        pool = [candidate(0, 2), candidate(2, 3), candidate(2, 4), candidate(4, 5)]
        self.assertEqual(list(s.labels(row, pool)), ['other', 'event', 'boundary', 'role'])

    def test_local_evidence_uses_no_history_or_predicate_cuts(self):
        pool = [candidate(2, 3, True), candidate(2, 5), candidate(4, 5)]
        before = deepcopy(pool)
        role = dict(predicate=[0, 2, 3], span=[0, 4, 5], role='theme', confidence=.8)
        with patch.object(s.tag, 'predict_arguments', return_value=[role]) as predict:
            own, rival, peer = s.probes(self.turns, pool)
        predict.assert_called_once_with(self.turns, [dict(c, evidence=[s.tag.ALT]) for c in pool],
                                        mode='selected', history_window=0)
        self.assertEqual([own['own:right'], rival['rival:partial'], peer['peer:equal']], [.8] * 3)
        self.assertEqual(pool, before)

    def test_reject_unsafe_role_inputs(self):
        role = dict(predicate=[0, 2, 3], span=[0, 4, 5], role='theme', confidence=.8)
        for changes in (dict(span=[1, 0, 2]), dict(span=[0, 1, 2]), dict(predicate=[0, 3, 4]),
                        dict(role='invalid'), dict(confidence=float('nan')), dict(confidence=True)):
            with self.subTest(changes=changes), patch.object(
                    s.tag, 'predict_arguments', return_value=[dict(role, **changes)]):
                with self.assertRaises(ValueError):
                    s.local_roles(self.turns, [candidate(2, 3)])

    def test_no_suffix_in_local_features(self):
        pool = [candidate(2, 3, True), candidate(4, 5)]
        self.assertEqual(s.features(self.turns, pool, 'shape_probe'),
                         s.features(self.turns[:1], pool, 'shape_probe'))
        with patch.object(s.tag, 'predict_arguments', side_effect=AssertionError):
            self.assertEqual(s.local_roles(self.turns, []), {})


class Competition(TestCase):
    def test_guard_reserves_only_compatible_active_roles_before_selection(self):
        pool = [candidate(0, 1, True), candidate(1, 2), candidate(1, 3), candidate(3, 4)]
        old = deepcopy(pool)
        ds = [distribution(v) for v in (.1, .7, .98, .2)]
        local = {0: [((0, 0, 1), 'theme', (0, 2, 3), .8),
                     ((0, 3, 4), 'actor', (0, 1, 2), .8)]}
        counts = Counter()
        out = s.choose(pool, ds, 'guard', counts, local=local)
        self.assertEqual(active(out), [(0, 0, 1), (0, 1, 2)])
        self.assertEqual(out[2:], pool[2:])
        self.assertEqual(counts['blocked'], 1)
        self.assertEqual(pool, old)
        self.assertEqual(active(s.choose(pool, ds, 'keep', Counter())), [(0, 0, 1), (0, 1, 3)])

    def test_rival_cannot_veto_replacement(self):
        pool = [candidate(0, 1, True), candidate(0, 2)]
        pool[0]['evidence'].append(s.tag.consensus.ADD)
        pool[1]['evidence'].append(s.tag.consensus.DROP)
        ds = [distribution(.1), distribution(.8)]
        result = s.choose(pool, ds, 'guard', Counter(), local={0: [
            ((0, 0, 1), 'theme', (0, 1, 2), .8)]})
        self.assertEqual(active(result), [(0, 0, 2)])
        self.assertEqual(result[0]['score'], .45)
        self.assertIn('joint80:prior-vote', result[1]['evidence'])
        s.tag.consensus.diagnostics(result)

    def test_threshold_and_policy_controls(self):
        pool = [candidate(0, 1, True), candidate(0, 2), candidate(2, 3)]
        ds = [distribution(.1, .7), distribution(.8), distribution(.9)]
        for mode, indexes in [('joint', [1, 2]), ('swap', [1]), ('fill', [0, 2]), ('veto', [])]:
            self.assertEqual(active(s.choose(pool, ds, mode, Counter())),
                             [tuple(pool[i]['span']) for i in indexes])
        self.assertEqual(s.choose(pool, [distribution(.5, .5)]*3, 'joint', Counter()), pool)

    def test_bad_posteriors_fail_closed(self):
        pool = [candidate(0, 1)]
        for dist in ([], [{}], [distribution(True)], [distribution(-.1)], [distribution(float('nan'))],
                     [dict(event=.7, other=.6)]):
            with self.assertRaises(ValueError):
                s.choose(pool, dist, 'keep', Counter())
        with self.assertRaises(ValueError):
            s.choose(pool, [distribution(.9)], 'guard', Counter())


class Audit(TestCase):
    def test_unwitnessed_and_future_edges_are_blocked(self):
        row = dict(family='sample', gold=dict(events=[dict(predicate=[1, 1, 2],
                   roles={'actor': [0, 2, 3], 'theme': [1, 3, 4]})]))
        edge = dict(predicate=[1, 1, 2], span=[0, 0, 1], role='actor')
        edges = [dict(edge, role=r) for r in ('actor', 'theme', 'time')]
        pred = dict(events=[dict(predicate=edge['predicate'])], triples=edges, argument_candidates=edges)
        h = s.history([row], [pred])['total']
        self.assertEqual((h['wrong_span'], h['should_be_local'], h['wrong_role']), (1, 1, 1))
        for changes in (dict(events=[]), dict(argument_candidates=[]),
                        dict(triples=[dict(edge, span=[2, 1, 2])])):
            with self.assertRaises(ValueError):
                s.history([row], [dict(pred, **changes)])

    def test_prefix_drift_with_unchanged_pool_is_fatal(self):
        turns = [dict(speaker='甲', text='好')] * 2
        with patch.object(s.tag.predicates, 'predict_candidates', return_value=[]), \
                patch.object(s, 'propose', side_effect=[[candidate(0, 1)], []]):
            with self.assertRaisesRegex(RuntimeError, 'prefix drift'):
                s.prefix_audit([turns], {})
