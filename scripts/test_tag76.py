"""Guard scorer compatibility and boundary conservation without a tokenizer dependency."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import tag76 as t
from s90_lanes.eval.api import score_all


def candidate(left, right, active=True):
    return dict(span=[0, left, right], score=.6 if active else .3, kind='explicit',
                evidence=[] if active else [t.ALT])


def active(items):
    return [tuple(c['span']) for c in items if t.ALT not in c['evidence']]


class Align(TestCase):
    def test_partial_utf16_and_repeated_words(self):
        turns = [dict(speaker='甲', text='🛶上山上山了')]
        cut = Mock(return_value=[('🛶', 'x'), ('上山', 'vi'), ('上山', 'vi'), ('了', 'u')])
        pool = [candidate(2, 4), candidate(3, 5), candidate(5, 6)]
        first, middle, end = t.describe(turns, pool, 'pos', cut=cut)
        cut.assert_called_once_with(turns[0]['text'])
        self.assertIn('aligned:11v', first)
        self.assertIn('prev:x', first)
        self.assertIn('aligned:00vv', middle)
        self.assertIn('tokens:2', middle)
        self.assertIn('aligned:01v', end)
        self.assertIn('exit:vu', end)
        with self.assertRaisesRegex(ValueError, 'surrogate'):
            list(t.describe(turns, [candidate(1, 2)], 'shape'))

    def test_reject_lossy_streams(self):
        for stream in [[('甲', 'n')], [('乙甲', 'n')], [('甲乙', '')], [('', 'a'), ('甲乙', 'v')]]:
            with self.assertRaises(ValueError):
                t.tokenize('甲乙', lambda _: stream)

    def test_edges_without_pos_or_surface(self):
        turns = [dict(speaker='甲', text='划船')]
        v, = t.describe(turns, [candidate(0, 2)], 'edges', cut=lambda _: [('划船', 'vi')])
        self.assertIn('edges:11', v)
        self.assertFalse(any('划' in key or key.startswith('inside:') for key in v))


class Intervals(TestCase):
    def test_crossing_proposal_cannot_displace_feasible_filler(self):
        pool = [candidate(0, 2), candidate(1, 3, False), candidate(2, 3, False)]
        old = deepcopy(pool)
        out = t.choose(pool, [.1, .95, .7], pool, 'pos_fill')
        self.assertEqual(active(out), [(0, 0, 2), (0, 2, 3)])
        self.assertEqual(active(t.choose(pool, [.1, .95, .7], pool, 'pos_keep')), [(0, 1, 3)])
        self.assertEqual(out[0], old[0])
        self.assertEqual(pool, old)

    def test_all_subsets_preserve_disjoint_paths(self):
        pool = [candidate(i, j, j == i+1 and i % 2 == 0) for i, j in combinations(range(5), 2)]
        for policy in ('pos_keep', 'pos_fill'):
            for bits in range(1 << len(pool)):
                scores = [.8 if bits & (1 << i) else .2 for i in range(len(pool))]
                out = t.choose(pool, scores, pool, policy)
                self.assertEqual([c['span'] for c in out], [c['span'] for c in pool])
                selected = active(out)
                self.assertTrue(all(p[2] <= q[1] for p, q in combinations(selected, 2)))
                if policy == 'pos_fill':
                    self.assertTrue(set(active(pool)) <= set(selected))

    def test_corrupt_input(self):
        pool = [candidate(0, 2)]
        for invalid in ([], [1.1], [float('nan')], [True], [None], ['0.7']):
            with self.assertRaises(ValueError):
                t.choose(pool, invalid, pool, 'pos_fill')
        with self.assertRaisesRegex(ValueError, 'unaligned'):
            t.choose(pool, [.6], [candidate(1, 3)], 'pos_keep')
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            t.choose(pool*2, [.4, .6], (), 'pos')
        with self.assertRaisesRegex(ValueError, 'unaligned'):
            t.choose(pool, [.6], [dict(pool[0], kind='state')], 'pos_swap')

    def test_fallback_preserves_arm_identity_and_turn_boundaries(self):
        pool = [candidate(0, 2), dict(candidate(0, 2, False), span=[1, 0, 2])]
        for arm in t.FALLBACK:
            with self.subTest(arm=arm):
                result = t.choose(pool, [.5, .9], pool, arm, turns=[])
                self.assertEqual(result[0], pool[0])
                self.assertIn('study76:' + arm, result[1]['evidence'])
                self.assertEqual(t.ALT in result[1]['evidence'], arm == 'pos_swap')

    def test_swap_filters_before_solving_not_after(self):
        pool = [candidate(0, 1), candidate(0, 2, False), candidate(1, 3, False)]
        result = t.choose(pool, [.2, .7, .95], pool, 'pos_swap')
        self.assertEqual(active(result), [(0, 0, 2)])
        self.assertEqual(result[2]['score'], .45)

    def test_guard_discards_conflicts_before_solving_and_records_probes(self):
        turns = [dict(speaker='甲', text='🛶开船')]
        pool = [candidate(0, 3, False), candidate(2, 3, False), candidate(3, 4)]
        prior = deepcopy(pool)
        prior[1]['evidence'].append(t.consensus.DROP)
        old = deepcopy(prior)
        roles = [dict(predicate=[0, 3, 4], span=[0, 0, 2]),
                 dict(predicate=[1, 1, 2], span=[0, 2, 3])]
        scores = [.95, .65, .9]
        counts = Counter()
        with patch.object(t, 'predict_arguments', return_value=roles) as probe:
            result = t.choose(pool, scores, prior, 'pos_guard', turns=turns, counts=counts)
            probe.assert_called_once_with(turns, [prior[-1]], mode='selected', history_window=0)
            self.assertEqual(active(result), [(0, 2, 3), (0, 3, 4)])
            self.assertEqual(result[0], prior[0])
            self.assertEqual(result[2], prior[2])
            self.assertEqual(result[1]['evidence'], ['study76:prior-drop', 'study76:pos_guard'])
            self.assertEqual(dict(counts), dict(added=1, vetoed=1, role_probes=1))
            t.consensus.diagnostics(result)
            loose = t.choose(pool, scores, prior, 'pos_longest', turns=turns)
            self.assertEqual(active(loose), [(0, 0, 3), (0, 3, 4)])
        self.assertEqual(prior, old)

    def test_gap_control_does_not_rewrite_inactive_rivals_or_rescore_anchors(self):
        pool = [candidate(0, 1), candidate(1, 3, False), candidate(3, 4, False)]
        old = deepcopy(pool)
        with patch.object(t, 'predict_arguments', side_effect=AssertionError):
            out = t.choose(pool, [.51, .2, .75], pool, 'pos_add', turns=[])
            self.assertEqual(out[:2], old[:2])
            self.assertEqual(active(out), [(0, 0, 1), (0, 3, 4)])
            for policy in t.GAPS:
                self.assertEqual(t.choose(pool, [.99, .2, .5], pool, policy, turns=[]), old)
                with self.assertRaises(ValueError):
                    t.choose(pool, [float('nan'), .2, .75], pool, policy, turns=[])
        self.assertEqual(pool, old)


class Replay(TestCase):
    def test_heads_reuse_the_same_training_objective(self):
        for arm in t.ARMS[2:]:
            with patch.object(t, 'training', return_value=[]) as training, patch.object(t, 'learn') as learn:
                t.train_model([], arm)
                training.assert_called_once_with([], arm.split('_')[0])
                learn.assert_called_once_with([], arm not in ('pos', 'pos_path'))
        for arm in ('base', 'early', 'pos_fill_path', 'bogus'):
            with self.assertRaises(ValueError):
                t.train_model([], arm)

    def test_shape_path_matches_engine_with_same_weights(self):
        turns = [dict(speaker='甲', text='我想借本书，周五就还。'), dict(speaker='乙', text='🐳借到了吗？')]
        with patch.object(t, 'tagger', side_effect=AssertionError):
            path = t.propose(turns, t.coefficients('competition'), 'shape_path')
        self.assertTrue(active(path))
        self.assertEqual(path, t.propose(turns, None, 'base'))

    def test_anchor_fallback_is_simultaneous(self):
        pool = [candidate(0, 2), candidate(1, 3), candidate(3, 4, False)]
        for ordered in (pool, pool[::-1]):
            with patch.object(t.segments, 'rerank', side_effect=lambda *args, **kwargs: args[2]), \
                    patch.object(t.consensus, 'vote', side_effect=lambda *args: args[2]):
                scores = [.9 if item['score'] < .5 else .2 for item in ordered]
                result = t._conserved([], ordered, scores, 'shape')
            self.assertCountEqual(active(result), [(0, 0, 2), (0, 1, 3)])

    def test_swaps_cannot_open_disconnected_gaps(self):
        pool = [candidate(0, 2), candidate(0, 1, False), candidate(2, 3, False)]
        with patch.object(t.consensus, 'vote', return_value=pool), \
                patch.object(t.predicates, '_ranked_pool', return_value=(pool, pool)), \
                patch.object(t, 'describe', return_value=[{}, {}, {}]), \
                patch.object(t, 'probability', side_effect=[.1, .9, .9] * 2):
            swapped = t.propose([], {}, 'pos_swap')
            self.assertEqual(active(swapped), [(0, 0, 1)])
            self.assertEqual(swapped[-1]['score'], .45)
            self.assertIn('study76:pos_swap', swapped[1]['evidence'])
            self.assertEqual(active(t.propose([], {}, 'pos_keep')), [(0, 0, 1), (0, 2, 3)])

    def test_path_fill_uses_new_path_instead_of_base(self):
        pool = [candidate(0, 1), candidate(0, 2, False), candidate(2, 3, False)]
        path = [candidate(0, 1, False), candidate(0, 2), candidate(2, 3, False)]
        with patch.object(t.predicates, 'predict_candidates', return_value=pool), \
                patch.object(t.predicates, '_ranked_pool', side_effect=AssertionError), \
                patch.object(t, '_conserved', return_value=path) as conserved, \
                patch.object(t, 'describe', return_value=[{}, {}, {}]), \
                patch.object(t, 'probability', side_effect=[.95, .1, .8]):
            result = t.propose([], {}, 'pos_path_fill')
        conserved.assert_called_once_with([], pool, [.95, .1, .8], 'pos_pair')
        self.assertEqual(active(result), [(0, 0, 2), (0, 2, 3)])
        self.assertEqual(result[1], path[1])
        self.assertIn('study76:pos_path_fill', result[2]['evidence'])

    def test_direct_base_equals_public_route(self):
        turns = [dict(speaker='甲', text='🐟我买了几条鱼。'), dict(speaker='乙', text='你煮了吗？')]
        old = deepcopy(turns)
        with patch.object(t, 'tagger', side_effect=AssertionError):
            direct = t.infer(turns, None, 'base')
        live = t.api.analyze_dialogue(turns, dict(t.peer73._CONFIG))
        self.assertEqual(live['diagnostics']['errors'], {})
        self.assertEqual(set(direct), {'candidates', 'argument_candidates', 'events', 'triples'})
        self.assertEqual(direct, {k: live[k] for k in direct})
        self.assertEqual(turns, old)
        self.assertTrue(direct['events'])
        metrics = score_all([dict(id='x', turns=turns, gold=dict(events=[]))], [direct])
        self.assertEqual(metrics['predicate_predicted'], len(direct['events']))

    def test_pair_differences_consider_only_overlapping_errors(self):
        group = [((0, 1, 2), {'verb': 1}, 1), ((0, 0, 2), {'noun': 1}, 0),
                 ((0, 2, 3), {}, 0), ((1, 1, 2), {}, 0), ((0, 1, 3), {}, 1)]
        with patch.object(t, 'fit') as fit:
            t.learn([group], True)
            samples, labels = fit.call_args.args
            self.assertEqual(labels, [1, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0])
            self.assertEqual(samples[1:3], [{'verb': 1, 'noun': -1}, {'verb': -1, 'noun': 1}])


class Attribution(TestCase):
    def test_missing_predicate_opportunities_are_disjoint(self):
        from scripts.study_tag76 import missed
        active = [0, 2, 4]
        gap = [1, 2, 4]
        overlap = [0, 3, 5]
        absent = [0, 6, 8]
        hit = [0, 8, 10]
        events = [dict(predicate=p, roles=dict(actor=[0, 0, 1]))
                  for p in (active, gap, overlap, absent, hit)]
        events[1]['roles']['theme'] = [1, 0, 1]
        predicted = dict(events=[events[-1]], candidates=[
            dict(predicate=p, evidence=[] if p in [active, hit] else [t.ALT])
            for p in (active, gap, overlap, hit)])
        actual = missed([dict(gold=dict(events=events))], [predicted])
        self.assertEqual(actual, {name: dict(predicates=1, roles=1 + int(name == 'gap'))
                                  for name in ('gap', 'overlap', 'absent', 'rejected')})

    def test_paired_impact_counts_dev_family_concentration_and_detects_bad_projection(self):
        from scripts.study_tag76 import impact
        turns = [dict(speaker='甲', text='我想你')]
        p, actor = [0, 1, 2], [0, 0, 1]
        rows = [dict(id=str(i), turns=turns, family=f, gold=dict(events=[
            dict(predicate=p, roles=dict(actor=actor))])) for i, f in enumerate(('a', 'a', 'b'))]

        def predict(span):
            link = dict(predicate=p, role='actor', span=span)
            return dict(events=[dict(predicate=p, arguments=[link])], triples=[link])

        good, bad = predict(actor), predict([0, 2, 3])
        before = [bad, bad, good]
        after = [good, good, bad]
        metrics = score_all(rows, after)
        result = impact(rows, before, after, metrics)
        self.assertEqual(result['leave_one_dev_family_out'], [-1., 1.])
        self.assertEqual(result['totals'], dict(added_tp=2, lost_tp=1, added_fp=1, lost_fp=2,
                                                existing_changed=3, before=1, support=6))
        self.assertEqual(result['changed']['a']['added_tp'], 2)
        self.assertEqual(result['changed']['b']['lost_tp'], 1)
        with self.assertRaisesRegex(ValueError, 'counts disagree'):
            impact(rows, before, after, dict(metrics, role_hit=1))
