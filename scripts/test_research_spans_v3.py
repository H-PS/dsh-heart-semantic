"""Synthetic tests for the train/dev-only span study."""

from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import call, patch

from scripts import research_spans_v3 as study
from s90_integrated.schema import validate_span


class SpanStudyTests(unittest.TestCase):
    def setUp(self):
        self.turns = [dict(speaker='A', text='🙂旧伞。'), dict(speaker='B', text='带新伞吧')]
        self.candidates = [dict(span=[1, 0, 1], evidence=[])]
        self.arguments = [dict(predicate=[1, 0, 1], role='theme', span=[1, 1, 4], confidence=.6, evidence=[])]
        self.context = dict(segments=[0, 0], events=[], revisions=[])
        event = dict(predicate=[1, 0, 1], roles=dict(theme=[0, 2, 4], actor=[1, 1, 3]))
        self.row = dict(family='unit', id='fixture', domain='daily', turns=self.turns, gold=dict(events=[event]))
        self.model = study.fit([self.row])

    def test_shortlist_geometry_and_duplicate_roles(self):
        proposals = [(0, 'theme', turn, start, end) for turn, start, end in
                     [(0, 0, 1), (0, 0, 1), (0, 0, 3), (0, 2, 4), (0, -1, 2),
                      (1, 0, 2), (1, 1, 4), (2, 0, 1), (1, 1, 1)]]
        proposals.append((1, 'actor', 1, 1, 4))
        result = study.shortlist(proposals, study.geometry(self.turns), (1, 0, 1), {('theme', (1, 1, 4))})
        self.assertEqual(result, [('theme', (0, 0, 2)), ('theme', (0, 0, 4)), ('actor', (1, 1, 4))])
        for _, span in result:
            validate_span(span, self.turns)

    def test_disjoint_sources_and_mixed_budget(self):
        original = deepcopy((self.turns, self.candidates, self.arguments))
        for source in ('edit', 'anchor', 'mix'):
            pool = study.extend(self.turns, self.candidates, self.arguments, self.model, 4, source)
            added = pool[len(self.arguments):]
            self.assertTrue(0 < len(added) <= 4)
            self.assertEqual(len(set(map(study.key, pool))), len(pool))
            self.assertTrue(all(item['confidence'] < .5 for item in added))
            if source != 'mix':
                self.assertTrue(all(item['evidence'] == ['span:' + source] for item in added))
            self.assertEqual(any(item['span'] == [0, 2, 4] for item in added), source != 'edit')
        self.assertEqual(original, (self.turns, self.candidates, self.arguments))

    def test_zero_budget_identity_and_invalid_config(self):
        inputs = self.turns, self.candidates, self.arguments, self.model
        self.assertIs(study.extend(*inputs, 0), self.arguments)
        for budget, source in ((3, 'mix'), (4., 'edit'), (False, 'mix'), (4, 'link'), (0, 'typo')):
            with self.assertRaises(ValueError):
                study.extend(*inputs, budget, source)

    def test_templates_exclude_entire_family(self):
        sibling = dict(self.row, id='paraphrase')
        models, full = study.fit_templates([self.row, sibling])
        self.assertTrue(full)
        self.assertEqual(models[study.fold(sibling)], [])
        self.assertEqual(sum(model == full for model in models), 4)

    def test_history_gates_apply_to_new_spans(self):
        def history(context):
            return [item['span'] for item, vector in study.features(
                self.turns, self.candidates, self.arguments, context, self.model, 12) if vector['history']]

        self.assertEqual(history(self.context), [[0, 2, 4]])
        self.assertFalse(history(dict(self.context, segments=[0, 1])))
        self.assertFalse(history(dict(self.context, revisions=[dict(predicate=[0, 2, 3])])))
        self.assertFalse(history(dict(self.context, events=[dict(predicate=[0, 2, 3], source='reported')])))
        self.turns[0]['text'] = '🙂我家。'
        self.assertFalse(history(self.context))

    def test_no_propagation_of_new_links(self):
        turns = self.turns + [dict(speaker='B', text='走吧')]
        candidates = self.candidates + [dict(span=[2, 0, 1], evidence=[])]
        context = dict(self.context, segments=[0, 0, 0])
        generated = study.extend(self.turns, self.candidates, [], self.model, 12, 'anchor')
        self.assertTrue(any(item['span'][0] == 1 for item in generated))
        self.assertFalse(any(item['predicate'][0] == 2 for item, _ in
                             study.link.examples(turns, candidates, generated, context)))

    def test_slot_cap_and_null_competitor(self):
        weights = {scope: {'bias': 0.} for scope in ('local', 'history')}
        ranked = study.ranked(self.turns, self.candidates, self.arguments, self.context, self.model, 12, weights)
        self.assertEqual(Counter(item['role'] for item in ranked)['theme'], study.link._LIMIT)
        self.assertTrue(all(item['confidence'] == .5 for item in ranked))
        chosen, rejected, _ = study.link.select_links(dict(predicate=[1, 0, 1]), ranked)
        self.assertFalse(chosen)
        self.assertEqual(len(rejected), len(ranked))

    def test_plain_features_reproduce_original_ranker(self):
        inputs = self.turns, self.candidates, self.arguments, self.context
        actual = study.ranked(*inputs, [], 0, study.coefficients('role_rank'), source='link')
        self.assertEqual(actual, study.link.refine(*inputs))

    def test_history_only_retrain_matches_native_ranker(self):
        candidates = [dict(self.candidates[0], score=.9, kind='explicit')]
        arguments = [dict(self.arguments[0], role=role, span=span) for role, span in (
            ('actor', [1, 1, 3]), ('theme', [1, 2, 3]), ('theme', [0, 2, 4]), ('theme', [0, 2, 3]))]
        with patch.object(study, 'predict_candidates', return_value=candidates), \
                patch.object(study, 'predict_arguments', return_value=arguments), \
                patch.object(study, 'resolve', return_value=self.context):
            weights, stats = study.train_rankers([self.row], [[]] * 5, 0, source='link')
        self.assertEqual(stats['history'], dict(total=2, positives=1))
        self.assertEqual(stats['local']['positives'], 1)
        frozen = study.coefficients('role_rank')
        hybrid = dict(frozen, history=weights['sqrt']['history'])
        inputs = self.turns, candidates, arguments, self.context
        actual = study.ranked(*inputs, [], 0, hybrid, source='link')
        with patch.object(study.link, 'coefficients', return_value=hybrid):
            self.assertEqual(actual, study.link.refine(*inputs))
        self.assertIs(hybrid['local'], frozen['local'])
        self.assertIsNot(hybrid['history'], frozen['history'])

    def test_interleave_deduplicates_before_truncation(self):
        self.assertEqual(study.interleave([1, 2, 3, 4], [1, 5]), [1, 2, 5, 3, 4])
        variants = dict(study.variants({8}, [1, 2, 3, 4], [1, 5]))
        self.assertEqual(variants['mix4'], {8, 1, 2, 5, 3})

    def test_leave_one_family_out_is_micro_averaged(self):
        scores = dict(first=dict(role_hit=1, role_gold=1, role_predicted=1),
                      second=dict(role_hit=1, role_gold=4, role_predicted=2),
                      empty=dict(role_hit=0, role_gold=0, role_predicted=0))
        self.assertEqual(study.leave_one_out(scores), dict(first=1 / 3, second=1., empty=.5))

    def test_split_guard_runs_before_fit(self):
        for field in ('family', 'id'):
            other = dict(self.row, id='different', family='different')
            other[field] = self.row[field]
            with patch.object(study, 'read_rows', side_effect=[[self.row], [other]]) as reader, \
                    patch.object(study, 'fit_templates') as train:
                with self.assertRaisesRegex(ValueError, field):
                    study.main()
                self.assertEqual(reader.call_args_list, [call('train'), call('dev')])
                train.assert_not_called()

    def test_missing_hook_fails_closed_and_restores_ranker(self):
        original = study.link.refine
        diag = dict(errors={}, selected='candidate', role_decoder=study.link._MARKER)
        with patch.object(study, 'analyze_dialogue', return_value=dict(diagnostics=diag)):
            with self.assertRaisesRegex(RuntimeError, 'degraded'):
                study.trial([self.row], [], 0, None)
        self.assertIs(study.link.refine, original)

    def test_changed_inputs_suppress_report(self):
        other = dict(self.row, id='different', family='different')
        with patch.object(study, 'read_rows', side_effect=[[self.row], [other]]), \
                patch.object(study, 'hashes', side_effect=[{'engine': 'before'}, {'engine': 'after'}]), \
                patch.object(study, 'analyze_dialogue'), patch.object(study, 'evaluate'), \
                patch.object(study, 'experiments'), patch('builtins.print') as output:
            with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
                study.main()
            output.assert_not_called()

    def test_real_candidate_route_funnel(self):
        original = study.link.refine
        metrics, _ = study.trial([self.row], self.model, 12, None)
        funnel = metrics['funnel']
        self.assertEqual(funnel['before_limit'], funnel['raw'] - funnel['removed'] + funnel['generated'])
        self.assertGreaterEqual(funnel['before_limit'], metrics['argument_oracle_hit'])
        self.assertEqual(metrics['role_hit'] + sum(metrics['role_misses'].values()), 2)
        self.assertIs(study.link.refine, original)


if __name__ == '__main__':
    unittest.main()
