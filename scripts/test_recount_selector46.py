"""Synthetic SELECT46 audit checks: python -B -m unittest scripts.test_recount_selector46."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import recount_selector46 as audit


class Consensus(TestCase):
    def test_membership_checked_before_abstention(self):
        paths = [(), (0,), (1,)]
        invalid = {0, 1}
        for choices in ((invalid, set(), {1}), (set(), invalid, {1}), ({0}, set(), invalid)):
            with self.subTest(choices=choices), self.assertRaisesRegex(ValueError, 'invalid input path'):
                audit.choose(paths, *choices)

    def test_joint_feasibility_not_just_individual_additions(self):
        paths = [(), (0,), (1,), (2,), (1, 2), (0, 1)]
        self.assertEqual(audit.choose(paths, {0}, {1, 2}, {1, 2}), {0, 1})
        paths.append((0, 2))
        with self.assertRaisesRegex(ValueError, 'invalid consensus'):
            audit.choose(paths, {0}, {1, 2}, {1, 2})

    def test_four_clauses_account_for_changes_abstention_and_empty(self):
        turns = [dict(speaker='A', text='去买，吃喝，走，等')]
        pool = [dict(span=[0, start, start + 1], score=.8, kind='explicit', evidence=['seed'])
                for start in (0, 1, 3, 4, 6, 8)]
        ranked = deepcopy(pool)
        for index in (1, 5):
            ranked[index]['evidence'].append('fusion:alternative')
        expected = deepcopy(ranked)
        models = [{'count': 1., 'first_char:喝': -3., 'first_char:走': -3.},
                  {'count': 2., 'first_char:喝': -3.}]
        operations = Counter()
        with patch.object(audit.api, '_ranked_pool', return_value=(pool, ranked)):
            result = audit.consensus(turns, models=models, operations=operations)
        self.assertEqual(ranked, expected)
        expected[1].update(score=.731059, evidence=['seed', 'study46:promote'])
        expected[3].update(score=.45, evidence=['seed', 'fusion:alternative', 'study46:drop'])
        self.assertEqual(result, expected)
        self.assertEqual(dict(operations), dict(interventions=1, clauses=4, active=4, empty=1, votes=6,
                                               abstentions=1, changes=2, promoted=1, demoted=1))

    def test_eight_members_and_256_paths_are_inclusive_limits(self):
        turns = [dict(speaker='A', text='走跑跳唱吃喝坐看')]
        pool = [dict(span=[0, index, index + 1], score=.8, kind='explicit', evidence=[])
                for index in range(8)]
        [(members, paths)] = audit.segments.lattice(turns, pool)
        self.assertEqual((len(members), len(paths)), (8, 256))
        operations = Counter()
        with patch.object(audit.api, '_ranked_pool', return_value=(pool, pool)):
            result = audit.consensus(turns, models=[{'count': 1.}, {'count': -1.}], operations=operations)
        self.assertEqual(result, pool)
        self.assertEqual((operations['active'], operations['abstentions'], operations['changes']), (8, 1, 0))

    def test_reject_misalignment_and_malformed_lattices(self):
        item = dict(span=[0, 0, 1], kind='explicit', evidence=['fusion:alternative'])
        clause = ((0,), {(): {}})
        excessive = dict.fromkeys([()] + [(index,) for index in range(256)])
        for ranked, lattice, reason in (
            (dict(item, kind='state'), [clause], 'candidate alignment mismatch'),
            (dict(item, span=[0, 1, 2]), [clause], 'candidate alignment mismatch'),
            (item, [], 'incomplete lattice'),
            (item, [clause, clause], 'invalid lattice'),
            (item, [((0,), {(0,): {}})], 'invalid lattice'),
            (item, [(tuple(range(9)), {(): {}})], 'invalid lattice'),
            (item, [((0,), excessive)], 'invalid lattice'),
        ):
            with self.subTest(reason=reason, ranked=ranked, clauses=len(lattice)), \
                    patch.object(audit.api, '_ranked_pool', return_value=([item], [ranked])), \
                    patch.object(audit.segments, 'lattice', return_value=lattice), \
                    self.assertRaisesRegex(ValueError, reason):
                audit.consensus([], models=[{}, {}], operations=Counter())


def reported(predicate):
    return dict(predicate=predicate, factuality='possible', source='reported', source_span=[0, 0, 2],
                negated=False, quoted=True, hypothetical=True, memory_eligible=False)


class Risk(TestCase):
    def test_unmatched_flagged_event_and_two_kinds_of_false_eligibility(self):
        gold = [reported([1, 0, 1]), reported([1, 1, 2]), reported([2, 0, 1])]
        wrong = dict(gold[0], status='possible', factuality='asserted', memory_eligible=True)
        fallback = dict(gold[1], status='possible')
        del fallback['factuality']
        extra = dict(wrong, predicate=[3, 0, 1])
        result = audit.risk(gold, [extra, fallback, wrong])
        self.assertEqual(dict(result), dict(
            matched=2, factuality_correct=1, status_correct=2, status_disagrees=1, memory_correct=1,
            nonasserted_as_asserted=1, flagged=3, flagged_matched=2, flagged_exact=1,
            flagged_as_asserted=1, flagged_as_eligible=1, eligible_extra_predicate=1, eligible_wrong_on_gold=1))

    def test_exactness_binds_source_span_and_boolean_flags_not_eligibility(self):
        gold = reported([1, 0, 1])
        for change in (dict(source_span=[0, 2, 3]), dict(source='speaker'), dict(negated=0),
                       dict(hypothetical=False), dict(quoted=1)):
            with self.subTest(change=change):
                self.assertEqual(audit.risk([gold], [dict(gold, **change)])['flagged_exact'], 0)
        result = audit.risk([gold], [dict(gold, memory_eligible=True)])
        self.assertEqual((result['flagged_exact'], result['memory_correct'], result['eligible_wrong_on_gold']),
                         (1, 0, 1))


class Verification(TestCase):
    def setUp(self):
        self.anchor = [2, 0, 1]
        self.correct = [0, 0, 2]
        self.wrong = [0, 2, 3]
        turns = [dict(text=text, speaker='A') for text in ('🍵水', '果汁', '拿杯')]
        gold = dict(reported(self.anchor), roles={'theme': self.correct})
        self.rows = [dict(id='one', family='daily-1', domain='daily', turns=turns, gold=dict(events=[gold]))]

        def prediction(span):
            argument = dict(role='theme', span=span)
            triple = dict(argument, predicate=self.anchor)
            event = dict(reported(self.anchor), arguments=[argument], status='possible')
            candidate = dict(predicate=self.anchor, kind='explicit', evidence=[])
            return {'one': dict(events=[event], candidates=[candidate], triples=[triple],
                                argument_candidates=[triple], engine_version='sim')}

        self.base = prediction(self.correct)
        self.revised = prediction(self.wrong)
        self.summary = audit.independent.recount(self.rows, self.revised, self.base)
        self.summary.update(signature=audit.signature(self.revised.values()), operations={'interventions': 1})
        self.published = dict(
            self.summary['counts'], **self.summary['metrics'], domains=self.summary['domains'],
            by_role=self.summary['by_role'], families=self.summary['families'],
            role_misses=dict(no_candidate=0, not_selected=0, no_argument=1, wrong_choice=0),
            selection=dict(lost_tp=0, removed_fp=0), omissions={}, signature=self.summary['signature'],
            operations={'interventions': 1}, extra_argument_probes=0,
            paired_roles=dict(added_fp=1, removed_fp=0, gained=0, lost=1))

    def test_same_predicate_history_regression_preserves_both_spans(self):
        report = audit.breakdown(self.rows, self.revised, self.base)
        self.assertEqual(report['history_false_positives'], {'wrong_span': 1})
        self.assertEqual(report['by_family']['daily-1']['role_f1'], 0.)
        loss = report['local_regressions']['one']
        self.assertEqual(loss['new_fp_spans'], [(tuple(self.anchor), 'theme', tuple(self.wrong))])
        self.assertEqual(loss['lost_oracle_spans'], [(tuple(self.anchor), 'theme', tuple(self.correct))])
        self.assertEqual((loss['role_lost'], loss['historical_role_added_fp'], loss['turns_lost']), (1, 1, 1))

    def test_matching_aggregate_scores_do_not_excuse_replay_drift(self):
        audit.verify(self.summary, self.published)
        for field, value in [('signature', audit.signature(self.base.values())), ('operations', {}),
                             ('extra_argument_probes', 1),
                             ('paired_roles', dict(self.published['paired_roles'], lost=0))]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'mismatch: ' + field):
                audit.verify(self.summary, dict(self.published, **{field: value}))

    def test_internally_inconsistent_misses_even_if_published_agrees(self):
        for prefix in ('role', 'historical_role'):
            summary = deepcopy(self.summary)
            summary['counts'][prefix + '_no_argument'] = 0
            published = deepcopy(self.published)
            if prefix == 'role':
                published['role_misses']['no_argument'] = 0
            with self.subTest(prefix=prefix), self.assertRaisesRegex(ValueError, 'miss accounting mismatch'):
                audit.verify(summary, published)


class Replay(TestCase):
    def test_changed_snapshot_is_rejected_before_reading_rows(self):
        with patch.object(audit, 'REPORT') as report, patch.object(audit, 'read_rows') as reader:
            report.read_bytes.return_value = b'{}'
            with self.assertRaisesRegex(ValueError, 'SELECT46 snapshot changed'):
                audit.main()
            reader.assert_not_called()

    def test_reject_engine_drift_before_scoring_either_arm(self):
        base = {'one': dict(engine_version='other')}
        with patch.object(audit, 'replay', return_value=(base, base, {})), \
                patch.object(audit.independent, 'recount') as recount:
            with self.assertRaisesRegex(ValueError, 'engine drift'):
                audit.audit_dev([dict(id='one')], [], dict(engine='sim'))
            recount.assert_not_called()

    def test_exactly_one_intervention_and_identical_baseline_replay(self):
        rows = [dict(id='one', turns=[dict(text='走', speaker='A')])]
        original = audit.api.predict_engine_candidates
        for calls in (0, 1, 2):
            def infer(batch, selector):
                if selector is original:
                    return {'one': 'base'}
                for _ in range(calls):
                    selector(batch[0]['turns'])
                return {'one': 'revised'}

            with self.subTest(calls=calls), patch.object(audit.independent, 'infer', side_effect=infer) as runner, \
                    patch.object(audit.api, '_ranked_pool', return_value=([], [])):
                if calls == 1:
                    base, revised, operations = audit.replay(rows, [{}, {}])
                    self.assertEqual((base, revised), ({'one': 'base'}, {'one': 'revised'}))
                    self.assertEqual(operations['interventions'], 1)
                    self.assertEqual(runner.call_count, 3)
                    self.assertIs(runner.call_args_list[0].args[1], original)
                    self.assertIs(runner.call_args_list[-1].args[1], original)
                else:
                    with self.assertRaisesRegex(ValueError, 'missing or repeated intervention'):
                        audit.replay(rows, [{}, {}])

    def test_rollback_drift_and_decoder_fallback_are_fatal(self):
        original = audit.decoder.decode_dialogue
        with patch.object(audit.independent, 'infer', side_effect=[{'one': 1}, {}, {'one': 2}]), \
                self.assertRaisesRegex(ValueError, 'selector rollback mismatch'):
            audit.replay([{}], [])
        with patch.object(audit.independent, 'infer', side_effect=lambda *_: audit.decoder.decode_dialogue([])), \
                self.assertRaisesRegex(AssertionError, 'fallback forbidden'):
            audit.replay([{}], [])
        self.assertIs(audit.decoder.decode_dialogue, original)
