"""Synthetic invariants for the train-only role ranker and joint assignment."""
from itertools import combinations
import random
import unittest
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.argument import transfer57
from s90_lanes.argument.link import _fit_scope, examples, refine, select_links, train


def option(role, span, confidence, predicate=(1, 0, 1)):
    return dict(role=role, span=list(span), confidence=confidence,
                predicate=list(predicate), evidence=[])


def compatible(items):
    slots = {'actor' if arg['role'] == 'experiencer' else arg['role'] for arg in items}
    if len(slots) != len(items):
        return False
    for first, second in combinations(items, 2):
        turn, left, right = first['span']
        other, start, end = second['span']
        if turn == other and left < end and start < right:
            return False
    return True


class AssignmentTests(unittest.TestCase):
    def test_selected_time_and_history_are_independent_of_span_container(self):
        predicate = (1, 3, 4)
        items = [option("actor", (0, 2, 4), .91, predicate),
                 option("time", (1, 0, 2), .94, predicate),
                 option("time", (1, 1, 2), .64, predicate),
                 option("theme", (0, 0, 2), .98, (0, 2, 3))]
        native = select_links(dict(predicate=list(predicate)), items)
        self.assertEqual([a["role"] for a in native[0]], ["actor", "time"])
        self.assertEqual(native[2], ["time"])
        self.assertEqual(select_links(dict(predicate=predicate), items), native)
        mixed = [dict(a, predicate=tuple(a["predicate"]), span=tuple(a["span"])) for a in items]
        self.assertEqual(select_links(dict(span=list(predicate)), mixed), native)
        self.assertTrue(all(isinstance(a["span"], tuple) for a in mixed))

    def test_time_score_is_preserved_and_future_argument_is_never_selected(self):
        predicate = dict(span=[0, 4, 5], score=.9)
        time = dict(predicate=(0, 4, 5), span=(0, 2, 4), role="time", score=.8)
        future = dict(time, span=(1, 0, 1), score=1.)
        chosen, rejected, conflicts = select_links(predicate, [future, time])
        self.assertEqual((rejected, conflicts), ([], []))
        self.assertEqual(chosen, [dict(time, predicate=[0, 4, 5], span=[0, 2, 4],
                                      confidence=.8, joint_score=.8)])
        self.assertNotIn("confidence", time)
        for score in (True, 2, -.1, float("inf"), float("nan"), "0.8"):
            with self.subTest(score=score), self.assertRaises(ContractError):
                select_links(predicate, [dict(time, score=score)])
        with self.assertRaises(ContractError):
            select_links(predicate, [dict(time, confidence=0)])

    def test_bad_coordinates_do_not_alias_a_valid_link(self):
        pred = [0, 2, 3]
        time = option("time", (0, 0, 2), .85, pred)
        for bad in (dict(time, predicate=[False, 2, 3]), dict(time, predicate=[0, 2., 3]),
                    dict(time, span=[0, False, 2]), dict(time, span=[0, 1, 1])):
            with self.subTest(bad=bad), self.assertRaises(ContractError):
                select_links(dict(predicate=pred), [bad])
        with self.assertRaises(ContractError):
            select_links(dict(predicate=pred, span=[0, 0, 2]), [time])

    def test_exact_against_exhaustive_including_abstention_and_adjacent_spans(self):
        generator = random.Random(90)
        for _ in range(60):
            options = []
            for _ in range(7):
                role = generator.choice(('actor', 'experiencer', 'theme', 'time', 'recipient'))
                left = generator.randrange(1, 6)
                span = generator.randrange(2), left, left + generator.randrange(1, 4)
                options.append(option(role, span, generator.randrange(4, 11) / 10))
            chosen, _, _ = select_links({'predicate': [1, 0, 1]}, options)
            self.assertTrue(compatible(chosen))
            self.assertTrue(all(arg['confidence'] > .5 for arg in chosen))
            best = max(sum(arg['confidence'] - .5 for arg in subset)
                       for size in range(len(options) + 1) for subset in combinations(options, size)
                       if compatible(subset))
            self.assertAlmostEqual(best, sum(arg['confidence'] - .5 for arg in chosen))

    def test_competing_subject_and_null(self):
        selected, rejected, conflicts = select_links({'predicate': [1, 0, 1]}, [
            option('actor', (0, 0, 2), .81), option('experiencer', (0, 0, 1), .7),
            option('theme', (0, 1, 2), .8), option('location', (1, 1, 3), .5)])
        self.assertEqual([arg['role'] for arg in selected], ['experiencer', 'theme'])
        self.assertEqual(len(rejected), 2)
        self.assertEqual(conflicts, ['experiencer', 'theme'])


class AnchorTests(unittest.TestCase):
    def test_conditional_examples_ignore_other_scope_and_unlabelled_predicates(self):
        positive = option('theme', (0, 0, 1), .8)
        negative = option('theme', (0, 1, 2), .8)
        unmatched = option('theme', (0, 0, 1), .8, (1, 1, 2))
        row = dict(turns=[], gold=dict(events=[dict(predicate=[1, 0, 1], roles={'theme': [0, 0, 1]})]))
        vectors = [(positive, dict(history=1, score=.8)), (negative, dict(history=1, score=.3)),
                   (unmatched, dict(history=1)), (positive, dict(history=0))]
        with patch('s90_lanes.argument.link.examples', return_value=vectors), \
                patch('s90_lanes.argument.link.fit') as fit, \
                patch('s90_lanes.argument.api.predict_arguments', return_value=[]), \
                patch('s90_lanes.crossturn.api.resolve', return_value={}):
            _fit_scope([row], lambda turns: [], history=True)
        fit.assert_called_once_with([vectors[0][1], vectors[1][1]], [1, 0], 1.)

    def test_auxiliary_rows_cannot_train_historical_links(self):
        from s90_lanes.predicate.api import predict_candidates, predict_engine_candidates

        with patch('s90_lanes.eval.dataset.read_rows', return_value=['official']) as read, \
                patch('s90_lanes.argument.corpus.load', return_value=['auxiliary']) as load, \
                patch('s90_lanes.argument.link._fit_scope', side_effect=[1, 2]) as fit:
            self.assertEqual(train(), dict(local=1, history=2))
        read.assert_called_once_with('train')
        load.assert_called_once_with('train')
        self.assertEqual(fit.call_args_list[0].args, (['official', 'auxiliary'], predict_candidates))
        self.assertEqual(fit.call_args_list[1].args, (['official'], predict_engine_candidates))
        self.assertTrue(fit.call_args_list[1].kwargs['history'])
        with self.assertRaisesRegex(ValueError, 'positive and negative'):
            _fit_scope([], predict_candidates, history=True)

    def pool(self, *, speaker='peer', source='我拿梨', distance=1,
             revised=False, segment=0, active=True, group=False):
        turns = [dict(speaker='peer', text=source),
                 *(dict(speaker='third' if group else 'peer', text='嗯') for _ in range(distance - 1)),
                 dict(speaker=speaker, text='吃了')]
        original = [dict(turn) for turn in turns]
        origin = [0, 1, 2]
        target = [distance, 0, 1]
        candidates = [dict(span=origin, evidence=[] if active else ['fusion:alternative']),
                      dict(span=target, evidence=[])]
        arguments = [option('actor', (0, 0, 1), .8, origin), option('theme', (0, 2, 3), .8, origin)]
        context = dict(segments=[0] * distance + [segment], events=[],
                       revisions=[dict(predicate=origin)] if revised else [])
        items = refine(turns, candidates, arguments, context)
        self.assertEqual(turns, original)
        return {(item['role'], tuple(item['span'])) for item in items if item['predicate'] == target}

    def test_anchors_require_unrevised_active_local_evidence_in_topic(self):
        self.assertIn(('theme', (0, 2, 3)), self.pool(distance=4))
        for change in (dict(distance=5), dict(revised=True), dict(segment=1), dict(active=False),
                       dict(source='我拿梨，听说是他的')):
            with self.subTest(change=change):
                self.assertFalse(self.pool(**change))

    def test_first_and_second_person_require_distinct_evidence(self):
        subject = 'actor', (0, 0, 1)
        self.assertIn(subject, self.pool())
        self.assertNotIn(subject, self.pool(speaker='self'))
        self.assertIn(subject, self.pool(source='你拿梨', speaker='self'))
        self.assertNotIn(subject, self.pool(source='你拿梨', speaker='self', distance=2, group=True))

    def test_utf16_boundary_variants_and_corrupt_segments(self):
        turns = [dict(speaker='self', text='买了🍐')]
        candidates = [dict(span=[0, 0, 1], evidence=[])]
        arguments = [option('theme', (0, 1, 4), .88, (0, 0, 1))]
        context = dict(events=[], revisions=[], segments=[0])
        self.assertIn([0, 2, 4], [item['span'] for item, _ in examples(turns, candidates, arguments, context)])
        for segments in ([], [False], [0, 1]):
            with self.assertRaises(ContractError):
                refine(turns, candidates, arguments, dict(context, segments=segments))


class RevisionClockTests(unittest.TestCase):
    def setUp(self):
        self.turns = [dict(speaker='甲', text=text) for text in ('我拿🍐', '洗了', '更正', '切了', '吃了')]
        self.source = [0, 1, 2]
        self.spans = [self.source] + [[index, 0, 1] for index in range(1, 5)]
        self.candidates = [dict(span=span, evidence=[], score=.9) for span in self.spans]
        self.arguments = [option('theme', (0, 2, 4), .8, span) for span in self.spans]
        self.revision = dict(predicate=self.source, type='correction', prior_status='candidate',
                             turn=2, span=[2, 0, 2])
        self.context = dict(events=[], revisions=[self.revision], segments=[0] * 5)

    def targets(self, method=refine, as_of=True):
        pool = method(self.turns, self.candidates, self.arguments, self.context, as_of=as_of)
        return {item['predicate'][0] for item in pool if item['span'] == [0, 2, 4] and item['role'] == 'theme'}

    def test_correction_pending_cancel_and_eviction_close_all_paths(self):
        for kind, status in [('correction', 'not_asserted'), ('cancel', 'rejected'), ('correction', None)]:
            self.revision.update(type=kind, pending=status is None)
            self.context['events'] = [dict(predicate=self.source, status=status)] if status else []
            for method in (refine, transfer57.refine):
                with self.subTest(kind=kind, status=status, method=method.__module__):
                    self.assertEqual(self.targets(method), {0, 1})
                    self.assertEqual(self.targets(method, as_of=False), {0})
        self.arguments = self.arguments[:1]
        self.assertEqual(self.targets(), {0, 1})
        self.arguments[0]['confidence'] = .4
        self.assertEqual(self.targets(), {0})
        self.assertEqual(self.targets(transfer57.refine), {0, 1})

    def test_invalid_and_earlier_clocks_never_extend_a_lease(self):
        later = dict(self.revision, turn=4, span=[4, 0, 1])
        for rows in ([later, self.revision], [self.revision, later]):
            self.context['revisions'] = rows
            self.assertEqual(self.targets(), {0, 1})
        for change in [dict(turn=True), dict(turn=5), dict(span=[0, 2, 3]), dict(span=[1, 0, 1]),
                       dict(prior_status='rejected'), dict(turn=None), dict(type='other')]:
            self.context['revisions'] = [later, dict(self.revision, **change)]
            self.assertEqual(self.targets(), {0})
        self.context['revisions'] = [self.revision]
        self.turns[2]['speaker'] = '乙'
        self.assertEqual(self.targets(), {0})
        with self.assertRaises(ContractError):
            self.targets(as_of=1)

    def test_independent_vetoes_survive_a_later_cancel(self):
        for event in (dict(predicate=self.source, source='reported'),
                      dict(predicate=self.source, source='hypothetical'),
                      dict(predicate=[0, 0, 1], status='rejected')):
            self.context['events'] = [event]
            self.assertEqual(self.targets(), {0})
        self.context.update(events=[], segments=[0, 1, 0, 0, 0])
        self.assertEqual(self.targets(), {0})

    def test_bad_origin_is_never_accepted_as_a_valid_revision(self):
        for origin in ([], [False, 1, 2], [0, 1, 3], [-1, 0, 1], [0, 2, 2], [9, 0, 1]):
            self.context['revisions'] = [dict(self.revision, predicate=origin)]
            with self.subTest(origin=origin), self.assertRaises(ContractError):
                self.targets()

    def test_invalid_control_types_block_reuse_without_type_errors(self):
        for invalid in (dict(type=[]), dict(prior_status={})):
            self.context['revisions'] = [dict(self.revision, **invalid)]
            self.assertEqual(self.targets(), {0})
