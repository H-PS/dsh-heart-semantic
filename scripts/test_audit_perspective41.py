"""Independent checks for the frozen PERSPECTIVE41 dev protocol."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts import audit_perspective41 as audit


def empty_result():
    diagnostics = dict(route='s90_lanes.joint', mode='primary', selected='candidate',
                       route_mode='candidate', stages=dict(predicate='RUN', argument='RUN',
                                                          crossturn='RUN', joint='RUN'),
                       predicate_decoder='rank:competition', segment_decoder='rank:segment-empty',
                       role_decoder='rank:role-v3', errors={}, missing_modules=[], input_mutations=[])
    return dict(engine_version='s90-engine/1.10.0', diagnostics=diagnostics, candidates=[],
                argument_candidates=[], events=[], consumer_views=dict(life=dict(events=[]),
                                                                       emotion=dict(self_reports=[])))


class PerspectiveScoring(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='user', text='🎈我姐来了。'), dict(speaker='guest', text='怕？我也怕。')]
        self.row = dict(predicate=[1, '怕', 1], role='experiencer', subject=[0, '我姐'], life=False, emotion=False)
        self.target = [1, 4, 5]
        self.other = [1, 0, 1]
        self.subject = dict(role='experiencer', span=[0, 2, 4])
        self.frame = dict(predicate=self.target, arguments=[self.subject], status='not_asserted')
        self.result = empty_result()

    def score(self):
        return audit.score(self.turns, self.row, self.result)

    def test_original_utf16_zero_based_unique_and_overlapping(self):
        self.assertEqual(audit.anchor(self.turns, [0, '我姐']), (0, 2, 4))
        self.assertEqual(audit.anchor(self.turns, [1, '怕', 0]), tuple(self.other))
        self.assertEqual(audit.anchor(self.turns, [1, '怕', 1]), tuple(self.target))
        self.assertEqual(audit.anchor([dict(text='哈哈哈')], [0, '哈哈', 1]), (0, 1, 3))
        for label in ([1, '怕'], [1, '怕', -1], [1, '怕', True], [1, '怕', 2], [0, ''],
                      [False, '我'], [-1, '我'], [0, '怕'], [1, '怕', 0, 1]):
            with self.subTest(label=label), self.assertRaises(ValueError):
                audit.anchor(self.turns, label)

    def test_reach_requires_exact_bound_link_but_not_selection(self):
        link = dict(self.subject, predicate=self.target)
        self.result['argument_candidates'] = [link]
        self.assertTrue(self.score()['argument_candidate'])
        self.assertFalse(self.score()['joint_reach'])
        self.result['candidates'] = [dict(predicate=self.target)]
        self.assertTrue(self.score()['joint_reach'])
        self.assertFalse(self.score()['selected'])
        for change in (dict(predicate=self.other), dict(role='actor'), dict(span=[0, 2, 3])):
            self.result['argument_candidates'] = [dict(link, **change)]
            self.assertFalse(self.score()['argument_candidate'])

    def test_only_the_target_frame_and_full_np_count(self):
        self.result['events'] = [dict(self.frame, predicate=self.other)]
        self.assertFalse(self.score()['selected'])
        self.result['events'].append(dict(self.frame, arguments=[dict(self.subject, span=[0, 2, 3])]))
        self.assertTrue(self.score()['selected'])
        self.assertFalse(self.score()['exact_subject'])
        self.result['events'][-1] = dict(self.frame, arguments=[dict(self.subject, role='actor')])
        self.assertFalse(self.score()['exact_subject'])
        self.result['events'][-1] = self.frame
        self.assertTrue(self.score()['exact_singleton_subject'])
        self.assertFalse(self.score()['joint_reach'])

    def test_competition_across_subject_roles_not_duplicates_or_themes(self):
        self.result['events'] = [self.frame]
        self.frame['arguments'].extend([self.subject.copy(), dict(role='theme', span=[1, 2, 3])])
        self.assertTrue(self.score()['exact_singleton_subject'])
        self.frame['arguments'].append(dict(role='actor', span=[1, 2, 3]))
        self.assertTrue(self.score()['exact_subject'])
        self.assertTrue(self.score()['competing_subjects'])
        self.assertFalse(self.score()['exact_singleton_subject'])

    def test_consumer_membership_and_conditional_denominators(self):
        views = self.result['consumer_views']
        views['life']['events'] = [dict(self.frame, predicate=self.other)]
        views['emotion']['events'] = [self.frame]
        self.assertEqual((self.score()['life'], self.score()['emotion']), ('tn', 'tn'))
        views['emotion']['self_reports'] = [self.frame]
        self.result['events'] = [self.frame]
        observed = [self.score()]
        self.row.update(life=True, emotion=True)
        observed.append(self.score())
        self.result['events'] = []
        views['emotion']['self_reports'] = []
        observed.append(self.score())
        self.row.update(role='actor', emotion=False)
        observed.append(self.score())
        summary = audit.aggregate(observed)
        self.assertEqual(summary['emotion']['all'], dict(tp=1, tn=1, fp=1, fn=1, n=4,
                                                        precision=.5, recall=.5, accuracy=.5, f1=.5))
        self.assertEqual(summary['life']['all']['fn'], 3)
        self.assertIsNone(summary['life']['all']['precision'])
        self.assertEqual(summary['emotion']['selected']['n'], 2)
        self.assertEqual(summary['emotion']['emotional']['n'], 3)
        self.assertEqual(summary['emotion']['emotional_selected']['fp'], 1)
        self.assertIsNone(audit.aggregate(observed[-1:])['life']['selected']['accuracy'])

    def test_bad_geometry_even_after_matching_target_fails_closed(self):
        for bad in ([0, 1, 2], [0, 0, 1], [0, -1, 1], [0, 0, 99], [-1, 0, 1], [2, 0, 1],
                    [0, 3, 3], [0, 4, 3], [False, 0, 2], [0, 0, 2.0], [0, 2], None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.span(self.turns, bad)
        bad_span = [0, 1, 3]
        bad_frame = dict(self.frame, predicate=bad_span)
        for key, item in [('events', bad_frame), ('events', dict(self.frame, source_span=bad_span)),
                          ('events', dict(self.frame, arguments=[dict(self.subject, predicate=self.other)])),
                          ('candidates', dict(predicate=self.target, span=self.other)),
                          ('argument_candidates', dict(self.subject, predicate=self.other, span=bad_span)),
                          ('argument_candidates', dict(self.subject, predicate=bad_span))]:
            self.result = empty_result()
            self.result[key].append(item)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.score()
        for consumer, field in audit.CONSUMERS.items():
            self.result = empty_result()
            self.result['consumer_views'][consumer][field] = [self.frame, bad_frame]
            with self.subTest(consumer=consumer), self.assertRaises(ValueError):
                self.score()


class PerspectiveReplay(TestCase):
    def test_route_is_fail_closed(self):
        for change in (dict(stages={}), dict(stages=dict(audit.STAGES, joint='NOT_RUN')),
                       dict(stages=dict(audit.STAGES, s90_integrated='RUN')), dict(route_mode='shadow'),
                       dict(selected='s90_integrated'), dict(errors={'joint': 'error'}), dict(bio_guard={}),
                       dict(missing_modules=['predicate']), dict(input_mutations=['argument']),
                       dict(config_fallback='baseline'), dict(predicate_decoder='fallback'),
                       dict(role_decoder='joint'), dict(segment_decoder=None)):
            result = empty_result()
            result['diagnostics'].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.check_route(result)

    def test_sha_before_inference_and_caller_mutation(self):
        decoder = Mock()
        with patch.object(Path, 'read_bytes', return_value=b'{}'), self.assertRaisesRegex(ValueError, 'SHA'):
            audit.audit(decoder)
        decoder.assert_not_called()

        def mutate(turns, config):
            turns[0]['text'] = ''
            return empty_result()

        with self.assertRaisesRegex(ValueError, 'mutated'):
            audit.audit(mutate)

    def test_one_clean_call_per_dialogue_and_no_individual_output(self):
        frozen = audit.load_freeze()
        cases = [case for group in frozen['groups'].values() for case in group]
        decoder = Mock(side_effect=lambda turns, config: empty_result())
        report = audit.audit(decoder)
        self.assertEqual(decoder.call_count, 48)
        self.assertEqual(set(report['groups']), set(frozen['groups']))
        self.assertEqual([group['dialogues'] for group in report['groups'].values()], [6] * 8)
        self.assertEqual(report['totals']['emotional'], 29)
        self.assertEqual(report['totals']['life']['all']['fn'], 21)
        self.assertEqual(report['totals']['emotion']['all']['fn'], 12)
        encoded = json.dumps(report, ensure_ascii=False)
        for call, case in zip(decoder.call_args_list, cases, strict=True):
            turns = [dict(speaker=speaker, text=text) for speaker, text in case['turns']]
            self.assertEqual(call.args, (turns, dict(mode='candidate', self_speaker='user')))
            self.assertFalse(call.kwargs)
            for turn in turns:
                self.assertNotIn(turn['text'], encoded)

    def test_no_partial_cli_output_on_late_failure(self):
        results = [empty_result() for _ in range(48)]
        results[-1]['engine_version'] = 's90-engine/2.0.0'
        with patch('s90_lanes.integration.analyze_dialogue', side_effect=results), \
                patch.object(sys, 'argv', ['audit', '--output', 'unused']), \
                patch.object(Path, 'write_text') as write, redirect_stdout(StringIO()) as stdout, \
                redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            audit.main()
        self.assertNotEqual(error.exception.code, 0)
        write.assert_not_called()
        self.assertEqual(stdout.getvalue(), '')

    def test_real_cli_and_baseline(self):
        baseline = json.loads(audit.PIN.with_name('PERSPECTIVE41-baseline.json').read_bytes())
        self.assertEqual(baseline['engine_version'], 's90-engine/1.10.0')
        self.assertEqual(baseline['freeze_sha256'], sha256(audit.PIN.read_bytes()).hexdigest())
        self.assertEqual(baseline['scorer_sha256'], sha256(audit.SCRIPT.read_bytes()).hexdigest())
        payload = subprocess.check_output([sys.executable, '-I', '-B', str(audit.SCRIPT), '--output', '-'])
        report = json.loads(payload)
        self.assertEqual(report['totals']['dialogues'], 48)
        if report['engine_version'] == baseline['engine_version']:
            self.assertEqual(report, baseline)
