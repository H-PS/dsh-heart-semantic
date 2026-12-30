"""Subject type transfer stays local, opt-in and source bound."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, utf16_offsets, validate_result
from s90_lanes.argument import subject, subject_type as types
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint import api as joint


CONFIG = dict(mode='candidate', state_subjects=True, subject_types=True)


def rows(text='🎈我头晕了。'):
    return [dict(speaker='user', text=text)]


class TypeTransfer(TestCase):
    def test_bounded_utf16_window_and_active_predicate_gate(self):
        left = '🎈' * 100 + '，🎈我'
        text = left + '头晕了。😴'
        offsets = utf16_offsets(text)
        p = (0, offsets[len(left)], offsets[len(left)+2])
        self.assertEqual(types.window(text, offsets, *p[1:]), ('头晕', '🎈我', '了'))
        long = '🎈' * 50 + '头晕' + '人' * 50
        self.assertEqual(types.window(long, utf16_offsets(long), 100, 102), ('头晕', '🎈' * 8, '人' * 8))
        for evidence, expect in (([], {p}), (['fusion:alternative'], set())):
            cand = dict(span=list(p), evidence=evidence)
            self.assertEqual(types.extra_states(rows(text), [cand], types.load_model()), expect)
        for word in ('喜欢', '发信', '前往', '叫'):
            cand = dict(span=[0, 0, len(word)], evidence=[])
            self.assertFalse(types.extra_states(rows(word), [cand], dict(bias=100.)))

    def test_new_experiencer_preserves_positive_rival_and_provenance(self):
        turns = rows()
        result = decode_dialogue(turns, route='s90-engine-types')
        validate_result(result, turns)
        info = result['diagnostics']
        self.assertFalse(info['errors'])
        self.assertEqual(info['subject_types'], types.diagnostics(result['argument_candidates']))
        self.assertEqual(info['subject_types']['rescored'], 2)
        event, = result['events']
        self.assertEqual(event['provenance']['route'], 's90-engine-types')
        self.assertEqual(event['predicate'], [0, 3, 5])
        self.assertEqual([(a['role'], a['span']) for a in event['arguments']], [('experiencer', [0, 2, 3])])
        self.assertEqual({a['role'] for a in result['argument_candidates']
                          if types.MARKER in a['evidence'] and a['confidence'] > .5}, {'actor', 'experiencer'})
        self.assertTrue(info['role_conflicts'])
        self.assertTrue(event['unresolved'])
        self.assertFalse(event['memory_eligible'])
        self.assertFalse(result['consumer_views']['life']['events'])
        self.assertFalse(result['consumer_views']['emotion']['self_reports'])

    def test_no_intervention_or_export_on_other_routes(self):
        for sentence in ('我拿走了课本。', '我害怕了。'):
            old = analyze_dialogue(rows(sentence), dict(mode='candidate', state_subjects=True))
            new = analyze_dialogue(rows(sentence), CONFIG)
            self.assertNotIn('subject_types', old['diagnostics'])
            self.assertEqual(new['diagnostics']['subject_types']['rescored'], 0)
            for key in ('events', 'triples', 'consumer_views', 'candidates', 'argument_candidates'):
                self.assertEqual(old[key], new[key])
        primary = analyze_dialogue(rows())
        shadow = analyze_dialogue(rows(), dict(CONFIG, mode='shadow'))
        self.assertEqual(primary['events'], shadow['events'])
        self.assertEqual(primary['consumer_views'], shadow['consumer_views'])
        report = shadow['diagnostics']['shadow']
        self.assertEqual(report['subject_types']['rescored'], 2)
        self.assertNotIn('头晕', json.dumps(report, ensure_ascii=False))
        self.assertEqual(decode_dialogue(rows(), shadow_routes=['s90-engine-types'])['events'],
                         decode_dialogue(rows())['events'])

    def test_require_explicit_state_route_and_real_model(self):
        for conf in [dict(CONFIG, state_subjects=False)] + [dict(CONFIG, subject_types=x) for x in (1, 0, None, 'no')]:
            result = analyze_dialogue(rows(), conf)
            self.assertEqual(result['diagnostics']['errors']['config'], 'invalid_subject_types')
            self.assertEqual(result['events'], analyze_dialogue(rows())['events'])
        with self.assertRaises(ContractError):
            joint.decode(rows(), [], [], rank_links=True, subject_types=True)
        with patch.object(types, 'MODEL_SHA256', '0' * 64):
            result = analyze_dialogue(rows(), CONFIG)
            self.assertEqual(result['diagnostics']['subject_types'], {'status': 'NOT_RUN'})
            self.assertFalse(any(e['memory_eligible'] for e in result['events']))
            self.assertEqual(analyze_dialogue(rows(), dict(CONFIG, mode='shadow'))[
                'diagnostics']['shadow']['status'], 'FALLBACK')

    def test_tampered_markers_fail_even_if_counts_recomputed(self):
        genuine = joint.decode
        for corruption in ('duplicate', 'drop_type', 'drop_both', 'boolean'):
            def tamper(*args, **kwargs):
                result = genuine(*args, **kwargs)
                pool = result['argument_candidates']
                for item in pool:
                    evidence = item['evidence']
                    if types.MARKER not in evidence:
                        continue
                    if corruption == 'duplicate':
                        evidence.append(types.MARKER)
                    elif corruption.startswith('drop'):
                        evidence.remove(types.MARKER)
                        if corruption == 'drop_both':
                            evidence.remove(subject.STATE_MARKER)
                result['diagnostics'].update(state_subjects=subject.state_diagnostics(pool),
                                             subject_types=types.diagnostics(pool))
                if corruption == 'boolean':
                    result['diagnostics']['subject_types']['rescored'] = False
                return result

            with self.subTest(corruption=corruption), patch.object(joint, 'decode', side_effect=tamper):
                result = analyze_dialogue(rows(), CONFIG)
                self.assertEqual(result['diagnostics']['subject_types'], {'status': 'NOT_RUN'})
                self.assertFalse(result['consumer_views']['life']['events'])

    def test_50_turns_history_and_report_isolation(self):
        turns = [dict(speaker=('user', 'peer')[i % 2], text='她说：“我头晕了。”') for i in range(50)]
        original = deepcopy(turns)
        result = analyze_dialogue(turns, dict(CONFIG, bio_guard=True))
        self.assertEqual(turns, original)
        self.assertEqual(result['diagnostics']['errors'], {})
        self.assertEqual(result['diagnostics']['bio_guard']['status'], 'RUN')
        pool = [a for a in result['argument_candidates'] if types.MARKER in a['evidence']]
        self.assertGreater(len(pool), 0)
        self.assertLessEqual(len(pool), len(result['candidates']) * 8)
        for a in pool:
            self.assertEqual(a['span'][0], a['predicate'][0])
            self.assertLessEqual(a['span'][2], a['predicate'][1])
            self.assertIn(subject.STATE_MARKER, a['evidence'])
        self.assertFalse(result['consumer_views']['emotion']['self_reports'])
        self.assertFalse(result['consumer_views']['life']['events'])
