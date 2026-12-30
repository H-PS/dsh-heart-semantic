"""Source-bound, opt-in predicate voting at both public entry points."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import validate_result
from s90_lanes.crossturn import api as tracker
from s90_lanes.integration import api
from s90_lanes.joint import api as joint
from s90_lanes.predicate import api as predicate, consensus

ROUTE = 's90-engine-consensus'
CONFIG = dict(mode='candidate', state_subjects=True, subject_types=True, segment_consensus=True)
TURNS = [dict(speaker='user', text='🌅我今晚不去舞室了。请把增收改成减收。')]


class ConsensusRoute(TestCase):
    def test_votes_propagate_to_state_and_export_without_rewriting_the_pool(self):
        turns = deepcopy(TURNS)
        raw = predicate.predict_consensus_candidates(turns)
        expected = dict(consensus.diagnostics(raw), status='RUN')
        self.assertEqual((expected['promoted'], expected['demoted']), (1, 1))
        with patch.object(tracker, 'resolve', wraps=tracker.resolve) as resolve:
            result = decode_dialogue(turns, route=ROUTE)
        self.assertEqual(TURNS, turns)
        validate_result(result, turns)
        self.assertEqual(result['engine_version'], api.CONSENSUS_VERSION)
        self.assertEqual(result['diagnostics']['errors'], {})
        self.assertEqual(result['diagnostics']['segment_consensus'], expected)
        self.assertEqual([row['predicate'] for row in resolve.call_args.args[1]],
                         [row['span'] for row in raw if consensus.ALT not in row['evidence']])
        self.assertEqual([(row['predicate'], row['evidence']) for row in result['candidates']],
                         [(row['span'], row['evidence']) for row in raw])
        self.assertEqual([row['predicate'] for row in result['candidates']],
                         [row['span'] for row in predicate.predict_engine_candidates(turns)])
        for name in ('events', 'candidates', 'argument_candidates', 'triples', 'entities'):
            for row in result[name]:
                self.assertEqual(row['provenance']['route'], ROUTE)
                self.assertEqual(row['provenance']['artifact'], api.CONSENSUS_VERSION)
        self.assertEqual(result['triples'][0]['predicate'],
                         api.analyze_dialogue(turns, CONFIG)['triples'][0]['predicate'])

    def test_shadow_keeps_baseline_and_exports_only_counts(self):
        before = api.analyze_dialogue(TURNS)
        shadow = api.analyze_dialogue(TURNS, dict(CONFIG, mode='shadow'))
        for key in ('events', 'candidates', 'triples', 'argument_candidates', 'consumer_views'):
            self.assertEqual(before[key], shadow[key])
        report = shadow['diagnostics']['shadow']
        self.assertEqual(report['status'], 'RUN')
        self.assertEqual(report['segment_consensus']['demoted'], 1)
        self.assertNotIn('舞室', json.dumps(report, ensure_ascii=False))
        wrapper = decode_dialogue(TURNS, shadow_routes=[ROUTE])
        self.assertEqual(wrapper['events'], decode_dialogue(TURNS)['events'])
        self.assertEqual(wrapper['diagnostics']['integration']['shadows'][0]['status'], 'RUN')

    def test_bad_options_are_not_silently_combined(self):
        baseline = api.analyze_dialogue(TURNS)
        for bad in [dict(CONFIG, segment_consensus=v) for v in (0, 1, 'false', None)] + [dict(CONFIG, bio_guard=True)]:
            output = api.analyze_dialogue(TURNS, bad)
            self.assertEqual(output['events'], baseline['events'])
            self.assertEqual(output['diagnostics']['errors']['config'], 'invalid_segment_consensus')
        with patch.object(consensus, 'load_models', side_effect=AssertionError):
            for route in ('s90-engine', 's90-engine-types', 's90-engine-guard'):
                result = decode_dialogue(TURNS, route=route)
                self.assertEqual(result['diagnostics']['errors'], {})
                self.assertNotIn('segment_consensus', result['diagnostics'])
                self.assertEqual(result['engine_version'], api.ENGINE_VERSION)

    def test_missing_or_corrupted_voter_disables_consumer_and_shadow(self):
        for field in ('TARGET_SHA', 'AUXILIARY_SHA'):
            with patch.object(consensus, field, '0' * 64):
                result = api.analyze_dialogue(TURNS, CONFIG)
                self.assertEqual(result['diagnostics']['segment_consensus'], {'status': 'NOT_RUN'})
                self.assertEqual(result['diagnostics']['errors']['predicate'], 'ValueError')
                self.assertFalse(any(e['memory_eligible'] for e in result['events']))
                self.assertFalse(result['consumer_views']['life']['events'])
                self.assertEqual(api.analyze_dialogue(TURNS, dict(CONFIG, mode='shadow'))[
                    'diagnostics']['shadow']['status'], 'FALLBACK')
                self.assertEqual(decode_dialogue(TURNS, shadow_routes=[ROUTE])[
                    'diagnostics']['integration']['shadows'][0]['status'], 'NOT_RUN')

    def test_reject_post_vote_marker_swap_with_unchanged_counts(self):
        decode = joint.decode

        def swapped(*args, **kwargs):
            result = decode(*args, **kwargs)
            pool = result['candidates']
            first = next(c for c in pool if consensus.DROP in c['evidence'])
            other = next(c for c in pool if consensus.ALT in c['evidence'] and c is not first)
            first['evidence'], other['evidence'] = other['evidence'], first['evidence']
            return result

        with patch.object(joint, 'decode', side_effect=swapped):
            result = api.analyze_dialogue(TURNS, CONFIG)
            self.assertEqual(result['diagnostics']['errors']['joint'], 'ContractError')
            self.assertEqual(result['diagnostics']['segment_consensus'], {'status': 'NOT_RUN'})
            self.assertFalse(result['consumer_views']['life']['events'])

    def test_missing_state_graph_cannot_pass_as_full_consensus(self):
        with patch.object(tracker, 'resolve', return_value=dict(events=[], entities=[], diagnostics={})):
            result = api.analyze_dialogue(TURNS, CONFIG)
            self.assertEqual(result['diagnostics']['segment_consensus'], {'status': 'NOT_RUN'})
            self.assertTrue(result['diagnostics']['errors'])
