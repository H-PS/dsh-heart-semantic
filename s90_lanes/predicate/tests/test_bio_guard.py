"""Bounded optional sequence scoring, with no model fitting in this suite."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.predicate import bio_guard as bio


def offers(turn):
    return [dict(span=[turn, k, k + 1], score=.75, evidence=[]) for k in (0, 1)]


class Budgets(TestCase):
    def test_long_history_skips_oversized_and_spends_budget_newest_first(self):
        turns = [dict(speaker='speaker', text='甲乙' * 128) for _ in range(50)]
        turns[48]['text'] += '丙'
        pool = [c for t in range(50) for c in offers(t)]
        before = deepcopy((turns, pool))
        seen = []

        def audit(text, series, active, model, edges):
            self.assertEqual(len(text), bio.MAX_TURN)
            self.assertEqual(len(series), len(text))
            self.assertEqual(len(active), 2)
            seen.append(len(text))
            return [(1, 2, 'theme')]

        with patch.object(bio, 'conflicts', audit):
            ranked, stats = bio.guard(turns, pool, pool, bio.load_model())
        self.assertEqual(sum(seen), bio.MAX_TOTAL)
        self.assertEqual(stats, dict(policy=bio.POLICY, decoded_turns=16, skipped_turns=34, demoted=16))
        self.assertEqual([x['span'][0] for x in ranked if bio.ALTERNATIVE in x['evidence']],
                         [*range(33, 48), 49])
        self.assertEqual(before, (turns, pool))

    def test_single_primary_never_runs_sequence_decode(self):
        turns = [dict(speaker='a', text='甲乙')]
        pool = offers(0)
        pool[-1]['evidence'] = [bio.ALTERNATIVE]
        with patch.object(bio, 'conflicts') as predict:
            out, stats = bio.guard(turns, pool, pool, bio.load_model())
        predict.assert_not_called()
        self.assertEqual(out, pool)
        self.assertEqual(stats['decoded_turns'], 0)

    def test_artifact_is_pinned_before_use(self):
        self.assertEqual(sha256(bio.MODEL.read_bytes()).hexdigest(), bio.MODEL_SHA256)
        bio.load_model.cache_clear()
        self.addCleanup(bio.load_model.cache_clear)
        with patch.object(bio, 'MODEL') as file:
            file.read_bytes.return_value = b'{}'
            with self.assertRaisesRegex(ValueError, 'artifact'):
                bio.load_model()
        self.assertEqual(bio.load_model()['scale'], 100_000)


class GuardRoutes(TestCase):
    turns = [dict(speaker='user', text='我吃了炒饭。')]

    def test_disagreement_survives_as_auditable_alternative_with_one_raw_pool(self):
        from s90_integrated import decode_dialogue
        from s90_lanes.predicate import api
        from s90_lanes.integration.api import _seed_events

        original = deepcopy(self.turns)
        baseline = decode_dialogue(self.turns, route='s90-engine')
        self.assertNotIn('bio_guard', baseline['diagnostics'])
        with patch.object(api, 'predict_candidates', wraps=api.predict_candidates) as propose, \
             patch('s90_lanes.integration.api._seed_events', wraps=_seed_events) as seed:
            result = decode_dialogue(self.turns, route='s90-engine-guard')
        propose.assert_called_once_with(original)
        self.assertEqual(self.turns, original)
        self.assertEqual(len([c for c in seed.call_args.args[0]
                              if bio.ALTERNATIVE not in c['evidence']]), 1)
        self.assertEqual([e['predicate'] for e in baseline['events']], [[0, 1, 2], [0, 3, 4]])
        self.assertEqual([e['predicate'] for e in result['events']], [[0, 1, 2]])
        self.assertEqual(result['diagnostics']['errors'], {})
        self.assertEqual(result['diagnostics']['bio_guard'], dict(
            status='RUN', model_sha256=bio.MODEL_SHA256, policy=bio.POLICY, decoded_turns=1,
            demoted=1, skipped_turns=0))
        for a, b in zip(baseline['candidates'], result['candidates'], strict=True):
            self.assertEqual(a['predicate'], b['predicate'])
            self.assertEqual(b['provenance']['route'], 's90-engine-guard')
            if b['predicate'] == [0, 3, 4]:
                self.assertIn(bio.POLICY + ':theme', b['evidence'])
                self.assertIn(bio.ALTERNATIVE, b['evidence'])

    def test_shadow_counts_and_no_promotion_on_failure(self):
        from s90_integrated import decode_dialogue
        from s90_lanes.integration import analyze_dialogue

        primary = analyze_dialogue(self.turns)
        config = dict(mode='shadow', bio_guard=True)
        shadow = analyze_dialogue(self.turns, config)
        self.assertEqual(shadow['diagnostics']['shadow']['bio_guard']['demoted'], 1)
        self.assertEqual(shadow['consumer_views'], primary['consumer_views'])
        with patch.object(bio, 'load_model', side_effect=FileNotFoundError('sensitive path')):
            failed = analyze_dialogue(self.turns, config)
            degraded = decode_dialogue(self.turns, route='s90-engine-guard')
            mixed = decode_dialogue(self.turns, shadow_routes=['s90-engine-guard', 's90-engine'])
        self.assertEqual(failed['events'], primary['events'])
        self.assertEqual(failed['diagnostics']['shadow']['status'], 'FALLBACK')
        self.assertEqual(failed['diagnostics']['shadow']['bio_guard'], {'status':'NOT_RUN'})
        self.assertEqual(degraded['diagnostics']['errors']['predicate'], 'FileNotFoundError')
        self.assertNotIn('sensitive path', str(degraded))
        self.assertFalse(any(e['memory_eligible'] for e in degraded['events']))
        self.assertEqual([s['status'] for s in mixed['diagnostics']['integration']['shadows']],
                         ['NOT_RUN', 'RUN'])
        self.assertEqual(mixed['events'], decode_dialogue(self.turns)['events'])

    def test_invalid_configuration_cannot_activate_the_experiment(self):
        from s90_lanes.integration import analyze_dialogue
        with patch.object(bio, 'load_model') as loader:
            for mode, guard in [('baseline', True), ('candidate', 'false'), ('joint', 1), ([], True)]:
                result = analyze_dialogue(self.turns, dict(mode=mode, bio_guard=guard))
                self.assertEqual(result['diagnostics']['route_mode'], 'baseline')
            loader.assert_not_called()

    def test_shadow_rejects_malformed_guard_metadata_without_exposing_content(self):
        from s90_lanes.integration import analyze_dialogue
        from s90_lanes.predicate import api

        pool, info = api.predict_guarded_candidates(self.turns)
        baseline = analyze_dialogue(self.turns)
        corrupt = deepcopy(pool)
        cut = next(c for c in corrupt if bio.POLICY + ':theme' in c['evidence'])
        cut['evidence'].remove(bio.ALTERNATIVE)
        cases = [(pool, bad) for bad in (
            None, dict(info, extra='synthetic marker'), dict(info, demoted=0),
            dict(info, demoted=True), dict(info, skipped_turns=-1),
            dict(info, decoded_turns=2), dict(info, decoded_turns=0),
            dict(info, policy='unknown'), dict(info, model_sha256='other'))]
        for value in cases + [(corrupt, info)]:
            with self.subTest(info=value[1]), patch.object(api, 'predict_guarded_candidates',
                                                           return_value=deepcopy(value)):
                observed = analyze_dialogue(self.turns, dict(mode='shadow', bio_guard=True))
                shadow = observed['diagnostics']['shadow']
                self.assertEqual(shadow['status'], 'FALLBACK')
                self.assertEqual(shadow['bio_guard'], {'status': 'NOT_RUN'})
                self.assertNotIn('synthetic marker', str(shadow))
                self.assertEqual(observed['consumer_views'], baseline['consumer_views'])
                self.assertEqual(observed['events'], baseline['events'])
