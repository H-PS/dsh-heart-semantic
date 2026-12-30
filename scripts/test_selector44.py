from unittest import TestCase
from unittest.mock import patch

from scripts import selector44 as study
from scripts.research_segments11 import balanced_mass


class MultiDomain(TestCase):
    def test_balancing_preserves_total_mass_and_equalizes_domains(self):
        origins = ['primary'] * 556 + ['auxiliary'] * 724
        costs = balanced_mass(origins)
        self.assertAlmostEqual(sum(costs[:556]), 640.)
        self.assertAlmostEqual(sum(costs[556:]), 640.)
        self.assertEqual(balanced_mass([True, False]), [1., 1.])
        for missing in ([], ['target']):
            with self.assertRaises(ValueError):
                balanced_mass(missing)

    def test_clause_weighting_matches_explicit_repetition(self):
        try:
            import sklearn
        except ImportError:
            self.skipTest('optional fitting stack')

        def clauses(turns, pool, **options):
            for _ in range(pool):
                yield (0,), {(): {}, (0,): {'active': 1.}, (1,): {'other': 1.}}

        candidate = dict(span=[0, 0, 1])
        positive = (None, [candidate], {(0, 0, 1)})
        negative = (None, [candidate] * 3, set())
        with patch('scripts.research_segments11.lattice', side_effect=lambda turns, pool, **opts:
                   clauses(turns, len(pool), **opts)):
            weighted = study.train([positive, negative], domains=['primary', 'auxiliary'])
            one_negative = (None, [candidate], set())
            repeated = study.train([positive, positive, one_negative, one_negative])
            self.assertEqual(weighted, repeated)
            self.assertNotEqual(weighted, study.train([positive, negative]))
            for wrong in ([True], [True, False, False]):
                with self.assertRaises(ValueError):
                    study.train([positive, negative], domains=wrong)

    def test_seeds_use_utf16_and_repeated_occurrence(self):
        turns = [dict(speaker='A', text='🌱开了又开')]
        seed = dict(turns=turns, gold=[dict(turn=0, surface='开', occurrence=1)])
        example = study.normalize(seed, 'seed', 0)
        self.assertEqual(example['gold']['events'], [dict(predicate=[0, 5, 6], roles={})])
        self.assertNotIn('id', seed)

    def test_implicit_anchors_survive_normalization_without_role_leakage(self):
        turns = [dict(text='🍵再来', speaker='user')]
        event = dict(implicit=True, predicate=[0, 2, 4], roles=dict(theme=[0, 0, 2]))
        external = dict(events=[event], turns=turns)
        nested = dict(gold=dict(events=[event]), turns=turns)
        for domain, row in [('external', external), ('target', nested)]:
            result = study.normalize(row, domain, 0)
            self.assertEqual(result['gold']['events'], [dict(predicate=[0, 2, 4], roles={})])
            self.assertTrue(event['roles'])

    def test_projection_matches_augmented_dot_product_without_source_features(self):
        domains = ['target', 'seed']
        weights = {'width': 1.25, 'seed|width': -2, 'target|width': .75, 'seed|only': 8, 'target|cue': 3}
        features = dict(width=3, cue=2, only=1)
        vector = study.augment(domains, 0, features)
        output = study.project(weights, 'target')
        self.assertEqual(output, {'width': 2., 'cue': 3})
        self.assertEqual(sum(value * weights.get(key, 0) for key, value in vector.items()),
                         sum(value * output.get(key, 0) for key, value in features.items()))
        with self.assertRaises(ValueError):
            study.augment(domains, 0, {'seed|width': 2})

    def test_fitting_reads_only_train_sources(self):
        with patch.object(study, 'read_rows', return_value=[]) as target, \
                patch.object(study.api, 'load_split', return_value=[]) as seeds, \
                patch.object(study, 'argument', return_value=[]) as argument, \
                patch.object(study, 'external', return_value=[]) as external:
            study.sources()
        for loader in (target, seeds, argument, external):
            loader.assert_called_once_with('train')

    def test_omission_buckets_are_mutually_exclusive(self):
        predicates = [[0, index, index + 1] for index in range(6)]
        row = dict(gold=dict(events=[dict(predicate=span, roles={'actor': [0, 0, 1]}) for span in predicates]))
        candidates = [dict(predicate=span, evidence=[] if index == 3 else ['fusion:alternative'])
                      for index, span in enumerate(predicates[:5])]
        result = dict(events=[dict(predicate=[0, 0, 2]), dict(predicate=predicates[2])], candidates=candidates)
        self.assertEqual(study.omissions([row], [result]), dict(
            overlap_predicates=2, overlap_roles=2, inactive_predicates=1, inactive_roles=1,
            joint_predicates=1, joint_roles=1, unavailable_predicates=1, unavailable_roles=1))
