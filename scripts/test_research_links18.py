"""Regression guards for predicate-conditioned role experiments."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from scripts import research_links18 as study


class LinkStudyTests(unittest.TestCase):
    def test_fold_integrity(self):
        rows, _ = study.datasets()
        folds = list(study.checked_splits(rows))
        self.assertEqual([len(held) for _, held in folds], [40] * 5)
        training, held = folds[0]
        overlap = deepcopy(held)
        overlap[0] = dict(training[0], id=held[0]['id'], family=held[0]['family'])
        for broken, message in (([(training, overlap)], 'overlap'), (folds[:1], 'incomplete'),
                                ([folds[0], folds[0]], 'partition'), ([(training[:-1], held)], 'partition')):
            with self.subTest(message=message), patch.object(study, 'splits', return_value=broken), \
                    self.assertRaisesRegex(ValueError, message):
                list(study.checked_splits(rows))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            list(study.checked_splits(rows + rows[:1]))

    def test_feature_masks_and_negative_cost(self):
        samples = [({'prior': value, 'pair:actor': 1, 'pred:seed': .6}, label, hard)
                   for value, label, hard in ((.9, 1, False), (.3, 0, False), (.7, 0, True))]
        for name in study.METHODS:
            with self.subTest(name=name), patch.object(study, 'fit') as fit:
                study.head(samples, name)
                vectors, labels, ratio = fit.call_args.args
                self.assertEqual(ratio, 2 if name in ('hard', 'joint', 'pair') else 1)
                self.assertEqual(sum(labels), 1)
                for vector in vectors:
                    self.assertEqual('pair:actor' in vector, name == 'pair')
                    self.assertEqual('pred:seed' in vector, name in ('shape', 'joint', 'pair'))
        with self.assertRaises(ValueError):
            study.head(samples[:1], 'conditional')

    def test_route_preserves_geometry_and_isolation(self):
        turns = [{'speaker': '甲', 'text': '🌧我回来了。'}, {'speaker': '乙', 'text': '带伞了吗？'}]
        pool = study.api.predict_engine_candidates(turns)
        arguments = study.predict_arguments(turns, pool)
        context = study.resolve(turns, study._seed_events(pool, arguments))
        inputs = turns, pool, arguments, context
        saved = deepcopy(inputs)
        raw = list(study.ORIGINAL(*inputs))
        joint = list(study.enriched(*inputs))
        self.assertTrue(raw)
        for (original, base), (extended, vector) in zip(raw, joint, strict=True):
            self.assertEqual(original, extended)
            self.assertEqual({key: vector[key] for key in base}, base)
            self.assertIn('pred:seed', vector)
        self.assertEqual(inputs, saved)

    def test_drift_prevents_export(self):
        with patch.object(study, 'inputs', return_value={str(study.slots.BASE.relative_to(study.ROOT)): 'drift'}), \
                self.assertRaisesRegex(RuntimeError, 'reference weights'):
            study.compare(emit='conditional')
