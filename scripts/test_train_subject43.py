"""Offline-only training checks for the predicate type experiment."""
from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch

from scripts import train_subject43 as train
from s90_lanes.argument import subject_type


class TypeTraining(TestCase):
    def test_roles_and_implicit_events(self):
        event = dict(predicate=[0, 3, 5], roles={'actor': [0, 2, 3]})
        events = [event, dict(event, implicit=True), dict(event, roles={}),
                  dict(event, roles={'actor': [0, 2, 3], 'experiencer': [0, 2, 3]}),
                  dict(predicate=event['predicate'], arguments=[dict(role='experiencer', span=[0, 2, 3])])]
        row = dict(turns=[dict(text='📎我纳闷了')], gold=dict(events=events))
        self.assertEqual(list(train.examples([row])), [('纳闷', '📎我', '了', i) for i in (0, 1)])

    def test_training_sources_and_deduplication(self):
        with patch.object(train, 'read_rows', return_value=[]) as unified, \
                patch.object(train, 'load', return_value=[]) as local, \
                patch.object(train, 'external', return_value=[]) as external:
            unique = list(train.samples())
        for loader in unified, local, external:
            loader.assert_called_once_with('train')
        self.assertEqual(len(unique), len({(tuple(sorted(v.items())), y) for _, v, y in unique}))

    def test_whole_word_folds_exclude_all_contexts(self):
        retained = set()

        def fit(rows, mode):
            retained.clear()
            retained.update(w for w, _, _ in rows)
            return {}

        def predict(model, vector):
            self.assertNotIn(vector['w'], retained)
            return .5

        rows = [(i, {'w': i, 'v': v}, v) for i in 'ABCDE' for v in (0, 1)]
        with patch.object(train, 'estimate', fit), patch.object(train, 'probability', predict):
            self.assertEqual(train.crossfit(rows, 'full'), {'tn': 5, 'fn': 5})

    @skipUnless(find_spec('sklearn'), 'offline fit stack required')
    def test_reproduce_on_same_training_stack(self):
        weights = train.estimate(list(train.samples()))
        reference = subject_type.load_model()
        self.assertEqual(weights.keys(), reference.keys())
        for key, expected in reference.items():
            self.assertAlmostEqual(weights[key], expected, places=5)
