"""Controls for selected-edge ablations. No model fitting needed for these tests."""
from unittest import TestCase
from unittest.mock import patch

from scripts import research_history52 as study
from scripts.test_history48_probe import argument, candidate


class EdgeTests(TestCase):
    def test_utf16_rival_and_identity_exclusion(self):
        turns = [dict(speaker='person_x', text='买🪴。'), dict(speaker='person_y', text='收了吗？')]
        candidates = [dict(candidate(i), kind='explicit') for i in range(2)]
        edge = argument(1, score=.9)
        local = argument(1, origin=1, end=2, score=.6)
        batch = study.geometry(turns, candidates, [argument(0), edge, local])
        (key, (scores, geo, shape)), = batch([edge])
        self.assertEqual(key, ((1, 0, 1), 'theme', (0, 1, 3)))
        self.assertEqual((scores['local'], scores['rival'], scores['mention']), (.6, .6, .8))
        self.assertEqual((geo['width'], geo['paired'], geo['target_question']), (1, 0, 1))
        self.assertNotIn('🪴', str(shape))
        self.assertNotIn('person_', str(shape))
        self.assertFalse(list(batch([local])))
        with self.assertRaisesRegex(ValueError, 'outside'):
            list(batch([argument(0, origin=1)]))

    def test_float32_splits_and_unanimous_rejection(self):
        tree = [('x', .5, 1, 2), (.2,), (.9,)]
        self.assertEqual(study.forest_score([tree], {'x': .500000001}), .2)
        self.assertEqual(study.forest_score([tree], {'x': .50001}), .9)
        models = {name: dict(bias=1 if name == 'scores' else -1) for name in study.ARMS[:3]}
        models.update(extra=[tree], forest=[tree])
        # A single positive vote keeps an edge. These arms require agreement to drop it.
        self.assertFalse(study.allow(models, 'agree', ({}, {}, {})))
        self.assertTrue(study.allow(models, 'unanimous', ({}, {}, {})))
        self.assertTrue(study.allow(models, 'agree', ({}, {}, {'x': 1})))
        with self.assertRaises(ValueError):
            study.allow(models, 'unknown', ())

    def test_trace_and_fold_corruption(self):
        row = dict(id='x', gold=dict(events=[]))
        with self.assertRaisesRegex(ValueError, 'unselected'):
            study.samples([row], {'x': dict(triples=[])}, [{study.old.key(argument(1)): ()}])
        with patch.object(study, 'splits', return_value=[]):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                study.validate([row], {'x': []})
        with patch.object(study, 'splits', return_value=[([], [row]), ([], [row])]), \
                patch.object(study, 'train', return_value={}):
            with self.assertRaisesRegex(ValueError, 'reused'):
                study.validate([row], {'x': []})

    def test_no_replacement_or_local_pruning(self):
        event = dict(predicate=[1, 0, 1], memory_eligible=False, unresolved=True)
        row = dict(id='x', gold=dict(events=[]))
        out = dict(events=[event], triples=[], candidates=[], argument_candidates=[])
        for before, after in [(out, dict(out, triples=[argument(1)])),
                              (dict(out, triples=[argument(1, origin=1)]), out)]:
            with self.assertRaisesRegex(ValueError, 'unexpected link change'):
                study.compare([row], {'x': after}, {'x': before})
