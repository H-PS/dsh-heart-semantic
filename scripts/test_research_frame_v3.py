import unittest
import json
from dataclasses import asdict, replace
from unittest.mock import patch

from scripts import research_frame_v3 as study


class FrameEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = study.read_rows('dev')[:5]
        cls.scenes, cls.times = study.collect(cls.rows)

    def test_active_projection_reproduces_scoring_and_risk(self):
        original = [scene.result for scene in self.scenes]
        replayed = [study.project(scene, {frame.span for frame in scene.frames if frame.active})
                    for scene in self.scenes]
        self.assertEqual(study.score_all(self.rows, original), study.score_all(self.rows, replayed))
        self.assertEqual(study.summarize(self.rows, original, self.times),
                         study.summarize(self.rows, replayed, self.times))

    def test_baseline_and_corrupt_boost_are_not_accepted(self):
        first = self.scenes[0]
        with self.assertRaisesRegex(RuntimeError, 'route'):
            study.check_route(study.analyze_dialogue(first.turns))
        # Round-trip the public JSON contract. Frozen consumer views reject copy writes.
        changed = json.loads(json.dumps(first.result))
        changed['candidates'][0]['confidence'] = -1
        with self.assertRaisesRegex(RuntimeError, 'boost'):
            study.replay(first.turns, changed)

    def test_family_never_split_and_overlap_rejected(self):
        self.assertEqual(len({study.fold(row) for row in self.rows}), 1)
        with self.assertRaisesRegex(ValueError, 'family folds'):
            study.train_head(self.rows, self.scenes, 'score')
        with patch.object(study, 'read_rows', return_value=self.rows):
            with self.assertRaisesRegex(RuntimeError, 'overlap'):
                study.datasets()

    def test_null_and_pruning_cannot_invent_spans(self):
        scene = self.scenes[0]
        scores = [.5] * len(scene.frames)
        self.assertEqual(study.choose(scene, scores, .5), set())
        self.assertEqual(study.choose(scene, scores, .4, prune=True),
                         {frame.span for frame in scene.frames if frame.active})
        with self.assertRaises(ValueError):
            study.choose(scene, scores[1:], .4)
        with self.assertRaisesRegex(ValueError, 'invalid selected'):
            study.project(scene, {(999, 0, 1)})

    def test_features_do_not_depend_on_dev_labels_or_modify_inputs(self):
        original = self.scenes[0]
        scene = replace(original, result={})
        before = asdict(scene)
        for head in study.HEADS:
            generated = study.features(scene, head)
            self.assertEqual(len(generated), len(scene.frames))
            self.assertEqual(generated, study.features(original, head))
        self.assertEqual(before, asdict(scene))
        with self.assertRaisesRegex(ValueError, 'unknown frame'):
            study.features(scene, 'gold')
        with self.assertRaisesRegex(RuntimeError, 'changed'):
            study.verify_inputs({})
