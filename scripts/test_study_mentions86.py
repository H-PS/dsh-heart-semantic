import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts import study_mentions86 as study


class Mentions(unittest.TestCase):
    def test_offsets_and_lattice(self):
        cut = lambda text: [(ch, 'n') for ch in text]
        spans = dict(study.mentions("🛶蓝船", cut))
        self.assertEqual(set(spans), {(2, 3), (3, 4), (2, 4)})
        self.assertNotIn("word:蓝船", spans[(2, 4)])
        with self.assertRaisesRegex(ValueError, "misaligned"):
            list(study.mentions("🛶蓝船", lambda text: [("船", "n")]))
        with patch.object(study, "probability", return_value=.6):
            self.assertEqual(len(study.beam("悬崖边上有树", cut, {})), study.WIDTH)

    def test_protect_local_and_transfer(self):
        predicate = (1, 0, 1)
        def item(i, turn, score, evidence):
            return dict(predicate=list(predicate), role="theme", span=[turn, i, i + 1],
                        confidence=score, evidence=evidence)
        pool = [item(i, 1, .2, []) for i in range(study.link._LIMIT)]
        pool[0] = item(0, 0, .1, [study.transfer57._SLOT])
        original = deepcopy(pool)
        with patch.object(study.transfer57, "_best", side_effect=lambda *args: item(99, 0, .95, [])):
            self.assertEqual(study.admit(pool, {predicate: []}, {}), original)
            self.assertEqual(pool, original)
            pool[-1] = item(44, 0, .4, [])
            chosen = study.admit(pool, {predicate: []}, {}, diagnostic=True)
            self.assertEqual(chosen[-1]["span"], [0, 99, 100])
            self.assertEqual(chosen[-1]["confidence"], .5)
            self.assertEqual(chosen[:-1], original[:-1])

    def test_hook_restored(self):
        refine = study.transfer57.refine
        with patch.object(study, "decode_dialogue", return_value={}), self.assertRaises(RuntimeError):
            study.infer([], None)
        self.assertIs(study.transfer57.refine, refine)
