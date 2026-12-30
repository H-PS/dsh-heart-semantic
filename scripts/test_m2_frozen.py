from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from baselines.s89_b import engine
from scripts.m2_frozen import families, freeze, inputs, proposals, replay
from scripts.trigger95 import Triggers


def cut(text):
    return [(char, "v") for char in text]


class FrozenInput(TestCase):
    def test_forged_word_provenance_and_missing_turn(self):
        turns = [dict(speaker="a", text="🌧甲乙丙丁戊己庚辛。")]
        pool, _ = freeze(turns, Triggers(1, None, None, cut))
        cue, *tail = pool.cues[0]
        self.assertTrue(pool.extras)
        for changed in (replace(pool, extras=frozenset()), replace(pool, cues=()),
                        replace(pool, cues=((replace(cue, word="坏"), *tail),)),
                        replace(pool, cues=((replace(cue, start=-1), *tail),)),
                        replace(pool, cues=((cue, cue, *tail),))):
            with self.assertRaises(ValueError):
                replay(turns, changed)

    def test_actual_prefix_binding_and_no_future_input(self):
        turns = [dict(speaker="a", text="🌧我买了雨伞。"), dict(speaker="b", text="明天再买一次。")]
        proposer = Triggers(2, None, None, cut)
        with patch.object(engine, "forced_path", side_effect=AssertionError):
            first, _ = freeze(turns[:1], proposer)
            full, parent = freeze(turns, proposer)
            self.assertEqual(first.cues, full.cues[:1])
            self.assertEqual(replay(turns, full)[0], parent)
        for key in ("speaker", "text"):
            changed = [dict(turns[0], **{key:"changed"}), turns[1]]
            with self.assertRaises(ValueError):
                replay(changed, full)
            with self.assertRaises(ValueError):
                full.signature(changed)

    def test_replay_never_regenerates_candidates_and_restores_hooks(self):
        turns = [dict(speaker="a", text="我买了咖啡。")]
        frozen, original = freeze(turns, Triggers(1, None, None, cut))
        saved = engine.propose, engine.paths
        with patch("baselines.s89_b.lattice.propose", side_effect=AssertionError):
            self.assertEqual(replay(turns, frozen)[0], original)
            with self.assertRaises(AttributeError):
                replay(turns, frozen, object())
        self.assertEqual(saved, (engine.propose, engine.paths))

    def test_fold_width_and_group_exclusion(self):
        train, dev, _ = inputs()
        grouped, full = proposals(train, cut)
        self.assertEqual(full.width, 3)
        self.assertFalse(set(grouped) & {r["family"] for r in dev})
        for (held, fit), width in zip(families(train), [3,3,3,2], strict=True):
            self.assertEqual({grouped[key].width for key in held}, {width})
            self.assertEqual(len(held), 10)
            self.assertFalse(held & {r["family"] for r in fit})
