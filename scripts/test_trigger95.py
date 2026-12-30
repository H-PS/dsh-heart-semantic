from unittest import TestCase
from unittest.mock import Mock, patch

from baselines.s89_b import engine, lattice
from scripts import study_trigger95 as study
from scripts.trigger95 import Triggers, align, legal


def tagged(text):
    return [(char, "v") for char in text]


class TriggerTests(TestCase):
    def test_align_rejects_partial_changed_and_empty_tokens(self):
        for offered in ([('茶', 'n')], [('茶', 'n'), ('花', 'v')], [('', 'n')], [('茶壶', '')]):
            with self.assertRaises(ValueError):
                align('茶壶', lambda text: offered)
        self.assertEqual(align('🚲花花', tagged)[0], {(0, 1): 'v', (1, 2): 'v', (2, 3): 'v'})

    def test_no_identity_time_negation_or_quoted_marker(self):
        text = '我今天听说没有茶。'
        self.assertEqual(list(legal(text, 3)), [(7, 8)])

    def test_pos_adds_only_open_candidates_and_keeps_capacity(self):
        model = Triggers(1, None, None, tagged)
        text = '茶' * 43
        old = [lattice.Cue(2, 3, '茶', 'known', ('original',))]
        output = model.supplement(text, old, 'pos')
        self.assertEqual(len(output), 40)
        self.assertIn(old[0], output)
        self.assertEqual(len({(cue.start, cue.end) for cue in output}), 40)
        self.assertTrue(all(cue.kind == 'open' for cue in output if cue not in old))
        self.assertIs(model.supplement(text, output, 'union'), output)

    def test_character_arm_does_not_read_pos(self):
        head = Mock()
        head.winners.return_value = [('event', .8)]
        model = Triggers(1, head, None, Mock(side_effect=AssertionError))
        extra = model.supplement('茶', [], 'char')
        self.assertEqual(extra[0].signals, ('trigger95:char',))
        with self.assertRaises(ValueError):
            model.supplement('茶', [], 'unknown')

    def test_real_b_coordinates_and_restored_hooks(self):
        model = Triggers(1, None, None, tagged)
        hooks = engine.propose, engine.paths
        turns = [dict(speaker='user', text='🚲甲乙丙丁戊己庚辛。')]
        output, extras, chart, rejected, _ = study.infer(turns, model, 'pos')
        self.assertIn((0, 5, 6), extras)
        self.assertLessEqual(chart | rejected, extras)
        self.assertFalse(chart & rejected)
        self.assertEqual(output['diagnostics']['route'], 'external_b')
        with patch.object(model, 'supplement', side_effect=RuntimeError), self.assertRaises(RuntimeError):
            study.infer(turns, model, 'pos')
        self.assertEqual((engine.propose, engine.paths), hooks)

    def test_bound_to_actual_messages_not_forced_paths(self):
        train = study.inputs()[0]
        model = Triggers.fit(train[:10], tagged)
        examples = train[10:25:5]
        with patch.object(engine, 'forced_path', side_effect=AssertionError):
            report = study.evaluate(examples, {row['family']: model for row in examples})
        for arm in study.ARMS[1:]:
            counts = report[arm]['paired']['counts']
            self.assertEqual(counts['extra'], counts['on_chart'] + counts['below_floor'] + counts['path_pruned'])
