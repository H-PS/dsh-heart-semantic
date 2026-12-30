from unittest import TestCase
from unittest.mock import patch

from scripts import type43_research as research


class LocalTransfer(TestCase):
    def test_ambiguous_lexemes_abstain_and_leave_word_out_removes_both_labels(self):
        pairs = [('暖和', True), ('暖和', False), ('暖心', True)]
        vote = research.classify(pairs, 'position')
        self.assertFalse(vote('暖和'))
        self.assertTrue(vote('暖意'))
        self.assertEqual(research.leave_word_out(pairs, 'position'), dict(tp=1, fp=1, fn=1))

    def test_active_transfer_uses_positions_not_surface(self):
        candidates = [dict(span=[0, 2, 4], evidence=['fusion:alternative']),
                      dict(span=[0, 5, 7], evidence=[])]
        with patch.object(research, 'BASE_KIND', return_value='action'):
            actual = research.active_only([dict(text='🌦出发，出发')], candidates, lambda word: word == '出发')
        self.assertEqual(actual, {(0, 5, 7)})

    def test_installed_route_does_not_patch_subjects_or_change_predicate_proposals(self):
        turns = [dict(speaker='user', text='刚才我有点心酸。')]
        with patch.object(research, 'active_only', side_effect=AssertionError):
            original, _ = research.decode(turns, 'state', None)
            installed, _ = research.decode(turns, 'installed', None)
        self.assertEqual(research.proposals(original), research.proposals(installed))
        self.assertNotIn('subject_types', original['diagnostics'])
        self.assertEqual(installed['diagnostics']['subject_types']['status'], 'RUN')

    def test_invalid_boost_cannot_hide_changed_proposals(self):
        record = dict(predicate=[0, 0, 1], confidence=.6)
        boost = {'predicate': [0, 0, 1], 'from': .3, 'to': .7, 'reason': 'argument_role_support'}
        with self.assertRaisesRegex(RuntimeError, 'inconsistent candidate boost'):
            research.proposals(dict(candidates=[record], diagnostics=dict(joint_candidate_boosts=[boost])))
