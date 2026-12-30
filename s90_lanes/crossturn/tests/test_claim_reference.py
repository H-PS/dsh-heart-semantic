"""Claim references must align to the original predicate and its argument."""
from copy import deepcopy
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.crossturn.api import resolve
from s90_lanes.crossturn.tests.test_repairs import analyze, dialogue, event
from s90_lanes.integration.api import _validate_trace
from s90_lanes.integration.shadow import build_shadow
from s90_lanes.integration.tests.test_focus import message
from s90_lanes.joint.api import decode


class ClaimReferences(TestCase):
    def test_same_noun_requires_action_and_time_alignment(self):
        turns = dialogue('周二我借了相机。', '周四我借了相机。', '周二我修了相机。', '周二借相机那句我收回。')
        for guard in (False, True):
            result = analyze(turns, guard)
            revised = [item for item in result['events'] if 'revision_provenance' in item]
            self.assertEqual([item['predicate'] for item in revised], [[0, 3, 4]])
            self.assertTrue(revised[0]['retracted'])
            self.assertEqual(revised[0]['revision_provenance']['target'],
                             dict(original=[0, 5, 7], mention=[3, 3, 5]))
            self.assertFalse(revised[0]['memory_eligible'])
            self.assertFalse(any(item['predicate'][0] == 3 for item in result['consumer_views']['life']['events']))

    def test_unmatched_reference_cannot_fall_back_to_recency(self):
        for control in ('我撤回借茶杯那句。', '红茶杯那句我收回。', '周二买茶杯那句说错了。',
                        '同事说，买茶杯那句我收回。', '我没说错。', '如果买茶杯那句我说错了，别怪我。',
                        '照我念，买茶杯那句我收回。', '买茶杯那句我收回吗？', '茶杯那句他撤回。',
                        '她写道：\n买茶杯那句我收回。', '撤回我买茶杯的申请。'):
            with self.subTest(control=control):
                self.assertFalse(resolve(dialogue('我买了茶杯。', control), [event(0)])['revisions'])
        self.assertFalse(resolve(dialogue('他买了茶杯。', '我撤回我买茶杯那句。'), [event(0)])['revisions'])

    def test_uncertainty_is_not_an_assertion_even_if_pending_bit_is_lost(self):
        turns = dialogue('我借了茶杯。', '茶杯那句我可能说错了。')
        context = resolve(turns, [event(0)])
        self.assertTrue(context['revisions'][0].pop('pending'))
        candidate = dict(predicate=[0, 1, 2], confidence=.99)
        args = [dict(candidate, role='theme', span=[0, 3, 5])]
        frame, = decode(turns, [candidate], args, context)['events']
        self.assertFalse(frame['revision_provenance']['confirmed'])
        self.assertFalse(frame.get('retracted') or frame['memory_eligible'])

    def test_joint_rechecks_predicate_and_utf16_link_not_only_equal_nouns(self):
        turns = dialogue('我借了🍐箱。', '我修了🍐箱。', '撤回我借🍐箱那句。')
        context = resolve(turns, [event(0, 6), event(1, 6)])
        revision, = context['revisions']
        self.assertEqual(revision['target'], dict(original=[0, 3, 6], mention=[2, 4, 7]))
        forged = deepcopy(context)
        forged['revisions'][0]['predicate'][0] = 1
        forged['revisions'][0]['target']['original'][0] = 1
        candidate = dict(predicate=[1, 1, 2], confidence=.99)
        args = [dict(candidate, role='theme', span=[1, 3, 6])]
        frame, = decode(turns, [candidate], args, forged)['events']
        self.assertNotIn('revision_provenance', frame)

    def test_old_claim_window_ownership_and_duplicate_control(self):
        for distance in (49, 50):
            turns = dialogue('我寄了花瓶。', *(['好。'] * (distance - 2)), '我寄了花瓶。', '花瓶寄了那句我说错了。')
            turns[-2]['speaker'] = 'B'
            revisions = resolve(turns, [event(0), event(distance - 1)])['revisions']
            self.assertEqual([item['predicate'] for item in revisions], [[0, 1, 2]] if distance == 49 else [])
        turns = dialogue('我寄了花瓶。', '寄花瓶那句我收回。', '寄花瓶那句我收回。')
        control = dict(predicate=[1, 0, 1], roles=dict(theme=[1, 1, 3]))
        self.assertEqual(len(resolve(turns, [event(0), control])['revisions']), 1)

    def test_shared_topic_stays_pending_when_no_action_disambiguates(self):
        turns = dialogue('我修了相机。', '我借了相机。', '相机那句我撤回。')
        revisions = resolve(turns, [event(0), event(1)])['revisions']
        self.assertEqual([row['pending'] for row in revisions], [True, True])


class InlineRepairs(TestCase):
    def test_first_person_repair_is_local_and_directional(self):
        turns = dialogue('我买了花瓶。', '我借了画册。我买了相机。口误，我买了电脑。')
        for guard in (False, True):
            result = analyze(turns, guard)
            self.assertEqual([item['predicate'] for item in result['consumer_views']['life']['events']],
                             [[0, 1, 2], [1, 1, 2], [1, 16, 17]])
            revised, = [item for item in result['events'] if item.get('retracted')]
            self.assertEqual(revised['predicate'], [1, 7, 8])
            self.assertEqual(revised['revision_provenance'], dict(type='correction', confirmed=True, span=[1, 12, 14]))

    def test_shadow_projects_same_turn_evidence_after_filtering(self):
        text = '🎁我买了礼盒。哎，说错了，我买了茶杯。'
        rows = [message('hidden', '我寄了信。', allow_context=False), message('now', text)]
        output = build_shadow(rows, scope='room', self_speaker='A', mode='candidate')
        self.assertTrue(output['healthy'])
        self.assertEqual(output['pas']['current']['text'], text)
        views = output['consumer_views']
        old, = [item for item in views['core']['events'] if item.get('retracted')]
        self.assertEqual(old['predicate'], [1, 3, 4])
        self.assertEqual(old['revision_provenance']['span'], [1, 10, 13])
        self.assertEqual([item['predicate'] for item in views['life']['events']], [[1, 15, 16]])

    def test_untrusted_context_cannot_reverse_or_shift_inline_edit(self):
        turns = dialogue('我喝了牛奶，我说错了，我喝了红茶。')
        context = resolve(turns, [event(0)])
        original, = context['revisions']
        self.assertEqual(original['span'], [0, 6, 10])
        for change in (dict(predicate=[0, 12, 13]), dict(span=[0, 7, 9]), dict(type='cancel'),
                       dict(span=[0, 0, 10]), dict(target={})):
            revision = dict(original, **change)
            candidate = dict(predicate=revision['predicate'], confidence=.99)
            frames = decode(turns, [candidate], [], dict(revisions=[revision]))['events']
            self.assertTrue(frames)
            self.assertNotIn('revision_provenance', frames[0])
            with self.assertRaises(ContractError):
                _validate_trace(dict(candidate, revision_provenance=dict(revision, confirmed=True)), turns)

    def test_reaction_does_not_authorize_foreign_or_hypothetical_repair(self):
        for text in ('他寄了花瓶，哎，口误。', '我寄了花瓶，假如我说错了，你提醒我。',
                     '我听他说，我寄了花瓶，口误。', '我寄了花瓶，我说错了吗？',
                     '我寄了花瓶，你说错了。', '我寄了花瓶，口误，我没寄，说错了。'):
            with self.subTest(text=text):
                self.assertFalse(resolve(dialogue(text), [event(0)])['revisions'])
