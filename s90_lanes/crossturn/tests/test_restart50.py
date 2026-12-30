"""An edit inside a message must never consume a different preceding message."""
from unittest import TestCase

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.crossturn.api import resolve
from s90_lanes.crossturn.repairs import speech_edit
from s90_lanes.crossturn.tests.test_repairs import dialogue, event, analyze
from s90_lanes.integration.api import _validate_trace
from s90_lanes.joint.api import decode


class RestartScope(TestCase):
    def test_filled_pause_is_not_an_event_or_part_of_the_cue(self):
        for pause, marker in [('呃，', '不对'), (' 啊 , ', '我纠正一下'), ('噢，', '更正')]:
            with self.subTest(pause=pause):
                prefix = '我开了窗。🪁我寄了相片；' + pause
                rows = dialogue('我寄了花束。', prefix + marker + '，我寄了画报。')
                start = utf16_length(prefix[:prefix.index('寄')])
                action = [1, start, start+1]
                span = [1, utf16_length(prefix), utf16_length(prefix + marker)]
                other = [1, 1, 2]
                revision, = resolve(rows, [event(0), dict(predicate=other), dict(predicate=action)])['revisions']
                self.assertEqual((revision['predicate'], revision['span']), (action, span))
                self.assertFalse(revision.get('pending'))
                self.assertTrue(speech_edit(rows, 1).accepts(rows, [1, start, start+2]))
                self.assertFalse(speech_edit(rows, 1).accepts(rows, [1, start, start+3]))

    def test_restart_does_not_cross_content_or_withdraw_particle_repetition(self):
        for phrase in ('呃，不对，我寄了相片啊', '哦。更正，我寄了画报', '再想想，纠正，我寄了画报',
                       '呃，啊，不对，我寄了画报', '呃，不对，我寄了哦', '不对，我寄了 相片'):
            rows = dialogue('我寄了花束。', '我寄了相片；' + phrase + '。')
            with self.subTest(phrase=phrase):
                self.assertIsNone(speech_edit(rows, 1))
                self.assertFalse(resolve(rows, [event(0), event(1)])['revisions'])

    def test_evidence_binds_only_the_aligned_action(self):
        for cue in ('更正', '我纠正一下', '哎不对', '不对', '啊不对'):
            with self.subTest(cue=cue):
                lead = '我开了窗。🪭我寄了纸扇。 '
                rows = dialogue('我带了花束。', lead + cue + ' ，我寄了明信片。')
                action = [1, 8, 9]
                evidence = [1, utf16_length(lead), utf16_length(lead + cue)]
                edit = speech_edit(rows, 1)
                self.assertEqual(edit.evidence(1, rows[1]['text']), evidence)
                replacement = [1, evidence[2] + 3, evidence[2] + 4]
                records = [event(0)] + [dict(predicate=p) for p in
                                        ([1, 1, 2], action, [1, 10, 11], replacement)]
                revision, = resolve(rows, records)['revisions']
                self.assertEqual(revision['predicate'], action)
                self.assertEqual(revision['span'], evidence)
                self.assertNotIn('pending', revision)
                provenance = dict(type='correction', confirmed=True, span=evidence)
                _validate_trace(dict(predicate=action, revision_provenance=provenance), rows)
                for target in (replacement, [1, 1, 2], [1, 10, 11]):
                    with self.assertRaises(ContractError):
                        _validate_trace(dict(predicate=target, revision_provenance=provenance), rows)

    def test_ambiguous_restart_never_uses_previous_message(self):
        for text in ('他买了花束，更正一下，我买了饼干。', '我买了花束，我没更正，我买了饼干。',
                     '如果我买了花束，更正一下，我买了饼干。', '我买了花束，更正一下，我买了花束。',
                     '我看了照片，不对，我去了商店。', '我寄了信，啊不对，我寄了信。',
                     '她说：“我寄了信，更正一下，我寄了书。”', '我买了花束，更正一下，我买了饼干吗？',
                     '我买了花束，纠正一下，先留着。', '我买了花束，不对，我买了书，不对，我买了糖。'):
            with self.subTest(text=text):
                rows = dialogue('我带了花束。', text)
                self.assertIsNone(speech_edit(rows, 1))
                self.assertFalse(resolve(rows, [event(0), event(1)])['revisions'])
                forged = dict(predicate=[0, 1, 2], type='correction', turn=1,
                              span=[1, 0, utf16_length(text)])
                e, = decode(rows, [dict(predicate=[0, 1, 2], confidence=.98)], [],
                            dict(revisions=[forged]))['events']
                self.assertFalse(e.get('retracted'))

    def test_unrelated_history_and_correction_stay_separate(self):
        rows = dialogue('我寄了花瓶。', '🧺我买了红茶。更正一下，我买了凉茶。')
        result = analyze(rows)
        old, = [e for e in result['events'] if e.get('retracted')]
        self.assertEqual(old['predicate'], [1, 3, 4])
        self.assertEqual(old['revision_provenance']['span'], [1, 8, 12])
        self.assertFalse(old['memory_eligible'])
        self.assertEqual([e['predicate'] for e in result['consumer_views']['life']['events']],
                         [[0, 1, 2], [1, 14, 15]])
