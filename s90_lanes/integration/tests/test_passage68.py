"""Public regression controls on clause boundaries in a versioned dialogue."""
from unittest import TestCase

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import views56
from .test_report_session58 import run, withdrawal
from .test_views56 import messages, personal

OPTIONS = dict(scope='local', self_speaker='A', modal_policy='passage')
TARGET = '我喝了咖啡。'
NEXT = '我又喝了咖啡。'
BACK = '这点我不确定'


def project(rows):
    return views56.build_journal(rows, compare=True, **OPTIONS)


class Passage(TestCase):
    def test_layout_only_at_edge(self):
        for gap in ('\n', '\r\n', '\u2028\u2029', '　\n👩‍👧\n \t', '\v', '\n\n\n'):
            with self.subTest(gap=gap):
                rows = messages('🫧我梦见：\n👍🏼', gap + TARGET + '我买了地图。', NEXT)
                out = project(rows)
                start = utf16_length(gap)
                self.assertEqual(out['consumer_version'], 'report-continuity/7')
                self.assertEqual(out['report_links'], [dict(
                    origin=[0, 3, 5], content=[1, start, start + 6], reason='modal_forward')])
                self.assertEqual(out, run(rows, views56.ReportSession(**OPTIONS)))
                self.assertNotIn([1, start + 1, start + 2], personal(out))
                self.assertIn([1, start + 7, start + 8], personal(out))
                for arm in [out['pas'], *out['arms'].values()]:
                    self.assertFalse(any(m['turn'] == 1 for m in arm['context']))

    def test_after_inherited_quote_uses_absolute_offsets(self):
        rows = messages('小冬说：“', '🫧嗯。”我猜：\n😀', '\n'+TARGET, NEXT)
        out = project(rows)
        self.assertEqual(out['report_links'][-1], dict(
            origin=[1, 6, 7], content=[2, 1, 7], reason='modal_forward'))
        self.assertNotIn([2, 2, 3], personal(out))

    def test_do_not_cross_report_or_resume_marker(self):
        for lead in ('“我以为：”🌙', '她说：我以为：\n😀', '我以为：\n？', '我以为：\n她回来了。'):
            with self.subTest(lead=lead):
                out = project(messages(lead, TARGET, NEXT))
                self.assertFalse([e for e in out['report_links'] if e['reason'] == 'modal_forward'])
        for prefix in ('\n“好。”', '\n> 日记\n', '\n但是', '\n😀\n轮到我发言。', '\n？\n'):
            with self.subTest(prefix=prefix):
                out = project(messages('我梦见：', prefix+TARGET, NEXT))
                self.assertFalse([e for e in out['report_links'] if e['reason'] == 'modal_forward'])

    def test_explicit_credit_and_line_bound_evaluation(self):
        for text in ('🫧' + BACK + '。——小夏说', BACK+'。这是她的原话。', '“'+BACK+'。”'):
            with self.subTest(text=text):
                out = project(messages(TARGET, text, NEXT))
                self.assertFalse(out['report_links'])
                self.assertIn([0, 1, 2], personal(out))
        # The upstream window hides marked block quotes entirely. A hidden
        # origin must retain its gap veto without claiming an observed cue.
        hidden = project(messages(TARGET, '> '+BACK+'。', NEXT))
        self.assertIsNone(hidden['sources'][1])
        self.assertTrue(hidden['report_links'])
        self.assertTrue(all(e['origin'] is None for e in hidden['report_links']))
        for gap in ('\n', '\r\n', '\v', '\u0085', '\u2028', '\u2029'):
            with self.subTest(gap=gap):
                out = project(messages(TARGET, '😀'+BACK+gap+'我买了地图。', NEXT))
                self.assertEqual(out['report_links'], [dict(
                    origin=[1, 5, 8], content=[0, 0, 6], reason='modal_backward')])
                self.assertNotIn([0, 1, 2], personal(out))

    def test_invalidated_cue_with_duplicate_and_current_version(self):
        rows = messages('我梦见：\n👩‍👧', '\r\n'+TARGET, NEXT)
        history = [rows[0], rows[1], rows[0], withdrawal('0'), rows[2]]
        out = run(history, views56.ReportSession(**OPTIONS))
        self.assertEqual(out['report_links'], [dict(
            reason='prior_restriction', content=[0, 2, 8], origin=None)])
        self.assertNotIn('梦见', str(out))
        self.assertEqual(out['pas']['current']['text'], NEXT)
        with self.assertRaises(ContractError):
            views56.ReportSession(**dict(OPTIONS, modal_policy='Passage'))
