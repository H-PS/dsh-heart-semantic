"""Public, synthetic contrasts for multiline attribution in consumer views."""
from copy import deepcopy
import re
from unittest import TestCase

from s90_integrated.schema import utf16_offsets
from s90_lanes.integration import analyze_dialogue
from s90_lanes.integration.attribution38 import in_report, report_ranges
from s90_lanes.integration.tests.test_api import event, result
from s90_lanes.integration.views import consumer_views


CONTRASTS = (
    ("🎐阿岚的来信如下\r\n　我喜欢风铃。\r\n　我买了竹笛。", "--"),
    ("她的留言是：\n我喜欢蓝莓。\n我也喜欢橙子。", "--"),
    ("他写道: \r我买了墨水。", "-"),
    ("收到的邮件内容如下：\n\n🐚我喜欢海滩。", "-"),
    ("便条上写着：\n我买了手套。", "-"),
    ("她说：\n我喜欢油画，\n但是我也喜欢水彩。", "--"),
    ("原文如下\u2028我喜欢雨声。", "-"),
    ("我喜欢陶器。\n她的回信如下\n我喜欢竹编，至于我，我喜欢陶器。", "+-+"),
    ("他的短信：\n我喜欢烤梨。\n　\n我喜欢冰茶。", "-+"),
    ("老师的答复如下：\n  我喜欢木工。\n  我买了刨子。\n我喜欢剪纸。", "--+"),
    ("她的原话是\n我喜欢豆花， 我倒是喜欢面茶。", "-+"),
    ("她的回复如下\n我喜欢星星。\n我的感受是：我喜欢月亮。", "-+"),
    ("她的原文如下：\n「我喜欢蓝莓。」我喜欢芒果。", "-+"),
    ("他留言：\n“我喜欢秋天。\n我喜欢霜。”\n我喜欢春天。", "--+"),
    ("他的留言：\n我买了笛子。\n\n我买了鼓。\n回信如下\n我买了琴。", "-+-"),
    ("我的感受如下：\n我喜欢薄荷。", "+"),
    ("说说我自己：\n我喜欢稻田。", "+"),
    ("我看完了她的留言\n我喜欢这种字体。", "+"),
    ("原话是我写的。\n我买了墨水。", "+"),
    ("好消息：\n我买了车票。", "+"),
    ("今天的收获如下\n我买了奶酪。\n我喜欢奶酪。", "++"),
    ("听完他说\n我喜欢上了民谣。", "+"),
    ("我说实话：\n我喜欢安静。", "+"),
    ("12:30\n我买了菜。", "+"),
    ("她的原话如下图。\n我喜欢这张图。", "+"),
)

FOLLOW_UP = (
    ("老实说：\n我喜欢早起。", "+"),
    ("对我来说：\n我喜欢早起。", "+"),
    ("我想说：\n我喜欢早起。", "+"),
    ("我今天想谈谈这本小说：\n我喜欢结局。", "+"),
    ("他的原话如下\n我倒是喜欢早起。", "-"),
    ("她的原话如下\n我喜欢早起。\n换我说：\n我喜欢晚睡。", "-+"),
    ("她的原话如下\n> 我喜欢桂花\n> 我喜欢月季\n我喜欢水仙。", "--+"),
    ("她写道\n我喜欢早起。", "-"),
    ("🤔她的消息如下：\n我喜欢早起。", "-"),
    ("她的原话是：“他写道：\n我喜欢早起。”我喜欢晚睡。", "-+"),
    ("她说：\n我喜欢早起。\n我：\n我喜欢晚睡。", "-+"),
)


def probes(text):
    offsets = utf16_offsets(text)
    for match in re.finditer("喜欢|买", text):
        subject = text.rindex("我", 0, match.start())
        feeling = match.group() == "喜欢"
        yield event(id=str(match.start()), kind="mental" if feeling else "action",
                    predicate=[0, offsets[match.start()], offsets[match.end()]],
                    arguments=[dict(role="experiencer" if feeling else "actor",
                                    span=[0, offsets[subject], offsets[subject + 1]])])


def consume(texts, frames):
    turns = [dict(speaker="user", text=text) for text in texts]
    return consumer_views(result(*frames), turns, self_speaker="user", threshold=.6)


class AttributionTests(TestCase):
    def test_credits_select_their_own_content_in_original_coordinates(self):
        for text, signs in (
                ('🎐朋友说：\r\n\ufffc我喜欢金鱼。\r\n\r\n我喜欢海星。', '-+'),
                ('我喜欢木雕。我喜欢剪纸。——这是他的原话。', '+-'),
                ('我喜欢花。——这不是她的原话。我喜欢茶。', '++'),
                ('她写道：\n  我喜欢陶器。\n\n我喜欢泥塑。\n以上是她的原话。\n我喜欢水墨。', '--+'),
                ('我喜欢芦苇。\n她说：\n我喜欢湖泊。\n现在轮到我发言，我喜欢海岸。', '+-+'),
                ('我喜欢晚霞。\n“以上是她的原话。”我喜欢日落。', '++'),
                ('我喜欢蓝天。\n我喜欢白云。\n以上几句都是他的发言。', '--')):
            with self.subTest(text=text):
                frames = list(probes(text))
                personal = [frame for frame, sign in zip(frames, signs, strict=True) if sign == '+']
                views = consume([text], frames)
                self.assertEqual(views['life']['events'], personal)
                self.assertEqual(views['emotion']['self_reports'], personal)
                self.assertEqual(views['core']['events'], frames)

    def test_disjoint_boundaries_with_multiple_credits_and_surrogate_pairs(self):
        text = '🎐他写道：\n我喜欢瓜。\n\n我喜欢梨。——她说。\n> 我喜欢桃。\n我喜欢杏。'
        ranges = report_ranges(text)
        self.assertEqual(len(ranges), 3)
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:])))
        offsets = utf16_offsets(text)
        for start in offsets:
            for end in offsets:
                overlap = any(max(start, left) < min(end, right) for left, right in ranges)
                self.assertEqual(in_report([0, start, end], [ranges]), overlap)

    def test_line_boundaries_do_not_depend_on_trailing_newline(self):
        for separator in ('\n', '\r\n', '\r', '\u2028', '\u2029', '\v', '\f', '\x85', '\x1c', '\x1d', '\x1e'):
            for suffix in ('', '\n'):
                text = '朋友说：' + separator + '我喜欢音乐。' + suffix
                frame, = probes(text)
                self.assertTrue(in_report(frame['predicate'], [report_ranges(text)]))

    def test_quoting_has_priority_over_embedded_speaker_changes(self):
        for text, signs in (
                ('她的留言如下\n我喜欢小提琴，「朋友说，至于我，我喜欢二胡。」我喜欢钢琴。\n\n我喜欢笛子。', '---+'),
                ('> 我喜欢风筝。', '-'),
                ('＞ 我喜欢夜景。\r\n> 我喜欢星空。\r\n我喜欢日出。', '--+'),
                ('我喜欢晚霞。\n她问道\n我喜欢日出。\n\n我喜欢云。', '+-+')):
            with self.subTest(text=text):
                frames = list(probes(text))
                personal = [frame for frame, sign in zip(frames, signs, strict=True) if sign == '+']
                self.assertEqual(consume([text], frames)['life']['events'], personal)

    def test_many_report_boundaries_are_half_open_utf16(self):
        chunk = '🍊来信如下\r\n我喜欢阳光。\r\n\r\n'
        ranges = report_ranges(chunk * 500)
        self.assertEqual(len(ranges), 500)
        width = utf16_offsets(chunk)[-1]
        for index, (start, end) in enumerate(ranges):
            self.assertEqual((start, end), (index * width + 8, (index + 1) * width - 2))
            self.assertFalse(in_report([0, start - 1, start], [ranges]))
            self.assertTrue(in_report([0, start - 1, start + 1], [ranges]))
            self.assertFalse(in_report([0, end, end + 1], [ranges]))

    def test_only_scoped_predicates_and_subjects_lose_personal_use(self):
        for text, signs in CONTRASTS + FOLLOW_UP:
            with self.subTest(text=text):
                frames = list(probes(text))
                before = deepcopy(frames)
                personal = [frame for frame, sign in zip(frames, signs, strict=True) if sign == "+"]
                views = consume([text], frames)
                self.assertEqual(frames, before)
                self.assertEqual(views["core"]["events"], before)
                self.assertEqual(views["emotion"]["events"], [frame for frame in frames if frame["kind"] == "mental"])
                self.assertEqual(views["life"]["events"], personal)
                self.assertEqual(views["emotion"]["self_reports"],
                                 [frame for frame in personal if frame["kind"] == "mental"])

    def test_history_anchor_keeps_its_own_scope_without_spilling_into_next_turn(self):
        previous = "🍃我喜欢枫叶。\n她的回信如下\n我喜欢松针。"
        direct, reported = probes(previous)
        for anchor in (direct, reported):
            with self.subTest(anchor=anchor["predicate"]):
                current = event(predicate=[1, 0, 2], arguments=anchor["arguments"])
                views = consume([previous, "喜欢银杏。"], [current])
                self.assertEqual(views["life"]["events"], [current] if anchor is direct else [])

    def test_no_subject_shortcut_or_inferred_permission(self):
        text = "她的回信如下\n喜欢松针。\n\n喜欢银杏。"
        for marker in (dict(subject_is_self=True), dict(source="self")):
            frames = [event(predicate=[0, match.start(), match.end()], arguments=[], **marker)
                      for match in re.finditer("喜欢", text)]
            self.assertEqual(consume([text], frames)["life"]["events"], frames[1:])
            frames[1]["memory_eligible"] = False
            self.assertFalse(consume([text], frames)["life"]["events"])

    def test_candidate_keeps_direct_report_after_return_to_speaker(self):
        text = "她的回信如下\n我喜欢陶器，至于我，我喜欢橙子。"
        output = analyze_dialogue([dict(speaker="user", text=text)], dict(mode="candidate"))
        self.assertEqual(output["diagnostics"]["selected"], "candidate")
        self.assertFalse(output["diagnostics"]["errors"])
        views = output["consumer_views"]
        self.assertEqual(views["core"]["events"], output["events"])
        for frame, allowed in zip(probes(text), (False, True), strict=True):
            original, = [item for item in views["core"]["events"] if item["predicate"] == frame["predicate"]]
            self.assertIn(original, views["emotion"]["events"])
            self.assertEqual(original in views["life"]["events"], allowed)
            self.assertEqual(original in views["emotion"]["self_reports"], allowed)


class InlineUtteranceTests(TestCase):
    def test_inline_statement_ends_without_licensing_the_next_sentence(self):
        for heading in ("🎐小乔的原话是：", "转来的原句:", "他发来一句："):
            for stop in ("。", "！", "？", "；", "!?"):
                with self.subTest(heading=heading, stop=stop):
                    quoted = "我喜欢木雕，我买了两件" + stop
                    text = heading + quoted + "我喜欢编织。"
                    offsets = utf16_offsets(text)
                    self.assertEqual(report_ranges(text), ((offsets[len(heading)], offsets[len(heading + quoted)]),))
                    frames = list(probes(text))
                    views = consume([text], frames)
                    self.assertEqual(views["life"]["events"], frames[-1:])
                    self.assertEqual(views["emotion"]["self_reports"], frames[-1:])
                    self.assertEqual(views["core"]["events"], frames)

    def test_do_not_truncate_multiline_blocks_or_aggregate_credits(self):
        for text in ("他的原话是：\n我喜欢雨声。我喜欢风声。",
                     "他的原话是：我喜欢雨声。\n我喜欢风声。",
                     "他的原话如下：我喜欢雨声。我喜欢风声。",
                     "他的短信是：我喜欢雨声。我喜欢风声。",
                     "他的原话是：我喜欢雨声。我喜欢风声。以上都是他的原话。",
                     "他的原话是：我喜欢雨声。我喜欢风声。这是她的留言。",
                     "他的原话是：我喜欢雨声。她说：我喜欢风声。"):
            with self.subTest(text=text):
                views = consume([text], list(probes(text)))
                self.assertFalse(views["life"]["events"])
                self.assertFalse(views["emotion"]["self_reports"])

    def test_inner_quotes_are_not_sentence_breaks_and_explicit_end_wins(self):
        for mid in ("我喜欢「春水」，", "我喜欢“是真的吗？”这个题目，", "我喜欢春水。"):
            tail = "原文到此为止。" if mid.endswith("。") else ""
            text = "🎐他的原话是：" + mid + "我喜欢画画。" + tail + "我喜欢木工。"
            frames = list(probes(text))
            self.assertEqual(consume([text], frames)["life"]["events"], frames[-1:])
        text = "他的原话是：我喜欢春水。我喜欢画画。现在轮到我说，我喜欢木工。引用结束。"
        frames = list(probes(text))
        self.assertEqual(consume([text], frames)["life"]["events"], frames[-1:])

    def test_trailing_blank_lines_do_not_turn_inline_content_into_a_block(self):
        text = "🎐他的原话是：我喜欢泥塑。我喜欢湖水。"
        expected = report_ranges(text)
        for suffix in ("\n", "\r\n", "\u2028", " \n\n"):
            self.assertEqual(report_ranges(text + suffix), expected)
