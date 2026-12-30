"""Public paired controls for punctuation and whitespace at the end of a message."""
from unittest import TestCase

from s90_integrated.schema import utf16_length
from s90_lanes.integration import attribution38, report_scope
from s90_lanes.integration.tests.test_report_scope import journal
from s90_lanes.integration.tests.test_report_session58 import run, withdrawal
from s90_lanes.integration.tests.test_views56 import messages, personal


def tail(text):
    return report_scope._tail(text, attribution38._cues(text, True, True, True))


class CaptionEdges(TestCase):
    def test_decorations_cannot_take_the_place_of_the_sentence(self):
        for gap in ("\n\n", "\r\n\r\n", "\u2028\u2029", "\n　", "\v\f"):
            for end in ("", "……", "👩‍👧。", "🙂——", "？！"):
                body = "🎈我买了奶茶。" + gap + end
                with self.subTest(body=body):
                    self.assertEqual(tail(body), (0, 0, True))
                    rows = messages(body, "这是她的留言。", "我喝了奶茶。")
                    out = journal(rows, compare=True)
                    self.assertEqual(out["report_links"], [dict(reason="caption_last",
                        origin=[1, 0, 7], content=[0, 0, utf16_length(body)])])
                    self.assertNotIn([0, 3, 4], personal(out))
                    self.assertTrue(all(not arm["context"] for arm in (out["pas"], *out["arms"].values())))
                    self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])

    def test_quote_closes_then_new_sentence_can_be_credited(self):
        prefix = "她喊“🎈别动”，"
        text = prefix + "我害怕了。\n\n……"
        start = utf16_length(prefix)
        rows = messages(text, "这是他的原话。", "我喝了奶茶。")
        for out in (journal(rows), run(rows), run([*rows[:2], withdrawal("1"), rows[2]])):
            self.assertEqual(out["report_links"][0]["content"], [0, start, utf16_length(text)])
            self.assertNotIn([0, start + 1, start + 3], personal(out, "emotion"))
        self.assertIn([0, start + 1, start + 3], personal(journal([rows[0], rows[2]]), "emotion"))

    def test_separators_only_commit_at_a_new_content_boundary(self):
        prefix = "我喝了茶。\n\n🎈\n"
        text = prefix + "我买了奶茶。\n\n……"
        rows = messages("我买了花。", text, "以上都是他的留言。", "我喝了奶茶。")
        self.assertEqual(tail(text), (len(prefix), len(prefix), False))
        out = journal(rows)
        self.assertEqual([e["content"] for e in out["report_links"]],
                         [[1, utf16_length(prefix), utf16_length(text)]])
        self.assertIn([0, 1, 2], personal(out))
        self.assertIn([1, 1, 2], personal(out))
        for stop in ("“我喝了茶。”", "现在轮到我发言。", "引用结束。", "> 我买了花。"):
            self.assertEqual(tail("我买了茶。\n" + stop + "\n\n……")[:2], (None, None))
        self.assertEqual(tail("……\n👩‍👧。")[:2], (None, None))

    def test_missing_or_explicit_caption_with_trailing_blank(self):
        rows = messages("我买了奶茶。\n\n", "我喝了咖啡。", "这是她的原话。", "我喝了奶茶。")
        rows[2]["reply_to"] = ["0", 1]
        for allow in (True, False):
            rows[2]["allow_context"] = allow
            for out in (journal(rows), run(rows)):
                self.assertNotIn([0, 1, 2], personal(out))
                self.assertIn([1, 1, 2], personal(out))
                self.assertFalse(out["pas"]["context"])
