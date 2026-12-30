"""Public development controls for one or several sentences per delivery."""
from unittest import TestCase

from s90_integrated.schema import utf16_length
from s90_lanes.integration.tests.test_report_scope import journal
from s90_lanes.integration.tests.test_report_session58 import run, withdrawal
from s90_lanes.integration.tests.test_views56 import messages, personal


class PassageCredits(TestCase):
    def test_new_sentence_with_aggregate_credit_reaches_earlier_versions(self):
        for prefix in ("🌧️我丢了伞。", "我丢了伞。\n", "我丢了伞。还淋湿了。"):
            for credit in ("以上几句都是他的原话。", "以上都是她的留言。"):
                rows = messages("我买了奶茶。", "我害怕了。", prefix + credit + "现在轮到我发言。", "我喝了奶茶。")
                for out in (run(rows), journal(rows, compare=True)):
                    with self.subTest(prefix=prefix, credit=credit):
                        origin = [2, utf16_length(prefix), utf16_length(prefix + credit)]
                        self.assertEqual([e["origin"] for e in out["report_links"]], [origin, origin])
                        self.assertEqual([e["content"] for e in out["report_links"]], [[1, 0, 5], [0, 0, 6]])
                        self.assertFalse(personal(out, "emotion"))
                        self.assertNotIn([0, 1, 2], personal(out))
                        self.assertIn([3, 1, 2], personal(out))
                        self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
                        for arm in (out["pas"], *out["arms"].values()):
                            self.assertFalse(arm["context"])

    def test_explicit_parent_and_withdrawal_keep_the_right_scope(self):
        rows = messages("我害怕了。", "我买了奶茶。", "我很累。以上几句都是她的原话。", "我喝了奶茶。")
        rows[2]["reply_to"] = ["0", 1]
        for change in (withdrawal("2"), dict(rows[2], version=2, text="再见。")):
            out = run([*rows[:3], change, rows[2], rows[-1]])
            self.assertEqual(out["report_links"], [dict(reason="prior_restriction", origin=None,
                                                        content=[0, 0, 5])])
            self.assertNotIn([0, 1, 3], personal(out, "emotion"))
            self.assertIn([1, 1, 2], personal(out))
            self.assertEqual(out["pas"]["context"], [dict(turn=1, text=rows[1]["text"])])

    def test_singular_credit_consumes_one_substantive_sentence(self):
        for prefix in ("🌧️。", "……\n", "！？", "\n\n"):
            rows = messages("我害怕了。", prefix + "这是他的原话。", "我买了奶茶。")
            out = run(rows)
            self.assertEqual(out["report_links"], [dict(reason="caption_last", content=[0, 0, 5],
                              origin=[1, utf16_length(prefix), utf16_length(rows[1]["text"])])])
            self.assertFalse(personal(out, "emotion"))
        rows = messages("我害怕了。", "我丢了伞。这是他的原话。", "我买了奶茶。")
        self.assertIn([0, 1, 3], personal(run(rows), "emotion"))

    def test_aggregate_cannot_cross_a_local_boundary(self):
        for prefix in ("现在轮到我发言。", "她说：", "引用结束。", "“第一句。”", "昨天。\n\n", "换我说："):
            with self.subTest(prefix=prefix):
                rows = messages("我买了咖啡。", prefix + "我很累。以上几句都是她的原话。", "我喝了咖啡。")
                out = run(rows)
                self.assertFalse(out["report_links"])
                self.assertIn([0, 1, 2], personal(out))
                self.assertEqual(out["pas"]["context"], [dict(turn=0, text=rows[0]["text"])])
