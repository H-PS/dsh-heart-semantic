"""Public regression and adversarial checks for the opt-in journal operator."""
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import utf16_length
from s90_lanes.integration import attribution38, modal_journal, qualifiers, shadow, views56
from .test_report_session58 import run, withdrawal
from .test_views56 import messages, personal

OPTIONS = dict(scope="local", self_speaker="A", modal_policy="qualified")
FACT, AGAIN = "我喝了咖啡。", "我又喝了咖啡。"


def build(rows):
    return views56.build_journal(rows, compare=True, **OPTIONS)


def admitted(out):
    return [e["predicate"] for e in out["consumer_views"]["core"]["personal_evidence"]]


class Qualifications(TestCase):
    def test_single_inference_both_directions_and_utf16(self):
        for lead, cue, direction in (
            ("🌚昨天夜里我还梦见：", "梦见", "forward"), ("我当时还以为：", "以为", "forward"),
            ("🌄假如：", "假如", "forward"), ("如果：", "如果", "forward"),
            ("🛶这件事吧，我记不准了。", "记不准", "backward"),
            ("我刚才说的那件事其实是我的猜想。", "猜想", "backward"),
            ("这点，老实说，我也没有把握。", "没有把握", "backward"),
        ):
            with self.subTest(lead=lead):
                i = int(direction == "backward")
                rows = messages(*([FACT, lead] if i else [lead, FACT]), AGAIN)
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as analyze:
                    out = build(rows)
                analyze.assert_called_once()
                self.assertEqual(out, run(rows, views56.ReportSession(**OPTIONS)))
                self.assertEqual(out["consumer_version"], "report-continuity/9")
                start = utf16_length(lead[:lead.index(cue)])
                self.assertEqual(out["report_links"], [dict(reason="modal_"+direction,
                    origin=[i, start, start+utf16_length(cue)], content=[1-i, 0, utf16_length(FACT)])])
                base = views56.build_journal(rows, **dict(OPTIONS, modal_policy="evidence"))
                self.assertEqual(out["consumer_views"]["core"]["events"], base["consumer_views"]["core"]["events"])
                self.assertNotIn([1-i, 1, 2], personal(out))
                self.assertNotIn([1-i, 1, 2], admitted(out))
                self.assertEqual(out["pas"]["current"]["text"], AGAIN)
                for arm in (out["pas"], *out["arms"].values()):
                    self.assertFalse(arm["context"])

    def test_full_clause_required_and_no_credit_from_another_person(self):
        for intro in ("昨天她以为：", "他告诉我，昨晚我梦到：", "她说，假如：", "她说：昨晚我梦见：",
                      "我当时不再怀疑：", "如果", "假设的条件：", "昨晚我梦到了小鸟：", "“我昨天以为：”",
                      "我以为昨天她来了。", "他写道：\n昨天我梦到："):
            with self.subTest(intro=intro):
                cues = list(attribution38._cues(intro, True, True, True))
                self.assertIsNone(modal_journal.opening(intro, cues, passage=True, qualified=True))
        for caption in ("这件事吧，她没把握。", "她说的这件事我记不准了。", "那回事我记不准哪天。", "我记不准了。",
                        "这件事吧，我不确定？", "那件事，我也不确定：她答应了吗？", "这件事，我猜她不来。",
                        "这事我记不准了。——同学说", "这件事并不是我的想象。", "这件事吧，我不确定。\n（同事说）"):
            with self.subTest(caption=caption):
                self.assertIsNone(modal_journal.evaluation(caption, passage=True, qualified=True))
        self.assertIsNone(qualifiers.opening("昨晚" + " "*100 + "梦到：", 0, 105))
        self.assertIsNone(qualifiers.evaluation("这事" + " "*100 + "我没把握", 0, 106))

    def test_reply_priority_and_dependent_expiry_never_redirect(self):
        rows = messages("我买了铅笔。", "嗯。", FACT, "这事吧，我也记不准了。", AGAIN)
        rows[1]["reply_to"] = ["0", 1]
        rows[2]["reply_to"] = ["1", 1]
        rows[3]["reply_to"] = ["0", 1]
        stream = views56.ReportSession(**OPTIONS)
        self.assertIn([2, 1, 2], admitted(run(rows[:3], stream)))
        for journal in (rows[:4], [*rows[:4], rows[3]], [*rows[:4], rows[3], withdrawal("3"), rows[-1]]):
            out = stream.begin(journal, compare=True) if len(journal) < 6 else None
            if not out:
                self.assertIsNone(stream.begin(journal[:-1], compare=True))
                out = stream.begin(journal, compare=True)
            self.assertEqual(out["report_links"][0]["content"][0], 0)
            self.assertNotIn([2, 1, 2], admitted(out))
            self.assertNotIn([2, 1, 2], personal(out))
        self.assertIsNone(out["report_links"][0]["origin"])
        self.assertNotIn("记不准", str(out))

    def test_mixed_claim_and_reset_do_not_block_independent_sibling(self):
        rows = messages("她说得对。昨晚我还梦见：", FACT+"我买了手机。", AGAIN)
        out = build(rows)
        self.assertIn([1, 7, 8], admitted(out))
        self.assertNotIn([1, 1, 2], admitted(out))
        for prefix in ("事实上", "但是", "现在轮到我发言。"):
            self.assertFalse(build(messages("假如：", prefix+FACT, AGAIN))["report_links"])
        rows = messages("如果：", FACT, AGAIN)
        rows[0]["speaker"] = "B"
        self.assertIn([1, 1, 2], admitted(build(rows)))

    def test_uncertain_speaker_does_not_promote_old_or_new_complements(self):
        for lead, cue in (("她说，我以为：", "以为"), ("🪁我说，我以为：", "以为"),
                          ("昨夜她说，昨晚我梦见：", "梦见"), ("她告诉我，假如：", "假如")):
            with self.subTest(lead=lead):
                start = utf16_length(lead[:lead.index(cue)])
                rows = messages(lead, FACT + "我买了手机。", AGAIN)
                out = build(rows)
                self.assertEqual(out["report_links"], [dict(reason="modal_owner_unknown",
                    origin=[0, start, start + 2], content=[1, 0, utf16_length(FACT)])])
                self.assertNotIn([1, 1, 2], admitted(out))
                self.assertIn([1, 7, 8], admitted(out))
                for arm in (out["pas"], *out["arms"].values()):
                    self.assertFalse(any(m["turn"] == 1 for m in arm["context"]))
                replay = run([*rows[:2], withdrawal("0"), rows[-1]], views56.ReportSession(**OPTIONS))
                self.assertEqual(replay["report_links"], [dict(reason="prior_restriction",
                    origin=None, content=[0, 0, utf16_length(FACT)])])
                self.assertNotIn([0, 1, 2], admitted(replay))
