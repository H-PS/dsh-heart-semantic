"""Directional provenance is a veto, not an identity assignment or a new assertion."""
from hashlib import sha256
import json
from unittest import TestCase

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration.report_journal import ReportSession
from .test_consumer85 import OPTS
from .test_report_session58 import run, withdrawal
from .test_views56 import messages, personal


OPTIONS = dict(OPTS, ancestor_policy="provenance")


def preview(rows):
    return run(rows, ReportSession(**OPTIONS))


class DiscourseAdmission(TestCase):
    def test_singular_credit_keeps_unrelated_predicate_but_not_whole_message(self):
        rows = messages("🪁我买了风筝。我害怕了。", "刚才那句，我记错了。", "我放了风筝。")
        live = ReportSession(**OPTIONS)
        active = run(rows[:2], live)
        self.assertEqual(active["consumer_version"], "report-continuity/14")
        self.assertEqual(active["report_links"], [dict(reason="caption_last", origin=[1, 0, 10], content=[0, 8, 13]),
                                                  dict(reason="modal_backward", origin=[1, 6, 8], content=[0, 8, 13])])
        self.assertIn([0, 3, 4], personal(active))
        self.assertNotIn([0, 9, 11], personal(active, "emotion"))
        payload = live.checkpoint()
        self.assertNotIn("风筝", str(json.loads(payload)))
        checkpoint = dict(checkpoint=payload, expected_sha256=sha256(payload).hexdigest())
        with self.assertRaises(ContractError):
            ReportSession.restore(rows[:2], **checkpoint, **OPTS)
        restored = ReportSession.restore(rows[:2], **checkpoint, **OPTIONS)
        changed = [*rows[:2], withdrawal("1"), rows[2]]
        for session in (live, restored):
            self.assertIsNone(session.begin(changed[:-1]))
            out = session.begin(changed, compare=True)
            self.assertTrue(out["report_links"])
            for link in out["report_links"]:
                self.assertEqual(link, dict(reason="prior_restriction", origin=None, content=[0, 8, 13]))
            self.assertIn([0, 3, 4], personal(out))
            self.assertNotIn([0, 9, 11], personal(out))
            for arm in (out["pas"], *out["arms"].values()):
                self.assertFalse(arm["context"])

    def test_local_scope_stops_at_live_boundary_and_cannot_reach_prior_turn(self):
        rows = messages("我喝了咖啡。", "我害怕了。上一句不是我的原话。")
        out = preview(rows)
        self.assertEqual(out["report_links"], [dict(reason="discourse_local", origin=[1, 5, 15], content=[1, 0, 5])])
        self.assertIn([0, 1, 2], personal(out))
        self.assertNotIn([1, 1, 3], personal(out, "emotion"))
        rows = messages("同事给我发了一条消息：\n我害怕了。\n现在轮到我说。\n我买了咖啡。")
        out = preview(rows)
        self.assertEqual(personal(out), [[0, 27, 28]])
        self.assertEqual(out["report_links"][0]["content"], [0, 12, 18])
        self.assertEqual(out["pas"]["current"]["text"], rows[0]["text"])

    def test_header_survives_checkpoint_and_cannot_jump_peer(self):
        rows = messages("📨朋友转发给我：", "我害怕了。现在轮到我说。\n我买了咖啡。")
        live = ReportSession(**OPTIONS)
        live.begin(rows[:1])
        payload = live.checkpoint()
        restored = ReportSession.restore(rows[:1], checkpoint=payload, expected_sha256=sha256(payload).hexdigest(), **OPTIONS)
        out = restored.begin(rows)
        self.assertEqual(out["report_links"], [dict(reason="pending_report", origin=[0, 0, utf16_length(rows[0]["text"])],
                                                     content=[1, 0, 5])])
        self.assertIn([1, 14, 15], personal(out))
        self.assertNotIn([1, 1, 3], personal(out, "emotion"))
        peer = dict(rows[0], id="peer", speaker="B", text="朋友给我发来一段话：")
        self.assertFalse(preview([rows[0], peer, rows[1]])["report_links"])

    def test_reply_cannot_retarget_or_authorize_a_descendant(self):
        rows = messages("我买了咖啡。", "我买了风筝。", "刚才那句是室友说的。", "我喝了咖啡。")
        rows = [*rows[:2], dict(rows[2], reply_to=["0", 1]), dict(rows[3], reply_to=["0", 1])]
        out = preview(rows)
        self.assertEqual(out["report_links"][0]["content"], [0, 0, 6])
        self.assertIn([1, 1, 2], personal(out))
        self.assertFalse(any(item[0] in (0, 3) for item in personal(out)))
        renewed = dict(rows[0], version=2)
        later = preview([*rows, renewed])
        self.assertFalse(later["report_links"])
        self.assertIn([len(later["sources"]) - 1, 1, 2], personal(later))

    def test_no_anaphoric_credit_from_quoted_ambiguous_or_negated_edit(self):
        for text in ("刚才那句我没讲错。", "假如上一句我讲错了呢？", "她说：“刚才那句是姐姐说的。”",
                     "上一句是我自己说的。", "刚刚那句话是同事说的吗？", "上一句不是他的原话。"):
            with self.subTest(text=text):
                out = preview(messages("我害怕了。", text))
                self.assertFalse(any(edge["content"][0] == 0 for edge in out["report_links"]))
        for text in ("同事没转发给我：", "如果室友发来一段话：", "他收到了一个包裹。"):
            self.assertFalse(preview(messages(text, "我买了咖啡。"))["report_links"])
