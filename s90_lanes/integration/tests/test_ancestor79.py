"""Synthetic journal controls for the optional verified reply policy."""
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import association, personal_evidence, shadow
from s90_lanes.integration.report_journal import ReportSession
from .test_report_session58 import run, withdrawal
from .test_views56 import messages


OPTS = dict(scope="local", self_speaker="A", modal_policy="clausal")
VERIFIED = dict(OPTS, ancestor_policy="verified")


def journal(root, *via):
    rows = messages(root, *via, "我喝了酸奶。", "我买了酸奶。")
    for i in range(1, len(rows) - 1):
        rows[i]["reply_to"] = [str(i - 1), 1]
    return rows


def paths(outputs):
    return (outputs["pas"], *outputs["arms"].values())


class AncestorTests(TestCase):
    def test_only_the_reply_is_retrieved_under_shared_admission(self):
        for root in ("我昨天去爬山。", "我醒了。", "我昨天走路了。", "🍁我去了重庆。"):
            with self.subTest(root=root):
                rows = journal(root, "嗯。")
                old = run(rows, ReportSession(**OPTS))
                self.assertEqual(old["consumer_version"], "report-continuity/10")
                for branch in paths(old):
                    self.assertFalse(branch["context"])
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode, \
                     patch.object(association, "_admit", wraps=association._admit) as admit:
                    new = run(rows, ReportSession(**VERIFIED))
                self.assertEqual((decode.call_count, admit.call_count), (len(rows), len(rows)))
                self.assertEqual(new["consumer_version"], "report-continuity/11")
                for key in ("consumer_views", "sources", "report_links", "selected", "engine_version"):
                    self.assertEqual(old[key], new[key])
                for branch in paths(new):
                    self.assertEqual(branch["context"], [dict(turn=2, text=rows[2]["text"])])
                    self.assertEqual(branch["used_utf16"], 6)

    def test_unknown_or_unsafe_ancestors_cannot_link_even_without_a_frame(self):
        for root in ("？", "“”", "不行。", "她去了。", "我计划明天去爬山。", "我没来。",
                     "我打算。", "我昨天去爬山。另一个人。", "嗯？", "我说：“嗯。”", "我以为。", "我说了。"):
            with self.subTest(root=root):
                rows = journal(root, "我醒了。")
                out = run(rows, ReportSession(**VERIFIED))
                for branch in paths(out):
                    self.assertFalse(branch["context"])

    def test_review_matching_in_host_coordinates_and_siblings(self):
        rows = journal("我醒了。")
        rows.insert(0, dict(rows[0], id="peer", speaker="B", text="刚刚回来。"))
        rows.insert(1, dict(rows[1], id="other", text="我没来。"))
        out = run(rows, ReportSession(**VERIFIED))
        self.assertEqual(out["pas"]["context"], [dict(turn=3, text=rows[3]["text"])])
        review = personal_evidence.review

        def detach(*args):
            decisions = review(*args)
            for ref in decisions["personal_evidence"]:
                if ref["predicate"][0] == 2:
                    ref["predicate"] = (1, *ref["predicate"][1:])
            return decisions

        with patch.object(personal_evidence, "review", side_effect=detach):
            out = run(rows, ReportSession(**VERIFIED))
        self.assertFalse(out["pas"]["context"])

    def test_ancestor_revisions_expiry_withdrawal_permission_and_budget(self):
        for update in (withdrawal("0"), dict(id="0", text="我醒了。", version=2, speaker="A",
                                             scope="local", allow_context=True)):
            rows = journal("我昨天去爬山。")
            rows.insert(-1, update)
            out = run(rows, ReportSession(**VERIFIED))
            self.assertFalse(out["pas"]["context"])
            self.assertNotIn("1", [s["id"] for s in out["sources"] if s])
        for change in (dict(expires_at=0), dict(allow_context=False), dict(world="fiction")):
            rows = journal("我昨天去爬山。")
            rows[0].update(change)
            out = run(rows, ReportSession(**VERIFIED))
            self.assertFalse(out["pas"]["context"])
        out = run(journal("我醒了。"), ReportSession(**VERIFIED, budget_utf16=5))
        for branch in paths(out):
            self.assertEqual((branch["context"], branch["used_utf16"]), ([], 0))

    def test_pinned_restore_is_policy_specific(self):
        rows = journal("我醒了。")
        for source, wrong in ((OPTS, VERIFIED), (VERIFIED, OPTS)):
            session = ReportSession(**source)
            run(rows[:-1], session)
            data = session.checkpoint()
            restore = dict(checkpoint=data, expected_sha256=sha256(data).hexdigest())
            with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
                with self.assertRaises(ContractError):
                    ReportSession.restore(rows[:-1], **restore, **wrong)
                live = ReportSession.restore(rows[:-1], **restore, **source)
            self.assertEqual(live.begin(rows), session.begin(rows))
        for item in (None, True, 1, [], "other"):
            with self.assertRaises(ContractError):
                ReportSession(**OPTS, ancestor_policy=item)
        with self.assertRaises(ContractError):
            ReportSession(**dict(VERIFIED, modal_policy="qualified"))
