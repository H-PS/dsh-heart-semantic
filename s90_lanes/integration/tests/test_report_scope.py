"""End-to-end tests for scoped attribution and shared association controls."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import association, report_scope, shadow, views56
from s90_lanes.integration.tests.test_views56 import messages, personal, snapshot


def journal(rows, **kwargs):
    return views56.build_journal(rows, scope="local", self_speaker="A", **kwargs)


class ReportBoundaries(TestCase):
    def test_one_decode_three_controls_and_untouched_core(self):
        rows = messages("我买了咖啡。我喝了果汁。", "这一句是他的原话。", "我喝了咖啡。")
        original = deepcopy(rows)
        before = snapshot(rows)
        self.assertEqual(before["pas"]["context"][0]["text"], rows[0]["text"])
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            out = journal(rows, compare=True)
        decode.assert_called_once()
        self.assertEqual(rows, original)
        self.assertEqual(out["pas"]["current"], before["pas"]["current"])
        self.assertEqual(out["consumer_views"]["core"], before["consumer_views"]["core"])
        self.assertEqual(out["report_links"], [
            dict(reason="caption_last", origin=[1, 0, 9], content=[0, 6, 12])])
        self.assertIn([0, 1, 2], personal(out))
        self.assertNotIn([0, 7, 8], personal(out))
        self.assertEqual(set(out["arms"]), set(association.ARMS))
        for arm in (out["pas"], *out["arms"].values()):
            self.assertEqual((arm["context"], arm["used_utf16"]), ([], 0))
        self.assertEqual(json.loads(json.dumps(out)), out)
        with self.assertRaises(TypeError):
            out["arms"]["recall"]["context"].append({})
        self.assertNotIn("arms", journal(rows))
        with self.assertRaises(ContractError):
            journal(rows, compare=1)

    def test_singular_caption_credits_and_foreign_speakers(self):
        for tail in ("这是她的留言。", "——小秋说", "（摘自来信）", "这是她的原话。现在轮到我发言。"):
            with self.subTest(tail=tail):
                rows = messages("我害怕了。", tail, "我买了咖啡。")
                out = journal(rows)
                self.assertEqual(out["report_links"][0]["content"], [0, 0, 5])
                self.assertNotIn([0, 1, 3], personal(out, "emotion"))
                self.assertIn([0, 1, 3], [e["predicate"] for e in out["consumer_views"]["emotion"]["events"]])
                rows[1]["speaker"] = "B"
                other = journal(rows)
                self.assertFalse(other["report_links"])
                self.assertIn([0, 1, 3], personal(other, "emotion"))
                self.assertIsNone(other["sources"][1])

    def test_negative_question_or_quoted_credit_cannot_own_prior_turn(self):
        for tail in ("这不是她的原话。", "这是她的原话？", "“这是她的原话。”", "她说：这是她的原话。",
                     "我喝了咖啡。这是她的原话。", "如果这是她的原话呢？"):
            with self.subTest(tail=tail):
                self.assertFalse(journal(messages("我害怕了。", tail, "嗯。"))["report_links"])

    def test_original_utf16_and_line_boundaries(self):
        prefix = "🎈我喜欢花。\r\n"
        suffix = "  我买了🧊咖啡。"
        rows = messages(prefix + suffix, "\r\n  ——小秋说", "我喝了咖啡。")
        out = journal(rows)
        self.assertEqual(out["report_links"], [
            dict(reason="caption_last", origin=[1, 4, 9],
                 content=[0, utf16_length(prefix) + 2, utf16_length(prefix + suffix)])])

    def test_aggregate_stops_at_peer_and_live_boundary(self):
        rows = messages("我买了咖啡。", "嗯。", "我买了豆浆。", "我害怕了。", "以上几句都是他的原话。", "我喝了咖啡。")
        for peer in (True, False):
            with self.subTest(peer=peer):
                rows[1].update(speaker="B" if peer else "A", text="嗯。" if peer else "现在轮到我发言。")
                out = journal(rows, compare=True)
                self.assertEqual([e["content"][0] for e in out["report_links"]], [3, 2])
                for arm in (out["pas"], *out["arms"].values()):
                    self.assertEqual(arm["context"], [dict(turn=0, text=rows[0]["text"])])

    def test_explicit_target_does_not_rebind_to_neighbor(self):
        rows = messages("我买了咖啡。", "我买了果汁。", "这是他的原话。", "我喝了咖啡。")
        rows[2]["reply_to"] = ["0", 1]
        out = journal([*rows[:3], *rows])
        self.assertEqual(out["report_links"][0]["content"], [0, 0, 6])
        self.assertIn([1, 1, 2], personal(out))
        self.assertNotIn([0, 1, 2], personal(out))
        self.assertFalse(out["pas"]["context"])
        rows[2].pop("reply_to")
        other = journal(rows)
        self.assertEqual([m["turn"] for m in other["pas"]["context"]], [0])

    def test_union_preserves_half_open_gaps_and_vetoes_historical_arguments(self):
        rows = messages("我买了咖啡。我喝了果汁。", "我害怕了。")
        edges = [dict(content=[0, a, b]) for a, b in [(7, 9), (1, 3), (8, 10), (2, 4), (2, 3)]]
        self.assertEqual(report_scope._ranges(edges), {0: [(1, 4), (7, 10)]})
        for left in range(12):
            for right in range(left + 1, 13):
                frame = dict(predicate=[1, 1, 3], arguments=[dict(role="theme", span=[0, left, right])])
                view = dict(life=dict(events=[frame]), emotion=dict(events=[frame], self_reports=[frame]))
                personal_view, _ = report_scope.restrict(view, rows, edges)
                keep = not any(max(left, a) < min(right, b) for a, b in [(1, 4), (7, 10)])
                self.assertEqual(bool(personal_view["life"]["events"]), keep)
                self.assertEqual(bool(personal_view["emotion"]["self_reports"]), keep)

    def test_dependencies_respect_exact_version_and_do_not_spread_to_siblings(self):
        rows = messages(*(["嗯。"] * 50))
        rows[1]["version"] = 2
        rows[2]["reply_to"] = ["1", 2]
        for i in range(3, 49):
            rows[i]["reply_to"] = [str(i - 1), 1]
        rows[-1]["reply_to"] = ["0", 1]
        ranges = {1: [(0, 1)]}
        self.assertEqual(report_scope.dependents_of(rows, ranges), set(range(2, 49)))
        rows[2]["reply_to"] = ["1", 1]
        self.assertFalse(report_scope.dependents_of(rows, ranges))

    def test_reply_chain_without_intermediate_frame(self):
        rows = messages("嗯。", "这是她的原话。", "唔。", "我买了咖啡。", "我喝了咖啡。")
        rows[2]["reply_to"] = ["0", 1]
        rows[3]["reply_to"] = ["2", 1]
        self.assertIn([3, 1, 2], personal(snapshot(rows)))
        out = journal(rows, compare=True)
        self.assertNotIn([3, 1, 2], personal(out))
        self.assertTrue(all(not arm["context"] for arm in out["arms"].values()))
        self.assertIn([4, 1, 2], personal(out))

    def test_expiry_during_comparison_scrubs_every_projection(self):
        rows = messages("我买了咖啡。", "我喝了咖啡。")
        rows[0]["expires_at"] = 5
        consume = association._consume
        now = 4

        def expire(window, arm):
            nonlocal now
            result = consume(window, arm)
            if arm == "bounded":
                self.assertTrue(result["context"])
                now = 5
            return result

        with patch.object(association, "monotonic", side_effect=lambda: now), \
                patch.object(association, "_consume", side_effect=expire):
            out = journal(rows, compare=True)
        self.assertFalse(out["authorized"] or out["healthy"] or out["report_links"])
        self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
        self.assertTrue(all(s is None for s in out["sources"]))
        for arm in out["arms"].values():
            self.assertEqual(arm, dict(association=[], context=[], sources=[], used_utf16=0))
