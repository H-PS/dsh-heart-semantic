"""Consumer boundary tests for an ordered, versioned report journal."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import association, shadow, views56
from s90_lanes.integration.tests.test_association import row


def messages(*texts):
    return [row(str(i), text, allow_context=True) for i, text in enumerate(texts)]


def snapshot(rows, **opts):
    return views56.build_shadow(rows, scope="local", self_speaker="A", **opts)


def personal(out, name="life"):
    key = "events" if name == "life" else "self_reports"
    return [e["predicate"] for e in out["consumer_views"][name][key]]


class OrderedReports(TestCase):
    def test_single_decode_veto_does_not_change_core_or_live_text(self):
        rows = messages("同事说：", "我买了咖啡。", " 🎈我喜欢咖啡。\n")
        before = deepcopy(rows)
        control = shadow.build_shadow(rows, scope="local", self_speaker="A", mode="candidate")
        self.assertEqual(control["pas"]["context"], [dict(turn=1, text=rows[1]["text"])])
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
            out = snapshot(rows)
        run.assert_called_once()
        self.assertEqual(rows, before)
        self.assertEqual(json.loads(json.dumps(out)), out)
        self.assertEqual(out["pas"]["current"], control["pas"]["current"])
        self.assertEqual(out["consumer_views"]["core"], control["consumer_views"]["core"])
        self.assertEqual(out["report_links"], [
            dict(reason="pending_report", origin=[0, 0, 4], content=[1, 0, 6])])
        self.assertNotIn([1, 1, 2], personal(out))
        self.assertTrue(any(t == 2 for t, _, _ in personal(out)))
        self.assertEqual((out["association"], out["pas"]["context"], out["pas"]["used_utf16"]), ([], [], 0))
        with self.assertRaises(TypeError):
            out["report_links"][0]["origin"][1] = 1

    def test_quotes_cross_peers_without_importing_their_delimiters(self):
        rows = messages("📬同事写道：“", "我说的。”", "『嗯。", "』我害怕了。”我买了咖啡。", "我喝了咖啡。")
        rows[1]["speaker"] = "B"
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as run:
            out = snapshot(rows)
        self.assertEqual([t["text"] for t in run.call_args.args[0]], [r["text"] for r in rows if r["speaker"] == "A"])
        self.assertIsNone(out["sources"][1])
        self.assertEqual(out["report_links"], [
            dict(reason="open_quote", origin=[0, 7, 8], content=[2, 0, 3]),
            dict(reason="open_quote", origin=[0, 7, 8], content=[3, 0, 7])])
        self.assertNotIn([3, 2, 4], personal(out, "emotion"))
        self.assertIn([3, 8, 9], personal(out))

    def test_open_quotes_survive_interruption_bare_head_is_adjacent_only(self):
        rows = messages("同事说：“", "嗯。", "我买了咖啡。", "”", "我喝了咖啡。")
        rows[1]["speaker"] = "B"
        out = snapshot(rows)
        self.assertNotIn([2, 1, 2], personal(out))
        self.assertFalse(out["pas"]["context"])
        self.assertIn([4, 1, 2], personal(out))
        for head in ("同事说：", "同事说：“没事。”", "我现在发言："):
            with self.subTest(head=head):
                direct = snapshot([dict(rows[0], text=head), rows[1], rows[2], rows[4]])
                self.assertFalse(direct["report_links"])
                self.assertEqual([m["turn"] for m in direct["pas"]["context"]], [2])

    def test_redelivery_revision_withdrawal_and_invisible_predecessor(self):
        base = messages("他写道：", "我害怕了。", "我买了咖啡。")
        for head in (dict(base[0], allow_context=False), dict(base[0], expires_at=0)):
            with self.subTest(head=head):
                out = snapshot([head, *base[1:]])
                self.assertIsNone(out["sources"][0])
                self.assertEqual(out["report_links"], [
                    dict(reason="predecessor_unavailable", origin=None, content=[1, 0, 5])])
                self.assertFalse(personal(out, "emotion"))
        for edit in (row("0", withdrawn=True, version=2), dict(base[0], version=2, text="天气不错。")):
            out = snapshot([*base[:2], *base[:2], edit, *base[2:]])
            self.assertFalse(personal(out, "emotion"))
            self.assertEqual(out["report_links"][0]["content"], [0, 0, 5])
            self.assertIsNone(out["report_links"][0]["origin"])
        current = snapshot([*base[:2], dict(base[1], version=2, text="我紧张了。")])
        self.assertEqual(current["report_links"], [])
        self.assertEqual(current["sources"][-1]["version"], 2)

    def test_adjacent_heading_stops_at_live_return_and_after_one_delivery(self):
        for head in ("我现在发言：", "轮到我讲了，", "引用结束。"):
            with self.subTest(head=head):
                out = snapshot(messages("她写道：", head+"我买了咖啡。", "我喝了咖啡。"))
                self.assertFalse(out["report_links"])
        out = snapshot(messages("她写道：", "“🦉我害怕了。”我买了咖啡。", "我喝了咖啡。"))
        self.assertEqual(out["report_links"][0]["content"], [1, 0, utf16_length("“🦉我害怕了。”")])
        self.assertIn([1, 10, 11], personal(out))
        self.assertIn([2, 1, 2], personal(out))

    def test_historical_arguments_participate_in_the_veto(self):
        old = dict(predicate=[2, 2, 3], arguments=[dict(span=[0, 1, 4], role="theme")])
        clean = dict(predicate=[2, 2, 3], arguments=[dict(span=[0, 2, 4], role="theme")])
        view = dict(life=dict(events=[old, clean]), emotion=dict(events=[old], self_reports=[old, clean]))
        result = views56._restrict(view, [dict(content=[0, 0, 2])])
        self.assertEqual(result["life"]["events"], [clean])
        self.assertEqual(result["emotion"], dict(events=[old], self_reports=[clean]))

    def test_expiry_and_order_changes_after_packing(self):
        consume = association._consume
        for mutate in (True, False):
            rows = messages("同事说：", "我害怕了。", "我买了咖啡。")
            rows[0]["expires_at"] = 2
            now = 1

            def change(window, arm):
                nonlocal now
                material = consume(window, arm)
                if mutate:
                    rows[0]["text"] = "今天。"
                else:
                    now = 2
                return material

            with patch.object(association, "monotonic", side_effect=lambda: now), \
                    patch.object(association, "_consume", side_effect=change):
                if mutate:
                    with self.assertRaises(ContractError):
                        snapshot(rows)
                else:
                    out = snapshot(rows)
                    self.assertFalse(out["healthy"] or out["authorized"] or out["report_links"])
                    self.assertFalse(out["consumer_views"]["core"]["events"])
                    self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
                    self.assertTrue(all(item is None for item in out["sources"]))

    def test_evicted_predecessor_and_limit(self):
        rows = messages("他写道：", "我害怕了。", *(["嗯。"] * 48), "我买了咖啡。")
        out = snapshot(rows)
        self.assertEqual(len(out["sources"]), 50)
        self.assertEqual(out["report_links"][0]["content"], [0, 0, 5])
        self.assertIsNone(out["report_links"][0]["origin"])
        self.assertFalse(personal(out, "emotion"))
        with self.assertRaises(ContractError):
            snapshot(messages(*(["嗯。"] * 257)))
