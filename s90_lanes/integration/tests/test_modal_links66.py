"""Open controls for cross-delivery scope and its read-only consumers."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.affect.session import LivingSession
from s90_lanes.integration import association, shadow, views56
from .test_report_session58 import run, withdrawal
from .test_views56 import messages, personal


BASE = dict(scope="local", self_speaker="A")
OPTIONS = dict(BASE, modal_policy="journal")
FACT, MORE = "我喝了咖啡。", "我又喝了咖啡。"
BACK = "这点我不确定。"


def snap(rows):
    return views56.build_journal(rows, compare=True, **OPTIONS)


def stream(rows):
    return run(rows, views56.ReportSession(**OPTIONS))


class Linked(TestCase):
    def assert_held(self, result, turn):
        self.assertTrue(result["authorized"] and result["healthy"])
        for view in ("emotion", "life"):
            self.assertFalse(any(span[0] == turn for span in personal(result, view)))
        for arm in (result["pas"], *result.get("arms", {}).values()):
            self.assertFalse(any(m["turn"] == turn for m in arm["context"]))

    def test_first_last_and_single_decode_preserve_local_core(self):
        other = "我买了地图。"
        for rows, expected, kept in (
            (messages("💡我梦见：", FACT + other, MORE),
             dict(origin=[0, 3, 5], content=[1, 0, 6], reason="modal_forward"), [1, 7, 8]),
            (messages(other + FACT, "🎈这点我不确定。", MORE),
             dict(origin=[1, 5, 8], content=[0, 6, 12], reason="modal_backward"), [0, 1, 2]),
        ):
            before = deepcopy(rows)
            control = views56.build_journal(rows, **BASE, modal_policy="local", compare=True)
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                result = snap(rows)
            decode.assert_called_once()
            self.assertEqual(result, stream(rows))
            self.assertEqual(rows, before)
            self.assertEqual(result["report_links"], [expected])
            self.assertEqual(result["consumer_version"], "report-continuity/6")
            self.assertEqual(result["consumer_views"]["core"], control["consumer_views"]["core"])
            self.assertEqual(result["pas"]["current"], control["pas"]["current"])
            self.assertIn(kept, personal(result))
            self.assertLess(len(personal(result)), len(personal(control)))
            for arm in (result["pas"], *result["arms"].values()):
                self.assertEqual(arm["context"], [])
            with self.assertRaises(TypeError):
                result["report_links"][0]["content"][0] = 9

    def test_attribution_domain_of_opening_is_not_whole_delivery(self):
        # A heading in a quotation is not the narrator's. An explicit
        # return to live speech can start another domain in the same row.
        for lead, start in (
            (["她说：我以为："], None), (["她的原话：我以为："], None),
            (["“我以为：”"], None), (["她说：", "我以为："], None),
            (["她说：“", "我以为：”"], None),
            (["她说：“", "🎈好。”我以为："], 6),
            (["她说：", "好。轮到我发言。我以为："], 9),
            (["这是她的原话。我以为："], 8),
            (["她的原话：没事。我以为："], 9),
        ):
            with self.subTest(lead=lead):
                rows = messages(*lead, FACT, MORE)
                result = snap(rows)
                links = [e for e in result["report_links"] if e["reason"].startswith("modal_")]
                t = len(lead)
                if start is None:
                    self.assertFalse(links)
                    self.assertIn([t, 1, 2], personal(result))
                else:
                    self.assertEqual(links, [dict(reason="modal_forward", origin=[t-1, start, start+2],
                                                  content=[t, 0, utf16_length(FACT)])])
                    self.assert_held(result, t)

    def test_do_not_borrow_a_question_a_complement_or_a_live_return(self):
        for tail in ("我不确定。", "这点我不确定？", "“这点我不确定。”", "这点我不确定：他来不来。",
                     "我以为天晴了。", "这件事我不确定他是否知道。", "这不是我的猜测。"):
            with self.subTest(tail=tail):
                result = snap(messages(FACT, tail, MORE))
                self.assertFalse(result["report_links"])
                self.assertIn([0, 1, 2], personal(result))
        for start in ("实际上", "轮到我发言。", "但是", "我倒是"):
            self.assertFalse(snap(messages("我猜：", start + FACT, MORE))["report_links"])
        rows = messages(FACT, "这是我的猜测。", "我买了地图。")
        out = snap(rows)
        self.assertEqual([e["reason"] for e in out["report_links"]], ["modal_backward"])
        self.assert_held(out, 0)
        self.assertIn([2, 1, 2], personal(out))

    def test_original_order_reply_priority_and_repeated_versions(self):
        rows = messages(FACT, "我买了地图。", BACK, MORE)
        rows[1]["speaker"] = "peer"
        self.assertFalse(snap(rows)["report_links"])
        rows[2]["reply_to"] = ["0", 1]
        repeated = [*rows[:3], rows[2], rows[0], rows[3]]
        out = stream(repeated)
        self.assertEqual(out, snap(rows))
        self.assertEqual(out["report_links"], [
            dict(reason="modal_backward", origin=[2, 3, 6], content=[0, 0, 6])])
        self.assert_held(out, 0)
        revised = stream([*repeated[:-1], dict(rows[0], version=2), rows[-1]])
        self.assertFalse(revised["report_links"])
        self.assertEqual(revised["pas"]["context"], [dict(turn=1, text=FACT)])
        self.assertEqual(revised["sources"][1]["version"], 2)
        intro = messages("我买了地图。", "我以为：", FACT, MORE)
        intro[2]["reply_to"] = ["0", 1]
        self.assertFalse(snap(intro)["report_links"])
        intro[2]["reply_to"] = ["1", 1]
        self.assert_held(snap(intro), 2)
        intro[1]["speaker"] = "peer"
        intro[2].pop("reply_to")
        self.assertFalse(snap(intro)["report_links"])

    def test_lost_cue_keeps_veto_but_no_origin_or_text(self):
        for a, b, hidden in ((FACT, BACK, 1), ("我以为：", FACT, 0)):
            rows = messages(a, b, MORE)
            changed = [*rows[:2], withdrawal(str(hidden)), rows[2]]
            out = stream(changed)
            self.assert_held(out, 0)
            self.assertNotIn(rows[hidden]["text"], str(out))
            self.assertEqual(out["report_links"], [
                dict(reason="prior_restriction", origin=None, content=[0, 0, 6])])
            # With no prior observations, even an innocuous gap is uncertain.
            cold = snap(changed)
            changed[hidden] = dict(changed[hidden], text="明天见。")
            self.assertEqual(cold, snap(changed))
            self.assert_held(cold, 0)
            self.assertFalse(stream(changed)["report_links"])

    def test_controls_window_and_inflight_retraction(self):
        rows = messages("我猜：", FACT, *(["嗯。"]*48), MORE)
        for row in rows[2:-1]:
            row["speaker"] = "peer"
        out = stream(rows)
        self.assertEqual(out["report_links"], [
            dict(reason="prior_restriction", origin=None, content=[0, 0, 6])])
        self.assert_held(out, 0)
        rows = messages(FACT, BACK, MORE)
        live = views56.ReportSession(**OPTIONS)
        run(rows[:2], live)
        original = association._consume

        def retract(window, arm):
            if arm == "bounded":
                rows.append(withdrawal("1"))
            return original(window, arm)

        with patch.object(association, "_consume", side_effect=retract), self.assertRaises(ContractError):
            live.begin(rows, compare=True)
        with self.assertRaises(ContractError):
            live.begin(rows[:-1])
        self.assertIsNone(live.begin(rows))
        now = dict(rows[2], id="later")
        self.assert_held(live.begin([*rows, now], compare=True), 0)

    def test_life_receives_the_same_veto_as_the_journal(self):
        rows = messages("我很失望。", BACK, MORE)
        live = LivingSession(**OPTIONS, agent="helper", zone="UTC")
        for i in range(1, 4):
            out = live.begin(rows[:i], activities=[], now_utc=1900000000 + i)
            if i == 1:
                self.assertIn([0, 2, 4], personal(out, "emotion"))
            else:
                self.assert_held(out, 0)
                self.assertTrue(out["consumer_views"]["emotion"]["events"])
        self.assertEqual(out["consumer_views"], snap(rows)["consumer_views"])
