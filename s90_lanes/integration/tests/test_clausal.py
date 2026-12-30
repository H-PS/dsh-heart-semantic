"""Exercise clausal readings via the versioned journal and actual consumers."""
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import utf16_length
from s90_lanes.affect.session import LivingSession
from s90_lanes.integration import association, attribution38, modal_journal, shadow, views56
from .test_clause73 import probes, _RELAY, _RESET
from .test_qualifiers import AGAIN, FACT, OPTIONS, admitted
from .test_report_session58 import run, withdrawal
from .test_views56 import messages, personal

OPTS = dict(OPTIONS, modal_policy="clausal")


def cold(rows, options=OPTS):
    return views56.build_journal(rows, compare=True, **options)


def excerpt(rows, span):
    i, a, b = span
    return rows[i]["text"].encode("utf-16-le")[2*a:2*b].decode("utf-16-le")


class Clausal(TestCase):
    def test_complete_front_end_vs_isolated_spans(self):
        for direction, line, target in probes():
            text = "👩‍🏫  " + line
            with self.subTest(direction=direction, line=line):
                if direction == "opening":
                    cues = list(attribution38._cues(text, True, True, True))
                    cue = modal_journal.opening(text, cues, clausal=True)
                else:
                    cue = modal_journal.evaluation(text, clausal=True)
                self.assertEqual(cue and cue.group(), target)
                if cue:
                    self.assertIs(cue.string, text)

    def test_cold_live_and_versioned_consumers(self):
        for phrase, cue, backward in [("🪴半年前我还梦到：", "梦到", False),
                                      ("咱们先来打一个比方：", "比方", False),
                                      ("🎨上条消息，说不定是我记混了。", "记混", True)]:
            with self.subTest(phrase=phrase):
                rows = messages(*([FACT, phrase] if backward else [phrase, FACT]), AGAIN)
                i = int(not backward)
                before = cold(rows, OPTIONS)
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                    result = cold(rows)
                decode.assert_called_once()
                self.assertEqual(result, run(rows, views56.ReportSession(**OPTS)))
                self.assertEqual(result["consumer_version"], "report-continuity/10")
                self.assertEqual(before["consumer_version"], "report-continuity/9")
                self.assertEqual(before["consumer_views"]["core"]["events"],
                                 result["consumer_views"]["core"]["events"])
                self.assertEqual(result["pas"]["current"], {"text": AGAIN, "speaker": "A"})
                link, = result["report_links"]
                self.assertEqual(link["reason"], "modal_backward" if backward else "modal_forward")
                self.assertEqual(excerpt(rows, link["origin"]), cue)
                self.assertEqual(link["content"], [i, 0, utf16_length(FACT)])
                self.assertIn([i, 1, 2], admitted(before))
                self.assertNotIn([i, 1, 2], admitted(result))
                self.assertNotIn([i, 1, 2], personal(result))
                for arm in (result["pas"], *result["arms"].values()):
                    self.assertNotIn(i, [entry["turn"] for entry in arm["context"]])

    def test_ambiguous_intro_itself_and_independent_siblings(self):
        for relay in (*_RELAY, *_RESET):
            with self.subTest(relay=relay):
                line = FACT + "🌿" + relay + "我以为："
                rows = messages(line, FACT + "我买了手机。", AGAIN)
                out = cold(rows)
                links = out["report_links"]
                if relay in _RELAY:
                    self.assertEqual([e["reason"] for e in links],
                                     ["modal_owner_clause", "modal_owner_unknown"])
                    self.assertEqual(excerpt(rows, links[0]["content"]), "我以为：")
                    self.assertEqual(excerpt(rows, links[0]["origin"]), "以为")
                    self.assertEqual(links[0]["origin"], links[1]["origin"])
                    self.assertNotIn(links[0]["origin"], admitted(out))
                    self.assertEqual(cold(rows[:1])["report_links"], links[:1])
                    self.assertIn([0, 1, 2], admitted(out))
                else:
                    self.assertEqual([e["reason"] for e in links], ["modal_forward"])
                self.assertNotIn([1, 1, 2], admitted(out))
                self.assertIn([1, 7, 8], admitted(out))
                self.assertEqual(links[-1]["content"], [1, 0, utf16_length(FACT)])
                for arm in (out["pas"], *out["arms"].values()):
                    self.assertNotIn(1, [entry["turn"] for entry in arm["context"]])

    def test_boundaries_and_peer_gap(self):
        for lead in ("“不妨假设一下：”", "他昨晚也以为：", "一年前我梦见你了：", "她说：不妨假设一下：",
                     "假设一下？", "他做个假设：", "我并没有做个假设："):
            self.assertFalse(cold(messages(lead, FACT, AGAIN))["report_links"], lead)
        for closing in ("这件事情是她记错了。", "这件事我可能记错了。——同事说",
                        "上条消息，我可能记错了日期。", "那段话，我记错了吗？"):
            self.assertFalse(cold(messages(FACT, closing, AGAIN))["report_links"], closing)
        rows = messages("去年冬天我还梦到：", "嗯。", FACT, AGAIN)
        rows[1]["speaker"] = "B"
        out = cold(rows)
        self.assertFalse(out["report_links"])
        self.assertIn([2, 1, 2], admitted(out))
        rows = messages("同事说：“", "整理好了。”🌅前几周我梦到：", FACT, AGAIN)
        links = cold(rows)["report_links"]
        self.assertEqual([l["reason"] for l in links], ["open_quote", "modal_forward"])
        self.assertEqual(excerpt(rows, links[-1]["origin"]), "梦到")

    def test_replay_withdrawal_and_expiry_hide_stale_origin(self):
        rows = messages("邻居说，上个月，我还以为：", FACT, AGAIN)
        rows[0]["expires_at"] = 10
        with patch.object(association, "monotonic", return_value=1) as clock:
            for control in (withdrawal("0"), None):
                clock.return_value = 1
                live = views56.ReportSession(**OPTS)
                first = run(rows[:2], live)
                self.assertEqual(first["report_links"][-1]["reason"], "modal_owner_unknown")
                journal = [*rows[:2], rows[1]]
                self.assertEqual(first, live.begin(journal, compare=True))
                if control:
                    journal.append(control)
                    self.assertIsNone(live.begin(journal))
                else:
                    clock.return_value = 10
                out = live.begin([*journal, rows[2]], compare=True)
                self.assertNotIn("邻居", str(out))
                self.assertEqual(len(out["report_links"]), 1)
                edge = out["report_links"][0]
                self.assertEqual((edge["reason"], edge["origin"]), ("prior_restriction", None))
                self.assertNotIn([edge["content"][0], 1, 2], admitted(out))

    def test_living_session_retrospective_reply_and_descendant(self):
        rows = messages("我很失望。", "嗯。", FACT, "上条消息，我可能记错了。", AGAIN)
        rows[1]["reply_to"] = ["0", 1]
        rows[2]["reply_to"] = ["1", 1]
        rows[3]["reply_to"] = ["0", 1]
        session = LivingSession(**OPTS, agent="assistant", zone="UTC")
        def push(n):
            return session.begin(rows[:n], activities=[], now_utc=1800000000+n)
        for i in range(1, 4):
            before = push(i)
        self.assertIn([0, 2, 4], personal(before, "emotion"))
        self.assertIn([2, 1, 2], admitted(before))
        push(4)
        after = push(5)
        self.assertEqual(cold(rows)["consumer_views"], after["consumer_views"])
        self.assertNotIn([0, 2, 4], personal(after, "emotion"))
        self.assertNotIn([2, 1, 2], admitted(after))
        self.assertFalse(after["pas"]["living"])
        self.assertFalse(after["pas"]["context"])
        self.assertIsNone(push(5))
