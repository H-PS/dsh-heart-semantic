"""Recovery contracts for the read-only, host-pinned restriction journal."""
from copy import deepcopy
from hashlib import sha256
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import association, report_checkpoint, shadow, views56
from .test_report_session58 import withdrawal
from .test_views56 import messages, personal

OPTIONS = dict(scope="local", self_speaker="A", modal_policy="clausal")


def recover(rows, blob, **options):
    return views56.ReportSession.restore(
        rows, checkpoint=blob, **(OPTIONS | dict(expected_sha256=sha256(blob).hexdigest()) | options))


def encoded(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":")).encode()


class ReportRecovery(TestCase):
    def setUp(self):
        clock = patch.object(association, "monotonic", return_value=3)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def test_roundtrip_after_every_step_and_resumption_without_replaying_prose(self):
        traces = [
            messages("🪁我以为", "我喝了咖啡。", "我喝了果汁。"),
            messages("她说，我以为", "我买了咖啡。", "我又买了咖啡。"),
            messages("同事说：", "我买了咖啡。", "这是她的原话。"),
            messages("📧“『", "我害怕了。", "』”我买了咖啡。", "我喝了咖啡。"),
            messages("📧“"*65, "我买了咖啡。", "我喝了咖啡。"),
            messages("我买了咖啡。", "嗯。", "我喝了咖啡。", "这是她的留言。"),
        ]
        traces[-1][1]["allow_context"] = False
        traces[-1][-1]["reply_to"] = ["0", 1]
        for rows in traces:
            original = deepcopy(rows)
            live, resumed = [views56.ReportSession(**OPTIONS) for _ in range(2)]
            for end in range(1, len(rows)+1):
                prefix = rows[:end]
                expected = live.begin(prefix, compare=True)
                self.assertEqual(resumed.begin(prefix, compare=True), expected)
                with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError), \
                     patch.object(views56.ReportBook, "_observe", side_effect=AssertionError):
                    blob = resumed.checkpoint()
                    self.assertEqual(blob, live.checkpoint())
                    resumed = recover(prefix, blob)
                    self.assertEqual(resumed.checkpoint(), blob)
            self.assertEqual(rows, original)

    def test_withdrawn_credit_stays_hidden_and_preserves_its_veto(self):
        rows = messages("我买了咖啡。", "——小冬说", "我喝了咖啡。")
        prefix = [*rows[:2], withdrawal("1")]
        s = views56.ReportSession(**OPTIONS)
        for i in range(1, len(prefix)+1):
            s.begin(prefix[:i])
        blob = s.checkpoint()
        for phrase in ("小冬", "咖啡", "local"):
            self.assertNotIn(phrase, json.dumps(json.loads(blob), ensure_ascii=False))
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            resumed = recover([*prefix, rows[0]], blob)
            self.assertIsNone(resumed.begin(prefix))
            decode.assert_not_called()
            out = resumed.begin([*prefix, rows[-1]], compare=True)
            decode.assert_called_once()
        self.assertEqual([r["text"] for r in decode.call_args.args[0]], [rows[0]["text"], rows[-1]["text"]])
        self.assertEqual(out["report_links"], [dict(reason="prior_restriction", origin=None, content=[0, 0, 6])])
        self.assertNotIn([0, 1, 2], personal(out))
        self.assertIn([1, 1, 2], personal(out))
        for arm in (out["pas"], *out["arms"].values()):
            self.assertEqual(arm["context"], [])

    def test_policy_owner_clock_and_invisible_prefix_are_bound(self):
        rows = messages("早安。", "我买了咖啡。")
        rows[0].update(speaker="B", expires_at=10)
        live = views56.ReportSession(**OPTIONS)
        live.begin(rows[:1])
        old = live.checkpoint()
        live.begin(rows)
        blob = live.checkpoint()
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            for options in (dict(scope="other"), dict(self_speaker="B"), dict(budget_utf16=0),
                            dict(modal_policy="journal"), dict(expected_sha256=sha256(old).hexdigest())):
                with self.assertRaises(ContractError):
                    recover(rows, blob, **options)
            for change in (dict(speaker="A"), dict(text="再见。"), dict(expires_at=9), dict(world="unknown"),
                           dict(allow_context=False), dict(long_term_intent=True), dict(id="elsewhere")):
                with self.assertRaises(ContractError):
                    recover([dict(rows[0], **change), rows[1]], blob)
            self.assertEqual(blob, recover([dict(rows[0], expires_at=10.0), rows[1]], blob).checkpoint())
            for now in (2, float("nan"), True):
                self.clock.return_value = now
                with self.assertRaises(ContractError):
                    recover(rows, blob)

    def test_no_checkpoint_of_skipped_prefix_and_no_stale_projection_during_reentry(self):
        rows = messages("我买了咖啡。", "这是她的留言。", "我喝了咖啡。")
        live = views56.ReportSession(**OPTIONS)
        with self.assertRaises(ContractError):
            live.checkpoint()
        live.begin(rows[:1])
        with live._lock, self.assertRaises(ContractError):
            live.checkpoint()
        with self.assertRaises(ContractError):
            live.begin(rows)
        with self.assertRaises(ContractError):
            live.checkpoint()
        live.begin(rows)
        out = recover(rows, live.checkpoint()).begin(rows)
        self.assertFalse(personal(out))
        self.assertTrue(any(e["reason"] == "continuity_unknown" for e in out["report_links"]))

    def test_clock_observed_during_projection_survives_checkpoint_and_redelivery(self):
        rows = messages("我买了咖啡。", "我喝了咖啡。")
        rows[0]["expires_at"] = 10
        live = views56.ReportSession(**OPTIONS)
        live.begin(rows[:1])
        ticks = iter((6, 11))
        self.clock.side_effect = lambda: next(ticks, 11)
        self.assertIsNone(live.begin(rows)["sources"][0])
        self.clock.side_effect = None
        self.clock.return_value = 8
        for op in (live.checkpoint, lambda: live.begin(rows)):
            with self.assertRaises(ContractError):
                op()
        self.clock.return_value = 12
        copy = recover(rows, live.checkpoint())
        self.assertIsNone(copy.begin(rows)["sources"][0])
        ticks = iter((13, 14, 13))
        self.clock.side_effect = lambda: next(ticks, 13)
        with self.assertRaises(ContractError):
            copy.begin(rows)

    def test_closing_support_expires_even_beyond_the_fifty_row_window(self):
        rows = messages("她写道：“", "”", *(["嗯。"]*50), "我买了咖啡。", "我喝了咖啡。")
        rows[1]["expires_at"] = 7
        for peer in rows[2:-2]:
            peer["speaker"] = "B"
        live = views56.ReportSession(**OPTIONS)
        for i in range(1, len(rows)):
            out = live.begin(rows[:i])
        self.assertIn([49, 1, 2], personal(out))
        blob = live.checkpoint()
        self.clock.return_value = 7
        resumed = recover(rows[:-1], blob)
        out = resumed.begin(rows, compare=True)
        self.assertEqual(out, live.begin(rows, compare=True))
        self.assertFalse(personal(out) or out["pas"]["context"])
        self.assertEqual([e["content"][0] for e in out["report_links"]], [48, 49])

    def test_canonical_format_and_utf16_boundaries_even_with_separate_matching_digest(self):
        rows = messages("🪁“", "我喝了咖啡。")
        live = views56.ReportSession(**OPTIONS)
        live.begin(rows[:1])
        live.begin(rows)
        blob = live.checkpoint()
        state = json.loads(blob)
        edge, = state["edges"]
        for update in (dict(extra=""), dict(schema="old"), dict(quote=[0, 1, 3]),
                       dict(closures=[False]), dict(gap=-1), dict(closing=["”"]*65),
                       dict(watermark=True), dict(tails=[[0, 1, 1, 3, False], state["tails"][1]]),
                       dict(edges=[dict(edge, content=[1, 0, 7])]), dict(edges=[dict(edge, reason="unknown")]),
                       dict(edges=[dict(edge, origin=None)]), dict(edges=[dict(edge, content=[0, 0, 1])])):
            with self.subTest(update=update), self.assertRaises(ContractError):
                recover(rows, encoded(state | update))
        for bad in (b"", b"{}", blob+b" ", b"["*3000, b"x"*(report_checkpoint.MAX_BYTES+1)):
            with self.assertRaises(ContractError):
                recover(rows, bad)
