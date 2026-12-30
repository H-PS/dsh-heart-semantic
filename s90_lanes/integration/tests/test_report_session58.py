"""Live report journal checks using public synthetic inputs and the real consumer chain."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import association, shadow, views56
from s90_lanes.integration.tests.test_association import row
from s90_lanes.integration.tests.test_report_scope import journal
from s90_lanes.integration.tests.test_views56 import messages, personal


def session():
    return views56.ReportSession(scope="local", self_speaker="A")


def run(rows, live=None):
    live = live or session()
    for i in range(1, len(rows)+1):
        out = live.begin(rows[:i], compare=True)
    return out


def withdrawal(key):
    return row(key, version=2, withdrawn=True)


class LiveReports(TestCase):
    def test_restrictions_survive_a_malformed_batch_or_concurrent_append(self):
        for inflight in (False, True):
            for tail in (None, row("bad", "嗯。", version=3), row("\udfff", "晚安。")):
                live = session()
                rows = messages("我买了咖啡。", "我喝了咖啡。")
                live.begin(rows[:1])
                if not inflight:
                    live.begin(rows)
                earlier = rows.copy()

                def revoke(*args, **kwargs):
                    rows.extend([withdrawal("0"), tail])
                    if inflight:
                        raise RuntimeError("interrupted")

                if not inflight:
                    revoke()
                with patch.object(shadow, "analyze_dialogue", side_effect=revoke) as decode:
                    with self.assertRaises(ContractError):
                        live.begin(rows)
                    with self.assertRaises(ContractError):
                        live.begin(earlier)
                    self.assertIsNone(live.begin(rows[:-1]))
                    self.assertEqual(decode.call_count, int(inflight))
                now = row("2", "我喝了咖啡。", allow_context=True)
                out = live.begin([*rows[:-1], now], compare=True)
                self.assertFalse(any(ref and ref["id"] == "0" for ref in out["sources"]))

    def test_skipped_credit_cannot_be_elided_or_decoded_as_a_live_turn(self):
        rows = messages("我买了咖啡。", "这是她的原话。", "我喝了咖啡。")
        for tail in ([], [None]):
            live = session()
            live.begin(rows[:1])
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                for bad in ([*rows, *tail], rows[:2], [rows[0], rows[2]]):
                    with self.assertRaises(ContractError):
                        live.begin(bad)
                decode.assert_not_called()
                self.assert_unused(live.begin(rows, compare=True), 0)
                decode.assert_called_once()

    def assert_unused(self, out, turn):
        self.assertTrue(out["authorized"] and out["healthy"])
        for view in ("life", "emotion"):
            self.assertFalse(any(t == turn for t, _, _ in personal(out, view)))
        for arm in (out["pas"], *out["arms"].values()):
            self.assertFalse(any(m["turn"] == turn for m in arm["context"]))

    def test_lost_credit_only_retains_a_veto_on_its_original_target(self):
        base = messages("我买了咖啡。", "这是她的留言。", "我喝了咖啡。")
        for caption in ("这是她的留言。", "嗯。"):
            first = dict(base[1], text=caption)
            for change in (withdrawal("1"), dict(first, version=2, text="明天见。")):
                with self.subTest(caption=caption, change=change["version"]):
                    rows = [base[0], first, change, base[2]]
                    cold = journal(rows, compare=True)
                    self.assert_unused(cold, 0)
                    out = run(rows)
                    self.assertIn([len(out["sources"])-1, 1, 2], personal(out))
                    if caption == "嗯。":
                        self.assertFalse(out["report_links"])
                        self.assertEqual(out["pas"]["context"], [dict(turn=0, text=base[0]["text"])])
                    else:
                        self.assert_unused(out, 0)
                        self.assertEqual(out["report_links"], [
                            dict(reason="prior_restriction", origin=None, content=[0, 0, 6])])

    def test_credit_expires_without_exposing_its_body_or_old_coordinates(self):
        rows = messages("我害怕了。", "——小秋说", "我喝了咖啡。")
        rows[1]["expires_at"] = 7
        live = session()
        with patch.object(association, "monotonic", return_value=6):
            seen = run(rows[:2], live)
            self.assertEqual(seen["report_links"][0]["origin"], [1, 0, 5])
        with patch.object(association, "monotonic", return_value=7):
            with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
                out = live.begin(rows, compare=True)
                self.assertEqual([r["text"] for r in decode.call_args.args[0]],
                                 [rows[0]["text"], rows[-1]["text"]])
        self.assert_unused(out, 0)
        self.assertIsNone(out["sources"][1])
        self.assertNotIn("小秋", str(out))
        self.assertEqual(out["report_links"], [
            dict(reason="prior_restriction", origin=None, content=[0, 0, 5])])

    def test_reply_credits_bind_exact_version_and_redelivery_is_idempotent(self):
        rows = messages("我买了咖啡。", "我买了果汁。", "这是她的留言。", "我喝了咖啡。")
        rows[2]["reply_to"] = ["0", 1]
        live = session()
        out = run(rows[:3], live)
        self.assert_unused(out, 0)
        self.assertEqual(out, live.begin([*rows[:3], rows[0]], compare=True))
        self.assertEqual(len(out["report_links"]), 1)
        new = dict(rows[0], version=2)
        live.begin([*rows[:3], new])
        after = live.begin([*rows[:3], new, rows[-1]], compare=True)
        self.assertEqual(after["report_links"], [])
        self.assertEqual(after["pas"]["context"], [dict(turn=1, text=new["text"])])
        self.assertEqual(after["sources"][1]["version"], 2)

    def test_peer_cannot_close_even_when_original_opening_is_evicted(self):
        rows = messages("来信：“", *(["”"]*50), "我害怕了。", "”我买了咖啡。", "我喝了咖啡。")
        for peer in rows[1:51]:
            peer["speaker"] = "B"
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            out = run(rows)
            self.assertEqual(decode.call_count, 4)
        self.assertEqual(len(out["sources"]), 50)
        self.assertTrue(all(source is None for source in out["sources"][:47]))
        self.assert_unused(out, 47)
        self.assertEqual(out["report_links"], [
            dict(reason="prior_restriction", origin=None, content=[47, 0, 5]),
            dict(reason="prior_restriction", origin=None, content=[48, 0, 1])])
        self.assertIn([48, 2, 3], personal(out))

    def test_inaccessible_gap_has_identical_outcome_for_different_hidden_bodies(self):
        for hidden in (dict(allow_context=False), dict(world="fiction"), dict(expires_at=0)):
            outputs = []
            for body in ("这是她的留言。", "嗯。", "来信：“"):
                rows = messages("我买了咖啡。", body, "我害怕了。", "我喝了咖啡。")
                rows[1].update(hidden)
                out = run(rows)
                self.assert_unused(out, 0)
                self.assert_unused(out, 2)
                self.assertIsNone(out["sources"][1])
                self.assertEqual(out["pas"]["current"]["text"], rows[-1]["text"])
                self.assertEqual(out["report_links"], journal(rows)["report_links"])
                outputs.append(out)
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(outputs[1], outputs[2])

    def test_prefix_bounds_lock_types_and_stable_ordinal(self):
        rows = messages("🎈我害怕了。", "嗯。", "我喝了咖啡。")
        saved = deepcopy(rows)
        live = session()
        with self.assertRaises(ContractError):
            live.begin(rows[:2])
        live.begin(rows[:1])
        for edited in (dict(text="我买了咖啡。"), dict(scope="other"), dict(allow_context=False),
                       dict(version=True), dict(speaker="B")):
            with self.assertRaises(ContractError):
                live.begin([dict(rows[0], **edited)])
        with self.assertRaises(ContractError):
            live.begin(rows[:1], compare=1)
        with live._lock, self.assertRaises(ContractError):
            live.begin(rows[:2])
        live.begin(rows[:2])
        with self.assertRaises(ContractError):
            live.begin(rows[:1])
        with self.assertRaises(ContractError):
            live.begin([*rows, *([rows[0]]*254)])
        out = live.begin(rows)
        self.assertEqual(rows, saved)
        self.assertIn([0, 3, 5], personal(out, "emotion"))

    def test_nesting_overflow_suspends_subsequent_personal_use_and_preserves_utf16(self):
        rows = messages("📧“"*65, "我买了咖啡。", "我喝了咖啡。")
        out = run(rows)
        self.assert_unused(out, 1)
        self.assertEqual(out["report_links"][0]["content"], [0, 0, utf16_length(rows[0]["text"])])
        self.assertTrue(all(e["reason"] == "continuity_unknown" for e in out["report_links"]))

    def test_withdrawn_or_revised_closure_cannot_release_quoted_content(self):
        for opening, closing, more in (("来信：“", "”", []), ("来信：“「", "」", ["”"])):
            rows = messages(opening, closing, *more, "我买了咖啡。", "我害怕了。", "我喝了咖啡。")
            for edit in (withdrawal("1"), dict(rows[1], version=2, text="嗯。")):
                with self.subTest(opening=opening, edit=edit):
                    out = run([*rows[:2], edit, *rows[2:]])
                    first = len(out["sources"])-3
                    self.assert_unused(out, first)
                    self.assert_unused(out, first+1)
                    self.assertTrue(any(e["reason"] == "continuity_unknown" for e in out["report_links"]))

    def test_inherited_closure_depends_on_its_live_parent(self):
        rows = messages("嗯。", "来信：“", "”", "我买了咖啡。", "我喝了咖啡。")
        rows[2]["reply_to"] = ["0", 1]
        live = session()
        prior = run(rows[:4], live)
        self.assertIn([3, 1, 2], personal(prior))
        change = [*rows[:4], withdrawal("0")]
        self.assertIsNone(live.begin(change))
        out = live.begin([*change, rows[-1]], compare=True)
        self.assert_unused(out, 1)
        self.assertEqual(out["sources"][1]["id"], "3")

    def test_expiring_closure_past_decoder_horizon_is_checked_after_packing(self):
        rows = messages("来信：“", "”", *(["嗯。"]*50), "我买了咖啡。", "我喝了咖啡。")
        rows[1]["expires_at"] = 5
        for peer in rows[2:-2]:
            peer["speaker"] = "B"
        live = session()
        now = 4
        consume = association._consume

        def expire(window, arm):
            nonlocal now
            result = consume(window, arm)
            if arm == "bounded":
                now = 5
            return result

        with patch.object(association, "monotonic", side_effect=lambda: now):
            fresh = run(rows[:-1], live)
            self.assertIn([49, 1, 2], personal(fresh))
            with patch.object(association, "_consume", side_effect=expire):
                late = live.begin(rows, compare=True)
            self.assertFalse(late["healthy"] or late["authorized"])
            self.assertEqual(late["errors"]["context"], "expired")
            self.assertEqual(late["pas"]["current"]["text"], rows[-1]["text"])
            for arm in (late["pas"], *late["arms"].values()):
                self.assertFalse(arm["context"])
            self.assert_unused(live.begin(rows, compare=True), 48)

    def test_invalidated_reply_is_a_control_and_does_not_stall_the_prefix(self):
        rows = messages("嗯。", "我买了咖啡。", "这是她的原话。", "我喝了咖啡。")
        rows[1]["reply_to"] = ["0", 1]
        rows[2]["reply_to"] = ["1", 1]
        live = session()
        prior = [*rows[:2], withdrawal("0")]
        self.assertIsNone(run(prior, live))
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            self.assertIsNone(live.begin([*prior, rows[2]]))
        after = live.begin([*prior, *rows[2:]], compare=True)
        self.assertEqual(after["pas"]["current"]["text"], rows[-1]["text"])
        self.assert_unused(after, 0)

    def test_inflight_withdrawal_pins_prefix_even_if_decoder_raises(self):
        for failed in (True, False):
            rows = messages("我买了咖啡。", "我喝了咖啡。")
            live = session()
            live.begin(rows[:1])
            consume = association._consume

            def revoke(window, arm):
                result = consume(window, arm)
                rows.append(withdrawal("0"))
                if failed:
                    raise RuntimeError("decoder failure")
                return result

            with patch.object(association, "_consume", side_effect=revoke), self.assertRaises(ContractError):
                live.begin(rows)
            with self.assertRaises(ContractError):
                live.begin(rows[:2])
            self.assertIsNone(live.begin(rows))
            now = row("2", "我喝了咖啡。", allow_context=True)
            after = live.begin([*rows, now], compare=True)
            self.assertFalse(after["pas"]["context"])
            self.assertFalse(any(ref and ref["id"] == "0" for ref in after["sources"]))

    def test_failed_observation_cannot_release_a_hidden_caption(self):
        rows = messages("我买了咖啡。", "这是她的原话。", "我喝了咖啡。")
        live = session()
        live.begin(rows[:1])
        with patch.object(shadow, "analyze_dialogue", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            live.begin(rows[:2])
        with self.assertRaises(ContractError):
            live.begin(rows[:1])
        with self.assertRaises(ContractError):
            live.begin([rows[0],dict(rows[1], text="嗯。")])
        self.assert_unused(live.begin(rows, compare=True), 0)
