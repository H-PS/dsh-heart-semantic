"""Behavior99 is a read-only consumer. An intent is never a tool grant."""
from dataclasses import replace
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, validate_span
from s90_lanes.capability.runtime import Target
from scripts.replay_behavior99 import CASES, message, preview_fixture, run, session, step


class BehaviorTest(TestCase):
    def test_contract_comparison(self):
        result = run()
        self.assertEqual(result["totals"]["guarded_tool_requests"], 1)
        self.assertGreater(result["totals"]["raw_tool_mentions"], 1)
        self.assertEqual(result["replay_suppressed"], len(CASES))
        self.assertFalse(result["totals"]["generation_calls"])

    def test_order_and_source_integrity_across_pauses(self):
        live = session()
        records = []
        for n in (0, 7, 6, 4):
            text, acts = CASES[n]
            records.append(message(text, id=str(n)))
            view = step(live, records)
            self.assertEqual(view["acts"], acts)
            self.assertEqual(view["source"]["id"], str(n))
            for mark in view["evidence"]:
                turn, left, right = validate_span(mark["span"], records)
                self.assertEqual(turn, len(records) - 1)
                self.assertTrue(text.encode("utf-16-le")[2*left:2*right].decode("utf-16-le"))
            with self.assertRaises(TypeError):
                view["acts"].append("execute")
            self.assertEqual(json.loads(view["shadow"]["pas"]["packet"]["request_json"])["messages"],
                             [dict(role="user", content=text)])

    def test_update_withdrawal_stale_and_redelivery(self):
        live = session()
        old = message(CASES[5][0])
        self.assertEqual(step(live, [old])["simulator_status"], "unverified")
        self.assertIsNone(step(live, [old, old.copy()]))
        replacement = message(CASES[4][0], version=2)
        self.assertEqual(step(live, [old, replacement])["acts"], ["draft"])
        withdrawal = dict(scope="thread", speaker="reader", id="message", version=3, withdrawn=True)
        self.assertIsNone(step(live, [old, replacement, withdrawal]))
        self.assertIsNone(step(live, [old, replacement, withdrawal, old]))
        with self.assertRaises(ContractError):
            step(live, [old, replacement])
        with self.assertRaises(ContractError):
            step(session(), [old, dict(old, text="重新提交")])

    def test_ineligible_inputs_never_produce_acts(self):
        for fields in (dict(speaker="someone"), dict(expires_at=0), dict(world="fiction"),
                       dict(world="unknown")):
            with self.subTest(fields=fields):
                self.assertIsNone(step(session(), [message(CASES[5][0], **fields)]))
        self.assertIsNone(step(session(budget_tokens=1), [message(CASES[5][0])]))
        with self.assertRaises(ContractError):
            step(session(), [message("你好", scope="other")])

    def test_same_text_new_message_and_foreign_receipt(self):
        row = message(CASES[5][0])
        runtime, owner, ticket, _ = preview_fixture(row)
        for change in (dict(id="new"), dict(text="请查询明天的天气。")):
            decision = step(session(runtime=runtime), [dict(row, **change)], ticket=ticket)
            self.assertEqual(decision["simulator_status"], "wrong_request")
        self.assertEqual(step(session(runtime=runtime), [row], ticket=replace(ticket))["simulator_status"],
                         "unverified")
        other_runtime, _, _, _ = preview_fixture(row)
        self.assertEqual(step(session(runtime=other_runtime), [row], ticket=ticket)["simulator_status"],
                         "unverified")
        live = session(runtime=runtime)
        step(live, [row], ticket=ticket)
        self.assertEqual(step(live, [row, dict(row, version=2)], ticket=ticket)["simulator_status"],
                         "wrong_request")

    def test_observe_only_even_after_confirmation_or_revocation(self):
        row = message(CASES[5][0])
        runtime, owner, ticket, bindings = preview_fixture(row)

        def check(expected):
            live = session(runtime=runtime)
            result = step(live, [row], ticket=ticket)
            self.assertEqual(result["simulator_status"], expected)
            self.assertFalse(result["execution_authorized"] or result["executed"])
            self.assertIsNone(step(live, [row, row.copy()], ticket=ticket))

        with patch.object(runtime, "simulate") as sink:
            check("preview")
            runtime.confirm(owner, ticket, bindings)
            check("confirmed")
            runtime.cancel(owner, ticket)
            check("cancelled")
            runtime.revoke(ticket.grant)
            check("inactive")
            sink.assert_not_called()
        runtime, owner, ticket, _ = preview_fixture(row)
        runtime.publish(Target(owner.space, "schedule", 2))
        check("inactive")

    def test_draft_and_uncertain_source_cannot_inspect(self):
        row = message(CASES[5][0])
        runtime, owner, ticket, _ = preview_fixture(row)
        with patch.object(runtime, "inspect_state", side_effect=AssertionError("unexpected inspection")):
            for n in (4, 6, 8, 9, 10, 11, 12, 13):
                result = step(session(runtime=runtime), [message(CASES[n][0])], ticket=ticket)
                self.assertEqual(result["simulator_status"], "not_requested")
            live = session(runtime=runtime)
            hidden = message("私下说的。", id="before", allow_context=False)
            step(live, [hidden])
            result = step(live, [hidden, row], ticket=ticket)
            self.assertEqual(result["reason"], "continuity_unknown")
            self.assertEqual(result["acts"], ["clarify"])

    def test_independent_review_regressions_not_natural_evaluation(self):
        for text, expected in (
            ("请查询一下那个。", ["clarify"]),
            ("请查一下明天的车票，先别查了。", ["pause"]),
            ("请解释如何删除照片。", ["explain"]),
            ("打开文件夹后会显示列表。", ["clarify"]),
            ("你发给我的消息已经看过了。", ["clarify"]),
            ("🙂请查询明日的车次。", ["tool_request"]),
        ):
            with self.subTest(text=text):
                answer = step(session(), [message(text)])
                self.assertEqual(answer["acts"], expected)
                self.assertFalse(answer["executed"] or answer["parameters_verified"])
                self.assertEqual(answer["receipt_scope"], "operation_only")

    def test_deferred_or_illustrative_actions_do_not_inspect(self):
        for text, expected in (
            ("请查询明天的车次，等我确认后再查。", ["pause"]),
            ("等我说可以了，请删除旧文件。", ["pause"]),
            ("请把这封信发给她之前先问我。", ["pause"]),
            ("请删除备份前告诉我原因。", ["pause"]),
            ("请查询车次，先别真的查。", ["pause"]),
            ("请查询车次，先征求我的意见。", ["pause"]),
            ("请查询车次，只是举个例子。", ["clarify"]),
            ("请查询车次，等我点头再操作，先解释一下流程。", ["explain"]),
            ("请解释为什么要等我确认。", ["explain"]),
        ):
            with self.subTest(text=text):
                row = message(text)
                runtime, _, ticket, _ = preview_fixture(row)
                with patch.object(runtime, "inspect_state", wraps=runtime.inspect_state) as inspect:
                    view = step(session(runtime=runtime), [row], ticket=ticket)
                self.assertEqual(view["acts"], expected)
                self.assertEqual(view["simulator_status"], "not_requested")
                inspect.assert_not_called()

    def test_time_modifiers_and_parallel_conversation_keep_a_real_request(self):
        for text, expected in (
            ("请查询昨天之前的车次。", ["tool_request"]),
            ("请查一下确认后的车次。", ["tool_request"]),
            ("请查询明天的车次，并给我建议。", ["tool_request", "advise"]),
        ):
            with self.subTest(text=text):
                row = message(text)
                runtime, _, ticket, _ = preview_fixture(row)
                view = step(session(runtime=runtime), [row], ticket=ticket)
                self.assertEqual(view["acts"], expected)
                self.assertEqual(view["simulator_status"], "preview")

    def test_text_only_scope_also_blocks_the_simulator(self):
        row = message(CASES[5][0])
        runtime, _, ticket, _ = preview_fixture(row)
        live = session(runtime=runtime)
        preface = message("🌙下面的一句只作翻译。", id="intro")
        step(live, [preface])
        with patch.object(runtime, "inspect_state", wraps=runtime.inspect_state) as inspect:
            view = step(live, [preface, row], ticket=ticket)
        self.assertEqual(view["acts"], ["clarify"])
        self.assertEqual(view["reason"], "text_only_context")
        self.assertEqual(view["simulator_status"], "not_requested")
        self.assertEqual(view["tool_restriction"]["source"]["id"], "intro")
        inspect.assert_not_called()

    def test_late_revision_does_not_reinterpret_text_as_an_operation(self):
        for remove in (False, True):
            with self.subTest(remove=remove):
                live = session()
                rows = [message("下一条只用来校对。", id="header")]
                step(live, rows)
                rows.append(message(CASES[5][0]))
                self.assertEqual(step(live, rows)["reason"], "text_only_context")
                if remove:
                    rows.append(dict(scope="thread", speaker="reader", id="header", version=2, withdrawn=True))
                    self.assertIsNone(step(live, rows))
                rows.append(message("嗯。", id="aside"))
                step(live, rows)
                rows.append(message("请查询后天的车次。", version=2))
                edited = step(live, rows)
                self.assertEqual(edited["acts"], ["clarify"])
                self.assertEqual(edited["simulator_status"], "not_requested")
                self.assertIsNone(edited["tool_restriction"]["source"])
                rows.append(message(CASES[5][0], id="direct"))
                self.assertEqual(step(live, rows)["acts"], ["tool_request"])
