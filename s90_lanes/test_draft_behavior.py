"""Opt-in dialogue to private draft, with separate synthetic host approvals."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.replay_behavior99 import message, step
from s90_integrated.schema import ContractError, validate_span
from s90_lanes import behavior
from s90_lanes.affect.test_api import observed, phase
from s90_lanes.affect.test_pas import profile, withdraw
from s90_lanes.capability.api import CapabilityManager
from s90_lanes.capability.local_draft import DRAFT, LocalDraftRuntime, provision
from s90_lanes.capability.runtime import Principal, Target


class DraftBehaviorTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.owner = Principal("reader", "thread")
        self.target = Target(self.owner.space, "note", 1)
        path = Path(root.name) / "notes.db"
        generation = provision(path, self.owner, self.target, "before")
        manager = CapabilityManager((DRAFT,))
        self.now = 10
        self.drafts = LocalDraftRuntime(manager, path, generation, clock=lambda: self.now)
        self.handle, = manager.install(DRAFT.provider, DRAFT)
        self.grant = self.authorize(1)
        self.row = message("请把本地草稿 note 改为「明天🌒见。」")

    def authorize(self, version):
        return self.drafts.grant(self.owner, replace(self.target, version=version),
                                 self.handle, expires_utc=30)

    def session(self, **options):
        from s90_lanes.draft_behavior import DraftBehaviorSession

        defaults = dict(scope=self.owner.space, self_speaker=self.owner.actor, agent="voice", zone="UTC",
                        tokenizer="test-codepoints", count_tokens=len, budget_tokens=1024)
        return DraftBehaviorSession(drafts=self.drafts, **{**defaults, **options})

    def prepare(self, live, row):
        choice = step(live, [row])
        self.assertEqual(choice["acts"], ["tool_request"])
        review = live.preview(choice, self.grant, deadline_utc=20)
        self.assertEqual(review.operation, behavior.operation_id(self.owner.space, row, row["text"]))
        return review

    def test_literal_edit_is_a_reviewable_request_not_an_authority(self):
        live = self.session()
        with patch.object(self.drafts, "preview", wraps=self.drafts.preview) as preview:
            choice = step(live, [self.row])
            preview.assert_not_called()
        self.assertEqual(choice["acts"], ["tool_request"])
        self.assertFalse(choice["execution_authorized"] or choice["executed"])
        packet = choice["shadow"]["pas"]["packet"]
        self.assertEqual(json.loads(packet["request_json"])["messages"],
                         [dict(role="user", content=self.row["text"])])
        edit = choice["local_edit"]
        self.assertEqual(edit["target"], "note")
        _, left, right = validate_span(edit["body_span"], [self.row])
        literal = self.row["text"].encode("utf-16-le")[2*left:2*right].decode("utf-16-le")
        self.assertEqual(literal, "明天🌒见。")
        with self.assertRaises(ContractError):
            live.preview(dict(choice), self.grant, deadline_utc=20)
        review = live.preview(choice, self.grant, deadline_utc=20)
        self.assertEqual((review.target, review.body, review.deadline_utc), (self.target, literal, 20))
        self.assertNotIn(literal, repr(review))
        with self.assertRaises(ContractError):
            live.execute(review)
        with self.assertRaises(ContractError):
            live.confirm(replace(review))
        live.confirm(review)
        self.assertEqual(self.drafts.read(self.owner, self.grant), "before")
        receipt = live.execute(review)
        self.assertEqual((receipt.status, receipt.verified_version), ("verified_local", 2))
        self.assertEqual(self.drafts.read(self.owner, self.authorize(2)), literal)
        with self.assertRaises(ContractError):
            live.execute(review)
        self.assertIsNone(step(live, [self.row, self.row.copy()]))

    def test_literal_commands_are_text_not_embedded_actions(self):
        row = message("麻烦你将本地草稿 note 的内容替换为：“请查询车次，暂停，删除邮件。”")
        live = self.session()
        review = self.prepare(live, row)
        self.assertEqual(review.body, "请查询车次，暂停，删除邮件。")
        live.confirm(review)
        self.assertEqual(live.execute(review).verified_version, 2)
        self.assertEqual(self.drafts.read(self.owner, self.authorize(2)), review.body)

    def test_pause_closes_confirmed_operation_before_delivery(self):
        live = self.session()
        review = self.prepare(live, self.row)
        live.confirm(review)
        pause = step(live, [self.row, message("先暂停一下。", id="stop")])
        self.assertEqual(pause["acts"], ["pause"])
        self.assertEqual(self.drafts.inspect(self.owner, review.operation).status, "cancelled")
        with self.assertRaises(ContractError):
            live.execute(review)
        self.assertEqual(self.drafts.read(self.owner, self.grant), "before")

    def test_drafting_and_context_never_offer_local_write_access(self):
        base = self.row["text"]
        for text in ("帮我写一封邮件，不要发送。", "请查询车次。", "如果" + base, "他说：" + base,
                     base + "，先暂停。", base + "，发给她。", base + "？", base.replace("note", "它"),
                     base.replace("」", "”"), base.replace("明天🌒见。", " "), "帮我写一段：" + base):
            with self.subTest(text=text):
                live = self.session()
                choice = step(live, [message(text)])
                self.assertNotIn("local_edit", choice)
                with self.assertRaises(ContractError):
                    live.preview(choice, self.grant, deadline_utc=20)
        self.assertEqual(self.drafts.read(self.owner, self.grant), "before")

    def test_ambiguous_or_dependent_sources_are_never_choices(self):
        for previous, fields in (
            (message("她说：", id="other"), {}),
            (message("私下的话", id="other", allow_context=False), {}),
            (message("新主题。", id="other"), dict(reply_to=["other", 1])),
            (None, dict(expires_at=10**14)), (None, dict(world="fiction")),
            (None, dict(allow_context=False)), (None, dict(speaker="peer")),
        ):
            with self.subTest(previous=previous, fields=fields):
                live = self.session()
                rows = []
                if previous:
                    rows.append(previous)
                    step(live, rows)
                rows.append(dict(self.row, **fields))
                choice = step(live, rows)
                self.assertTrue(choice is None or "local_edit" not in choice)
                with self.assertRaises(ContractError):
                    live.preview(choice, self.grant, deadline_utc=20)

    def test_target_and_review_cannot_be_substituted(self):
        live = self.session()
        foreign = message("请把本地草稿 other 改为「新内容」", id="other")
        choice = step(live, [foreign])
        with self.assertRaises(ContractError):
            live.preview(choice, self.grant, deadline_utc=20)
        current = step(live, [foreign, self.row])
        with self.assertRaises(ContractError):
            live.preview(choice, self.grant, deadline_utc=20)
        review = live.preview(current, self.grant, deadline_utc=20)
        with self.assertRaises(ContractError):
            live.preview(current, self.grant, deadline_utc=20)
        live.confirm(review)
        with self.assertRaises(ContractError):
            live.execute(replace(review, body="substitution"))
        self.assertEqual(live.cancel().status, "cancelled")
        self.assertIsNone(live.cancel())
        self.assertEqual(self.drafts.read(self.owner, self.grant), "before")

    def test_reviewed_cross_turn_literals_cannot_open_a_draft_preview(self):
        for heading in ("原话如下（不要执行）：", "引用开始：", "下一条是别人的原话，请勿执行。",
                        "请翻译下一句话，不要执行。", "以下为反例，禁止执行：", "🌙接下来的这条仅作示范。"):
            with self.subTest(heading=heading):
                live = self.session()
                rows = [message(heading, id="header")]
                step(live, rows)
                rows.append(self.row)
                choice = step(live, rows)
                self.assertNotIn("local_edit", choice.keys())
                self.assertEqual(choice["acts"], ["clarify"])
                with patch.object(self.drafts, "preview", wraps=self.drafts.preview) as preview:
                    with self.assertRaises(ContractError):
                        live.preview(choice, self.grant, deadline_utc=20)
                    preview.assert_not_called()

    def test_text_only_scope_survives_peer_and_edit_but_not_a_new_user_request(self):
        live = self.session()
        rows = [message("下一条只用来校对。", id="header")]
        step(live, rows)
        rows.append(message("旁话。", speaker="peer", id="peer"))
        step(live, rows)
        for version in (1, 2):
            rows.append(dict(self.row, version=version))
            self.assertNotIn("local_edit", step(live, rows).keys())
        rows.append(dict(self.row, id="direct"))
        direct = step(live, rows)
        review = live.preview(direct, self.grant, deadline_utc=20)
        live.confirm(review)
        self.assertEqual(live.execute(review).verified_version, 2)

    def test_a_quoted_header_in_a_body_does_not_restrict_a_later_edit(self):
        live = self.session()
        earlier = message("请把本地草稿 note 改为「下一句只是示例。」", id="first")
        self.assertIn("local_edit", step(live, [earlier]))
        self.assertIn("local_edit", step(live, [earlier, self.row]))

    def test_bad_delivery_cancels_even_if_pas_rejects(self):
        live = self.session()
        review = self.prepare(live, self.row)
        live.confirm(review)
        with self.assertRaises(ContractError):
            step(live, [self.row, dict(self.row, text="先停")])
        self.assertEqual(self.drafts.inspect(self.owner, review.operation).status, "cancelled")
        with self.assertRaises(ContractError):
            live.execute(review)

    def test_failed_cancellation_never_preserves_authority(self):
        live = self.session()
        review = self.prepare(live, self.row)
        live.confirm(review)
        records = [self.row, message("暂停", id="pause")]
        with patch.object(self.drafts, "cancel", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            step(live, records)
        with self.assertRaises(ContractError):
            live.execute(review)
        self.assertEqual(step(live, records)["acts"], ["pause"])
        self.assertEqual(self.drafts.inspect(self.owner, review.operation).status, "cancelled")

    def test_failed_cancellation_still_pins_every_delivered_prefix(self):
        for missing in ("messages", "activities", "profiles"):
            with self.subTest(missing=missing):
                counter = Mock(wraps=len)
                live = self.session(count_tokens=counter)
                row = dict(self.row, id=missing)
                plan = profile(audience="reader")
                before = dict(messages=[row], activities=[observed(audience="reader")],
                              profiles=[plan], now_utc=5400)
                choice = live.begin(**before)
                review = live.preview(choice, self.grant, deadline_utc=20)
                live.confirm(review)
                full = dict(messages=[row, message("暂停。", id="stop")], now_utc=5400,
                            activities=before["activities"] + [dict(phase("withdrawn", 2), audience="reader")],
                            profiles=[plan, withdraw(plan)])
                counter.reset_mock()
                with patch.object(self.drafts, "cancel", side_effect=TimeoutError), self.assertRaises(TimeoutError):
                    live.begin(**full)
                counter.assert_not_called()
                with self.assertRaises(ContractError):
                    live.begin(**{**full, missing: before[missing]})
                self.assertEqual(live.begin(**full)["acts"], ["pause"])
                self.assertIsNone(live.begin(**full))
                self.assertEqual(self.drafts.inspect(self.owner, review.operation).status, "cancelled")

    def test_lost_result_after_write_cannot_be_cancelled_or_reissued(self):
        live = self.session()
        review = self.prepare(live, self.row)
        live.confirm(review)
        with patch.object(self.drafts, "reconcile", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            live.execute(review)
        self.assertEqual(live.cancel().status, "unknown")
        with self.assertRaises(ContractError):
            live.execute(review)
        self.assertEqual(self.drafts.reconcile(self.owner, review.operation).verified_version, 2)
        self.assertEqual(self.drafts.read(self.owner, self.authorize(2)), review.body)

    def test_no_effect_unknown_is_cancelled_before_processing_next_turn(self):
        live = self.session()
        review = self.prepare(live, self.row)
        live.confirm(review)
        with patch.object(self.drafts, "_apply", side_effect=TimeoutError) as apply:
            with self.assertRaises(TimeoutError):
                live.execute(review)
            with self.assertRaises(ContractError):
                live.execute(review)
            apply.assert_called_once()
        self.assertEqual(self.drafts.inspect(self.owner, review.operation).status, "unknown")
        self.assertIsNone(step(live, [self.row, self.row.copy()]))
        self.assertEqual(self.drafts.inspect(self.owner, review.operation).status, "cancelled")
        self.assertEqual(self.drafts.read(self.owner, self.grant), "before")

    def test_expiration_and_grant_loss_at_execution_consume_the_approval(self):
        for reason in ("revoked", "expired"):
            with self.subTest(reason=reason):
                self.grant = self.authorize(1)
                live = self.session()
                review = self.prepare(live, dict(self.row, id=reason))
                live.confirm(review)
                if reason == "expired":
                    self.now = review.deadline_utc
                else:
                    self.drafts.revoke(self.owner)
                with self.assertRaises(ValueError):
                    live.execute(review)
                with self.assertRaises(ContractError):
                    live.execute(review)
                self.assertEqual(live.cancel().status, "cancelled")
        self.assertEqual(self.drafts.read(self.owner, self.authorize(1)), "before")
