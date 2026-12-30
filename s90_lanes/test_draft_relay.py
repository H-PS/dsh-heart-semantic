"""Single-host delivery order against a second connection to a disposable private draft."""
from pathlib import Path
from hashlib import sha256
import json
from tempfile import TemporaryDirectory
from time import monotonic
from unittest import TestCase
from unittest.mock import patch

from scripts.replay_behavior99 import message, step
from scripts.replay_draft_relay import OPTIONS
from s90_integrated.schema import ContractError
from s90_lanes.capability.api import CapabilityManager
from s90_lanes.capability.local_draft import DRAFT, LocalDraftRuntime, provision
from s90_lanes.capability.runtime import Principal, Target
from s90_lanes.draft_relay import DraftRelay, RelayedDraftSession, provision_relay


def pin(raw):
    return sha256(raw).hexdigest()


class DraftRelayTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.actor = Principal("reader", "thread")
        self.target = Target("thread", "note", 1)
        self.path = self.root / "draft.db"
        self.head = self.root / "delivery.db"
        self.generation = provision(self.path, self.actor, self.target, "before")
        self.tool = self.tool_for(self.path, self.generation)
        handle, = self.tool.discover()
        self.grant = self.tool.grant(self.actor, self.target, handle, expires_utc=30)
        self.key = provision_relay(self.head, self.tool, self.actor)
        self.relay = DraftRelay(self.head, self.key, self.tool, self.actor)
        self.live = RelayedDraftSession(self.relay, agent="voice", zone="UTC",
                                        tokenizer="characters", count_tokens=len, budget_tokens=1024)
        self.row = message("请把本地草稿 note 改为「明天🌒见。」")
        self.choice = step(self.live, [self.row], ordinal=1)
        self.op = self.choice["local_edit"]["operation"]

    def tool_for(self, path, generation):
        manager = CapabilityManager((DRAFT,))
        manager.install(DRAFT.provider, DRAFT)
        return LocalDraftRuntime(manager, path, generation, clock=lambda: 10)

    def peer(self):
        return DraftRelay(self.head, self.key, self.tool_for(self.path, self.generation), self.actor)

    def preview(self):
        return self.live.preview(self.choice, self.grant, deadline_utc=20)

    def approve(self):
        review = self.preview()
        self.live.confirm(review)
        return review

    def test_confirmed_late_write_is_retired_by_a_different_instance(self):
        review = self.approve()
        receipt = self.peer().advance(2)
        self.assertEqual((receipt.operation, receipt.status), (self.op, "cancelled"))
        with self.assertRaises(ContractError):
            self.live.execute(review)
        self.assertEqual(self.tool.read(self.actor, self.grant), "before")

    def test_new_delivery_before_preview_blocks_even_a_new_grant(self):
        self.assertIsNone(self.peer().advance(2))
        self.grant = self.tool.grant(self.actor, self.target, self.tool.discover()[0], expires_utc=40)
        with self.assertRaises(ContractError):
            self.preview()
        with self.assertRaisesRegex(ValueError, "unknown draft operation"):
            self.tool.inspect(self.actor, self.op)

    def test_pending_preview_cannot_receive_late_approval(self):
        review = self.preview()
        self.assertEqual(self.peer().advance(2).status, "cancelled")
        with self.assertRaises(ContractError):
            self.live.confirm(review)

    def test_no_later_delivery_preserves_exactly_one_confirmed_effect(self):
        review = self.preview()
        with self.assertRaises(ContractError):
            self.live.execute(review)
        self.live.confirm(review)
        result = self.live.execute(review)
        self.assertEqual(result.verified_version, 2)
        self.assertEqual(self.peer().advance(2), result)
        with self.assertRaises(ContractError):
            self.live.execute(review)

    def test_quiet_checkpoint_round_trip_drops_the_old_choice(self):
        checkpoint = self.live.checkpoint()
        restored = RelayedDraftSession.restore(
            checkpoint, self.relay, expected_sha256=pin(checkpoint), messages=[self.row],
            activities=[], profiles=[], ordinal=1, now_utc=1, **OPTIONS)
        with self.assertRaises(ContractError):
            restored.preview(self.choice, self.grant, deadline_utc=20)

    def test_checkpoint_cannot_reintroduce_a_withdrawn_profile(self):
        from s90_lanes.affect.test_pas import profile, withdraw

        old = profile(audience="reader", text="只在此处核对的旧偏好。")
        removal = withdraw(old)
        rows = [self.row, message("暂停。", id="pause")]
        # Freeze the report watermark for byte-for-byte duplicate comparisons.
        self.enterContext(patch("s90_lanes.integration.association.monotonic", return_value=monotonic()))
        self.live.begin(rows, ordinal=2, activities=[], profiles=[old, removal], now_utc=5400)
        raw = self.live.checkpoint()
        self.assertNotIn(old["text"].encode(), raw)

        def recover(profiles):
            return RelayedDraftSession.restore(
                raw, self.relay, expected_sha256=pin(raw), messages=rows, activities=[],
                profiles=profiles, ordinal=2, now_utc=5400, **OPTIONS)

        for label, profiles in (
            ("missing withdrawal", [old]),
            ("empty", []),
            ("changed", [dict(old, text="改写。"), removal]),
            ("extra", [old, removal, profile(True, audience="reader")]),
        ):
            with self.subTest(change=label), self.assertRaisesRegex(ContractError, "profile"):
                recover(profiles)
        self.assertEqual(recover([old, old, removal, removal]).checkpoint(), raw)

    def test_unbound_legacy_history_requires_a_fresh_rebuild(self):
        state = json.loads(self.live.checkpoint())
        state["schema"] = "heart.draft.relay.checkpoint.v1"
        state.pop("profiles", None)
        raw = json.dumps(state, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
        with self.assertRaises(ContractError):
            RelayedDraftSession.restore(
                raw, self.relay, expected_sha256=pin(raw), messages=[self.row],
                activities=[], profiles=[], ordinal=1, now_utc=1, **OPTIONS)

    def test_checkpoint_rejects_equal_numeric_values_with_the_wrong_type(self):
        state = json.loads(self.live.checkpoint())
        state["settings"]["budget_tokens"] = float(OPTIONS["budget_tokens"])
        raw = json.dumps(state, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
        with self.assertRaisesRegex(ContractError, "settings"):
            RelayedDraftSession.restore(
                raw, self.relay, expected_sha256=pin(raw), messages=[self.row],
                activities=[], profiles=[], ordinal=1, now_utc=1, **OPTIONS)

    def test_quiet_checkpoint_replays_life_and_profile_prefixes(self):
        from s90_lanes.affect.test_api import observed, phase
        from s90_lanes.affect.test_pas import profile, withdraw

        data, host = self.root / "prefix-data", self.root / "prefix-host"
        data.mkdir()
        host.mkdir()
        generation = provision(data / "draft.db", self.actor, self.target, "before")
        tool = self.tool_for(data / "draft.db", generation)
        binding = provision_relay(data / "relay.db", tool, self.actor)
        relay = DraftRelay(data / "relay.db", binding, tool, self.actor)
        live = RelayedDraftSession(relay, **OPTIONS)
        preferences = profile(audience="reader")
        first = dict(messages=[self.row], activities=[observed(audience="reader")],
                     profiles=[preferences], now_utc=5400)
        live.begin(**first, ordinal=1)
        checkpoint = live.checkpoint()
        copy_data, copy_host = self.root / "prefix-copy-data", self.root / "prefix-copy-host"
        copy_data.mkdir()
        copy_host.mkdir()
        for path in data.iterdir():
            (copy_data / path.name).write_bytes(path.read_bytes())
        copy_relay = DraftRelay(copy_data / "relay.db", binding, self.tool_for(
            copy_data / "draft.db", generation), self.actor)
        restored = RelayedDraftSession.restore(
            checkpoint, copy_relay, expected_sha256=pin(checkpoint), messages=[self.row],
            activities=first["activities"], profiles=first["profiles"], ordinal=1,
            now_utc=5400, **OPTIONS)
        full = dict(messages=[self.row, message("暂停。", id="pause")], now_utc=5400,
                    activities=first["activities"] + [dict(phase("withdrawn", 2), audience="reader")],
                    profiles=[preferences, withdraw(preferences)])
        expected = live.begin(**full, ordinal=2)
        actual = restored.begin(**full, ordinal=2)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["acts"], ["pause"])

    def test_timeout_cannot_erase_a_new_message_life_or_profile(self):
        from s90_lanes.affect.test_api import observed, phase
        from s90_lanes.affect.test_pas import profile, withdraw
        from unittest.mock import Mock

        for missing in ("messages", "activities", "profiles"):
            with self.subTest(missing=missing):
                path = self.root / missing
                tool = self.tool_for(path, provision(path, self.actor, self.target, "before"))
                grant = tool.grant(self.actor, self.target, tool.discover()[0], expires_utc=30)
                head = path.with_suffix(".head")
                relay = DraftRelay(head, provision_relay(head, tool, self.actor), tool, self.actor)
                counter = Mock(wraps=len)
                live = RelayedDraftSession(relay, agent="voice", zone="UTC", tokenizer="chars",
                                            count_tokens=counter, budget_tokens=1024)
                prefs = profile(audience="reader")
                first = dict(messages=[self.row], activities=[observed(audience="reader")],
                             profiles=[prefs], now_utc=5400)
                choice = live.begin(**first, ordinal=1)
                review = live.preview(choice, grant, deadline_utc=20)
                live.confirm(review)
                full = dict(messages=[self.row, message("暂停。", id="pause")], now_utc=5400,
                            activities=first["activities"] + [dict(phase("withdrawn", 2), audience="reader")],
                            profiles=[prefs, withdraw(prefs)])
                counter.reset_mock()
                with patch.object(tool, "cancel", side_effect=TimeoutError), self.assertRaises(TimeoutError):
                    live.begin(**full, ordinal=2)
                counter.assert_not_called()
                with self.assertRaises(ContractError):
                    live.execute(review)
                with self.assertRaises(ContractError):
                    live.begin(**{**full, missing: first[missing]}, ordinal=2)
                self.assertEqual(live.begin(**full, ordinal=3)["acts"], ["pause"])
                self.assertIsNone(live.begin(**full, ordinal=4))
                self.assertEqual(tool.inspect(self.actor, self.op).status, "cancelled")

    def test_drain_rejects_return_only_cancel_and_retries_same_ordinal(self):
        from dataclasses import replace
        from s90_lanes.capability.quarantine import RecoveryError

        review = self.approve()
        other = self.peer()
        old = self.tool.inspect(self.actor, self.op)
        fake = replace(old, status="cancelled", settled_utc=10)
        with patch.object(other._drafts, "cancel", return_value=fake), self.assertRaises(RecoveryError):
            other.advance(2)
        with self.assertRaises(ContractError):
            self.live.execute(review)
        with self.assertRaises(ContractError):
            self.peer().advance(3)
        self.assertEqual(self.peer().advance(2).status, "cancelled")

    def test_missing_or_substituted_review_is_not_an_operation_reference(self):
        from dataclasses import replace
        review = self.preview()
        for invalid in (None, {}, replace(review, body="different")):
            with self.subTest(kind=type(invalid).__name__), self.assertRaises(ContractError):
                self.live.confirm(invalid)
        self.live.confirm(review)
        for invalid in (None, {}, replace(review, body="different")):
            with self.subTest(kind=type(invalid).__name__), self.assertRaises(ContractError):
                self.live.execute(invalid)
        self.assertEqual(self.live.execute(review).status, "verified_local")

    def test_cancel_after_claim_prevents_apply_in_the_issuing_process(self):
        review = self.approve()
        apply = self.tool._apply
        def interrupt(owner, preview):
            self.assertEqual(self.tool.inspect(self.actor, self.op).status, "unknown")
            self.assertEqual(self.peer().advance(2).status, "cancelled")
            apply(owner, preview)
        with patch.object(self.tool, "_apply", interrupt):
            self.assertEqual(self.live.execute(review).status, "cancelled")
        self.assertEqual(self.tool.read(self.actor, self.grant), "before")

    def test_cancel_after_write_never_claims_to_have_prevented_it(self):
        review = self.approve()
        with patch.object(self.tool, "reconcile", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            self.live.execute(review)
        self.assertEqual(self.peer().advance(2).status, "unknown")
        with self.assertRaises(ContractError):
            self.live.execute(review)
        self.assertEqual(self.tool.reconcile(self.actor, self.op).verified_version, 2)

    def test_duplicate_foreign_or_missing_relay_never_authorizes_or_retargets(self):
        from s90_lanes.capability.quarantine import RecoveryError

        review = self.approve()
        other_db = self.root / "other.db"
        other = self.tool_for(other_db, provision(other_db, self.actor, self.target))
        for key, tool, owner in (("x"*32, self.tool, self.actor), (self.key, other, self.actor),
                                 (self.key, self.tool, Principal("another", "thread")),
                                 (self.key, self.tool, Principal("reader", "another"))):
            with self.assertRaises(RecoveryError):
                DraftRelay(self.head, key, tool, owner).advance(2)
        for bad in (0, 1, True, 2.0, 3):
            with self.subTest(ordinal=bad), self.assertRaises(ContractError):
                self.peer().advance(bad)
        self.assertEqual(self.tool.inspect(self.actor, self.op).status, "confirmed")
        with self.assertRaises(ContractError):
            provision_relay(self.root / "replacement", self.tool, self.actor)
        self.head.rename(self.root / "missing")
        with self.assertRaises(RecoveryError):
            self.live.execute(review)
        self.assertFalse(self.head.exists())
        self.assertEqual(self.tool.read(self.actor, self.grant), "before")

    def test_failed_readback_retains_drain_without_duplicate_write(self):
        review = self.approve()
        peer = self.peer()
        with patch.object(peer._drafts, "inspect", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            peer.advance(2)
        self.assertEqual(self.tool.inspect(self.actor, self.op).status, "cancelled")
        with self.assertRaises(ContractError):
            self.live.execute(review)
        self.assertEqual(self.peer().advance(2).status, "cancelled")
        self.assertIsNone(self.peer().advance(3))

    def test_rollback_of_draft_alone_does_not_reinstate_a_stale_approval(self):
        review = self.approve()
        old = self.path.read_bytes()
        self.assertEqual(self.peer().advance(2).status, "cancelled")
        self.path.write_bytes(old)
        self.assertEqual(self.tool.inspect(self.actor, self.op).status, "confirmed")
        with self.assertRaises(ContractError):
            self.live.execute(review)
        self.assertEqual(self.tool.read(self.actor, self.grant), "before")

    def test_body_never_published_to_relay_and_next_independent_edit_works(self):
        old = self.approve()
        self.assertNotIn(old.body.encode(), self.head.read_bytes())
        pause = message("暂停一下。", id="pause")
        self.assertEqual(step(self.live, [self.row, pause], ordinal=2)["acts"], ["pause"])
        follow = message("请把本地草稿 note 改为「新正文」", id="different")
        choice = step(self.live, [self.row, pause, follow], ordinal=3)
        self.assertNotEqual(self.op, choice["local_edit"]["operation"])
        new = self.live.preview(choice, self.grant, deadline_utc=20)
        with self.assertRaises(ContractError):
            self.live.confirm(old)
        self.live.confirm(new)
        self.assertEqual(self.live.execute(new).verified_version, 2)
        self.assertEqual(self.tool.inspect(self.actor, self.op).status, "cancelled")
        self.assertEqual(self.peer().advance(4).operation, new.operation)

    def check_withdrawal_on_interrupt(self, interruption):
        review = self.approve()
        withdrawal = dict(scope="thread", speaker="reader", id=self.row["id"], version=2, withdrawn=True)
        replacement = message("请把本地草稿 note 改为「新内容」", id="fresh")
        with patch.object(self.tool, "cancel", side_effect=interruption), self.assertRaises(interruption):
            step(self.live, [self.row, withdrawal], ordinal=2)
        with self.assertRaises(ContractError):
            self.live.execute(review)
        with self.assertRaisesRegex(ContractError, "conversation prefix"):
            step(self.live, [self.row, replacement], ordinal=2)
        self.assertIsNone(step(self.live, [self.row, withdrawal], ordinal=3))
        self.assertEqual(self.tool.inspect(self.actor, self.op).status, "cancelled")

    def test_keyboard_interrupt_keeps_withdrawal(self):
        self.check_withdrawal_on_interrupt(KeyboardInterrupt)

    def test_async_interruption_keeps_withdrawal(self):
        from asyncio import CancelledError
        self.check_withdrawal_on_interrupt(CancelledError)

    def test_drain_interruption_after_claim_does_not_leave_a_writable_reservation(self):
        review = self.approve()
        apply = self.tool._apply

        def break_drain(owner, preview):
            other = self.peer()
            with patch.object(other._drafts, "cancel", side_effect=TimeoutError), self.assertRaises(TimeoutError):
                other.advance(2)
            self.assertEqual(self.tool.inspect(self.actor, self.op).status, "unknown")
            apply(owner, preview)

        with patch.object(self.tool, "_apply", break_drain):
            result = self.live.execute(review)
        self.assertEqual(result.status, "unknown")
        self.assertEqual(self.tool.read(self.actor, self.grant), "before")
        self.assertEqual(self.peer().advance(2).status, "cancelled")
        self.assertEqual(self.tool.reconcile(self.actor, self.op).status, "cancelled")

    def test_write_guard_cannot_be_replaced_or_added_after_confirmation(self):
        from contextlib import nullcontext
        from dataclasses import replace

        self.preview()
        preview = self.live._local._preview
        for candidate in (preview, replace(preview)):
            with self.assertRaisesRegex(ValueError, "unconfirmed draft preview"):
                self.tool._guard_write(candidate, lambda: nullcontext(True))
        other = self.tool.preview(self.actor, self.grant, "different", deadline_utc=20, body="other")
        self.tool.confirm(self.actor, other)
        with self.assertRaisesRegex(ValueError, "unconfirmed draft preview"):
            self.tool._guard_write(other, lambda: nullcontext(False))

    def test_application_guard_holds_the_relay_through_the_write(self):
        from contextlib import closing
        import sqlite3

        review = self.approve()
        write = self.tool._write_revision
        seen = []

        def competing_writer():
            with closing(sqlite3.connect(self.head, timeout=0)) as db:
                with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                    db.execute("BEGIN IMMEDIATE")
            seen.append(self.tool.inspect(self.actor, self.op).status)

        def checked_write(*args):
            competing_writer()
            write(*args)
            competing_writer()

        with patch.object(self.tool, "_write_revision", checked_write):
            self.assertEqual(self.live.execute(review).verified_version, 2)
        self.assertEqual(seen, ["unknown", "unknown"])
        self.assertEqual(self.peer().advance(2).status, "verified_local")
