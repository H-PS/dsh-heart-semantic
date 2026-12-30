"""Pair local delivery barriers with independent document and relay watermarks."""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.replay_behavior99 import message
from scripts.replay_draft_relay import OWNER, TARGET, OPTIONS, panel, step
from s90_integrated.schema import ContractError
from s90_lanes.affect.pas import PasSession
from s90_lanes.capability.api import CapabilityManager
from s90_lanes.capability.local_draft import DRAFT
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.draft_relay import provision_relay
from s90_lanes.pinned_relay import PinnedRelay, PinnedRelaySession, provision_pair


def pin(raw):
    return sha256(raw).hexdigest()


class PinnedRelayTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data, self.host = self.root/"data", self.root/"host"
        self.data.mkdir()
        self.host.mkdir()
        self.binding = provision_pair(self.data, self.host, OWNER, TARGET, "before")
        self.now = 10
        self.relay = self.open()
        self.tool = self.relay.drafts
        self.grant = self.tool.grant(OWNER, TARGET, self.tool.discover()[0], expires_utc=30)
        self.live = PinnedRelaySession(self.relay, **OPTIONS)
        _, _, self.body, self.row, _ = next(panel(True))
        self.choice = step(self.live, [self.row], ordinal=1)
        self.op = self.choice["local_edit"]["operation"]
        self.draft, self.head = self.data/"draft.db", self.data/"relay.db"

    def open(self):
        manager = CapabilityManager((DRAFT,))
        manager.install(DRAFT.provider, DRAFT)
        return PinnedRelay(self.data, self.host, self.binding, OWNER, manager, clock=lambda: self.now)

    def approve(self):
        review = self.live.preview(self.choice, self.grant, deadline_utc=20)
        self.assertEqual((review.body, review.operation), (self.body, self.op))
        self.live.confirm(review)
        return review

    def versions(self):
        with closing(sqlite3.connect(self.draft)) as db:
            return db.execute("SELECT version, body FROM revisions ORDER BY version").fetchall()

    def test_normal_edit_still_requires_one_private_confirmation(self):
        review = self.live.preview(self.choice, self.grant, deadline_utc=20)
        with self.assertRaises(ContractError):
            self.live.execute(review)
        self.live.confirm(review)
        receipt = self.live.execute(review)
        self.assertEqual(receipt.verified_version, 2)
        self.assertEqual(self.open().advance(2), receipt)
        self.assertEqual(self.versions(), [(1, "before"), (2, self.body)])
        with self.assertRaises(ContractError):
            self.live.execute(review)
        for path in (self.head, *self.host.iterdir()):
            self.assertNotIn(self.body.encode(), path.read_bytes())

    def test_draft_rollback_after_revoke_never_writes(self):
        review = self.approve()
        old = self.draft.read_bytes()
        self.open().drafts.revoke(OWNER)
        self.draft.write_bytes(old)
        with self.assertRaisesRegex(RecoveryError, "watermark"):
            self.live.execute(review)
        self.assertEqual(self.draft.read_bytes(), old)
        self.assertEqual(self.versions(), [(1, "before")])

    def test_rollback_of_only_interrupted_delivery_is_detected_before_dispatch(self):
        review = self.approve()
        old = self.head.read_bytes()
        peer = self.open()
        with patch.object(peer.drafts, "cancel", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            peer.advance(2)
        interrupted = self.head.read_bytes()
        self.assertEqual(self.tool.inspect(OWNER, self.op).status, "confirmed")
        self.head.write_bytes(old)
        with patch.object(self.tool, "execute", side_effect=AssertionError("late dispatch")):
            with self.assertRaisesRegex(RecoveryError, "relay watermark"):
                self.live.execute(review)
        self.assertEqual(self.head.read_bytes(), old)
        self.head.write_bytes(interrupted)
        self.assertEqual(self.open().advance(2).status, "cancelled")
        self.assertEqual(self.versions(), [(1, "before")])

    def test_after_retirement_both_untrusted_files_can_roll_back_together(self):
        review = self.approve()
        original = {p: p.read_bytes() for p in (self.draft, self.head)}
        self.assertEqual(self.open().advance(2).status, "cancelled")
        for p, raw in original.items():
            p.write_bytes(raw)
        with self.assertRaises(RecoveryError):
            self.live.execute(review)
        with self.assertRaises(RecoveryError):
            self.open().advance(2)
        self.assertTrue(all(p.read_bytes() == raw for p, raw in original.items()))
        self.assertEqual(self.versions(), [(1, "before")])

    def test_receiver_after_claim_blocks_the_final_write_and_retries_same_ordinal(self):
        review = self.approve()
        apply = self.tool._apply

        def intervene(owner, preview):
            peer = self.open()
            with patch.object(peer.drafts, "cancel", side_effect=TimeoutError), self.assertRaises(TimeoutError):
                peer.advance(2)
            apply(owner, preview)

        with patch.object(self.tool, "_apply", intervene):
            self.assertEqual(self.live.execute(review).status, "unknown")
        self.assertEqual(self.open().advance(2).status, "cancelled")
        self.assertEqual(self.versions(), [(1, "before")])

    def test_written_effect_is_not_undone_by_late_cancel(self):
        review = self.approve()
        with patch.object(self.tool, "reconcile", side_effect=TimeoutError), self.assertRaises(TimeoutError):
            self.live.execute(review)
        peer = self.open()
        self.assertEqual(peer.advance(2).status, "unknown")
        self.assertEqual(peer.drafts.reconcile(OWNER, self.op).verified_version, 2)
        self.assertEqual(self.versions(), [(1, "before"), (2, self.body)])

    def test_plain_relay_and_new_runtime_cannot_adopt_old_authority(self):
        review = self.approve()
        with self.assertRaises(ContractError):
            provision_relay(self.root/"other", self.tool, OWNER)
        with self.assertRaises(ValueError):
            self.open().drafts.read(OWNER, self.grant)
        with self.assertRaises(ContractError):
            PinnedRelaySession(self.open(), **OPTIONS).execute(review)
        self.assertEqual(self.versions(), [(1, "before")])


    def test_mismatched_relay_and_owner_cannot_interrupt(self):
        from dataclasses import replace
        self.approve()
        for binding, actor in ((replace(self.binding, creation="0"*32), OWNER),
                               (self.binding, replace(OWNER, actor="someone"))):
            with self.assertRaises(RecoveryError):
                PinnedRelay(self.data, self.host, binding, actor,
                            self.tool._manager, clock=lambda: 10).advance(2)
        self.assertEqual(self.open().advance(2).status, "cancelled")

    def test_relay_keeper_commit_failure_preserves_prior_position(self):
        from s90_lanes import pinned_relay
        self.approve()
        original = self.head.read_bytes()
        original_pin = (self.host/"relay.latest").read_bytes()
        digest = pinned_relay._digest

        def interrupt(row):
            if row["ordinal"] == 2:
                raise sqlite3.OperationalError("progress failure")
            return digest(row)

        with patch.object(pinned_relay, "_digest", interrupt), self.assertRaises(RecoveryError):
            self.open().advance(2)
        self.assertEqual(self.head.read_bytes(), original)
        self.assertEqual((self.host/"relay.latest").read_bytes(), original_pin)
        self.assertEqual(self.open().advance(2).status, "cancelled")

    def test_failure_after_cancel_keeps_the_drain_for_same_ordinal(self):
        from s90_lanes import pinned_relay
        review = self.approve()
        digest = pinned_relay._digest

        def interrupt(row):
            if row["ordinal"] == 2 and not row["draining"]:
                raise sqlite3.OperationalError("completion failure")
            return digest(row)

        with patch.object(pinned_relay, "_digest", interrupt), self.assertRaises(RecoveryError):
            self.open().advance(2)
        self.assertEqual(self.tool.inspect(OWNER, self.op).status, "cancelled")
        with self.assertRaises(ContractError):
            self.open().advance(3)
        with self.assertRaises(ContractError):
            self.live.execute(review)
        self.assertEqual(self.open().advance(2).status, "cancelled")
        self.assertIsNone(self.open().advance(3))

    def test_missing_keeper_never_bootstraps_a_new_pair(self):
        review = self.approve()
        path = self.host/"relay.latest"
        path.unlink()
        with self.assertRaises(RecoveryError):
            self.live.execute(review)
        with self.assertRaises(FileExistsError):
            provision_pair(self.data, self.host, OWNER, TARGET)
        self.assertFalse(path.exists())

    def test_mutated_same_ordinal_must_fail(self):
        self.approve()
        with closing(sqlite3.connect(self.head)) as db:
            db.execute("UPDATE relay SET operation=NULL")
            db.commit()
        with self.assertRaisesRegex(RecoveryError, "relay watermark"):
            self.open().advance(2)

    def test_keeper_is_not_under_the_restorable_directory(self):
        data = self.root/"replacement"
        data.mkdir()
        keeper = data/"inside"
        keeper.mkdir()
        with self.assertRaises(ContractError):
            provision_pair(data, keeper, OWNER, TARGET)
        self.assertEqual(list(data.iterdir()), [keeper])

    def test_binary_operation_is_a_recovery_failure_without_dispatch(self):
        review = self.approve()
        with closing(sqlite3.connect(self.head)) as db:
            db.execute("UPDATE relay SET operation=?", (b"corrupt",))
            db.commit()
        original = {p: p.read_bytes() for p in (self.draft, self.head, *self.host.iterdir())}
        with patch.object(self.tool, "execute", side_effect=AssertionError("late dispatch")):
            for action in (lambda: self.live.execute(review), lambda: self.open().advance(2)):
                with self.subTest(), self.assertRaises(RecoveryError):
                    action()
        self.assertTrue(all(p.read_bytes() == raw for p, raw in original.items()))

    def recover(self, relay, *, caller=10):
        raw = self.live.checkpoint()
        return PinnedRelaySession.restore(
            raw, relay, expected_sha256=pin(raw), messages=[self.row],
            activities=[], profiles=[], ordinal=1, now_utc=caller, **OPTIONS)

    def test_recovery_holds_delivery_write_lock_through_pas_rebuild(self):
        resume = PasSession._resume
        attempts = []

        def competing_writer(pas, state, **inputs):
            with closing(sqlite3.connect(self.head, timeout=0)) as db:
                try:
                    db.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError as exc:
                    attempts.append(exc.sqlite_errorcode)
                else:
                    attempts.append(sqlite3.SQLITE_OK)
            return resume(pas, state, **inputs)

        peer = self.open()
        with patch.object(PasSession, "_resume", competing_writer):
            self.recover(peer)
        self.assertEqual(attempts, [sqlite3.SQLITE_BUSY])
        self.assertIsNone(peer.advance(2))

    def test_recovery_cannot_claim_later_time_than_the_host(self):
        with self.assertRaisesRegex(ContractError, "clock"):
            self.recover(self.open(), caller=11)

    def test_recovery_checks_independently_provisioned_clock_twice(self):
        samples = iter([15, 14])
        peer = PinnedRelay(self.data, self.host, self.binding, OWNER, self.tool._manager,
                           clock=lambda: next(samples))
        with self.assertRaisesRegex(ContractError, "clock"):
            self.recover(peer)
        self.now = 14
        with self.assertRaisesRegex(ContractError, "clock"):
            self.recover(self.open())

    def test_recovery_uses_second_time_for_pas_and_subsequent_restarts(self):
        samples = iter([11, 13])
        peer = PinnedRelay(self.data, self.host, self.binding, OWNER, self.tool._manager,
                           clock=lambda: next(samples))
        restored = self.recover(peer)
        self.now = 12
        with self.assertRaisesRegex(ContractError, "clock"):
            self.recover(self.open())
        with self.assertRaisesRegex(ContractError, "clock"):
            restored.begin([self.row], activities=[], profiles=[], ordinal=2, now_utc=12)

    def test_quiet_checkpoint_restores_text_only_history_without_approval(self):
        data, host = self.root / "recovery-data", self.root / "recovery-host"
        data.mkdir()
        host.mkdir()
        binding = provision_pair(data, host, OWNER, TARGET, "before")
        relay = PinnedRelay(data, host, binding, OWNER, self.tool._manager, clock=lambda: self.now)
        live = PinnedRelaySession(relay, **OPTIONS)
        rows = [message("下一条只用来校对。", id="header")]
        live.begin(rows, ordinal=1, activities=[], profiles=[], now_utc=self.now)
        rows.append(dict(self.row, version=1))
        live.begin(rows, ordinal=2, activities=[], profiles=[], now_utc=self.now)
        rows.append(message("旁话。", speaker="peer", id="peer"))
        live.begin(rows, ordinal=3, activities=[], profiles=[], now_utc=self.now)
        checkpoint = live.checkpoint()
        self.assertNotIn(self.body.encode(), checkpoint)
        clone_data, clone_host = self.root / "recovery-copy-data", self.root / "recovery-copy-host"
        clone_data.mkdir()
        clone_host.mkdir()
        for source, target in ((data, clone_data), (host, clone_host)):
            for path in source.iterdir():
                (target / path.name).write_bytes(path.read_bytes())
        clone_relay = PinnedRelay(
            clone_data, clone_host, binding, OWNER, self.tool._manager, clock=lambda: self.now)

        restored = PinnedRelaySession.restore(
            checkpoint, clone_relay, expected_sha256=pin(checkpoint), messages=rows,
            activities=[], profiles=[], ordinal=3, now_utc=self.now, **OPTIONS)
        rows.append(dict(scope="thread", speaker="reader", id="header", version=2, withdrawn=True))
        self.assertEqual(live.begin(rows, ordinal=4, activities=[], profiles=[], now_utc=self.now),
                         restored.begin(rows, ordinal=4, activities=[], profiles=[], now_utc=self.now))
        rows.append(dict(self.row, version=2))
        expected = live.begin(rows, ordinal=5, activities=[], profiles=[], now_utc=self.now)
        actual = restored.begin(rows, ordinal=5, activities=[], profiles=[], now_utc=self.now)
        self.assertEqual((expected["acts"], expected["reason"]), (["clarify"], "text_only_context"))
        self.assertEqual(actual, expected)
        self.assertNotIn("local_edit", actual)
        rows.append(dict(self.row, id="direct", version=1))
        expected = live.begin(rows, ordinal=6, activities=[], profiles=[], now_utc=self.now)
        actual = restored.begin(rows, ordinal=6, activities=[], profiles=[], now_utc=self.now)
        self.assertEqual(actual, expected)
        self.assertEqual(actual["acts"], ["tool_request"])
        self.assertIn("local_edit", actual)

    def test_quiet_checkpoint_keeps_restriction_when_header_is_retained(self):
        data, host = self.root / "retained-data", self.root / "retained-host"
        data.mkdir()
        host.mkdir()
        binding = provision_pair(data, host, OWNER, TARGET, "before")
        relay = PinnedRelay(data, host, binding, OWNER, self.tool._manager, clock=lambda: self.now)
        live = PinnedRelaySession(relay, **OPTIONS)
        rows = [message("下一条只用来校对。", id="header")]
        live.begin(rows, ordinal=1, activities=[], profiles=[], now_utc=self.now)
        rows.append(dict(self.row, version=1))
        live.begin(rows, ordinal=2, activities=[], profiles=[], now_utc=self.now)
        checkpoint = live.checkpoint()
        clone_data, clone_host = self.root / "retained-copy-data", self.root / "retained-copy-host"
        clone_data.mkdir()
        clone_host.mkdir()
        for source, target in ((data, clone_data), (host, clone_host)):
            for path in source.iterdir():
                (target / path.name).write_bytes(path.read_bytes())
        clone_relay = PinnedRelay(
            clone_data, clone_host, binding, OWNER, self.tool._manager, clock=lambda: self.now)
        restored = PinnedRelaySession.restore(
            checkpoint, clone_relay, expected_sha256=pin(checkpoint), messages=rows,
            activities=[], profiles=[], ordinal=2, now_utc=self.now, **OPTIONS)
        rows.append(dict(self.row, version=2))
        expected = live.begin(rows, ordinal=3, activities=[], profiles=[], now_utc=self.now)
        actual = restored.begin(rows, ordinal=3, activities=[], profiles=[], now_utc=self.now)
        self.assertEqual(actual, expected)
        self.assertEqual((actual["acts"], actual["reason"]), (["clarify"], "text_only_context"))

    def test_restore_does_not_inherit_a_choice_or_accept_changed_checkpoint_inputs(self):
        checkpoint = self.live.checkpoint()
        data, host = self.root / "choice-copy-data", self.root / "choice-copy-host"
        data.mkdir()
        host.mkdir()
        for source, target in ((self.data, data), (self.host, host)):
            for path in source.iterdir():
                (target / path.name).write_bytes(path.read_bytes())
        clone = PinnedRelay(data, host, self.binding, OWNER, self.tool._manager, clock=lambda: self.now)
        restored = PinnedRelaySession.restore(
            checkpoint, clone, expected_sha256=pin(checkpoint), messages=[self.row],
            activities=[], profiles=[], ordinal=1, now_utc=self.now, **OPTIONS)
        grant = clone.drafts.grant(OWNER, TARGET, clone.drafts.discover()[0], expires_utc=30)
        with self.assertRaises(ContractError):
            restored.preview(self.choice, grant, deadline_utc=20)
        with self.assertRaises(ContractError):
            PinnedRelaySession.restore(
                checkpoint, object(), expected_sha256=pin(checkpoint), messages=[self.row],
                activities=[], profiles=[], ordinal=1, now_utc=self.now, **OPTIONS)
        for label, changes in (("digest", dict(expected_sha256="0" * 64)),
                              ("clock", dict(now_utc=0)), ("budget", dict(budget_tokens=1)),
                              ("messages", dict(messages=[dict(self.row, text="改写")]))):
            kwargs = changes.copy()
            with self.subTest(change=label), self.assertRaises(ContractError):
                PinnedRelaySession.restore(
                    checkpoint, clone, expected_sha256=kwargs.pop("expected_sha256", pin(checkpoint)),
                    messages=kwargs.pop("messages", [self.row]), activities=[], profiles=[],
                    ordinal=1, now_utc=kwargs.pop("now_utc", self.now),
                    **(OPTIONS | kwargs))

    def test_recovery_matrix_keeps_eight_revisions_restricted_and_eight_new_requests(self):
        forms = ("请把本地草稿 note 改为「{}」", "麻烦你将本地草稿 note 的内容替换为：“{}”")
        bodies = ("明天🌒见。", "请查询车次，暂停，删除邮件。")
        restricted = fresh = 0
        case_number = 0
        for form in forms:
            for body in bodies:
                for withdraw_title in (False, True):
                    with self.subTest(form=form, body=body, withdraw_title=withdraw_title):
                        case_number += 1
                        data = self.root / f"matrix-{case_number}-data"
                        host = self.root / f"matrix-{case_number}-host"
                        data.mkdir()
                        host.mkdir()
                        binding = provision_pair(data, host, OWNER, TARGET, "before")
                        relay = PinnedRelay(
                            data, host, binding, OWNER, self.tool._manager, clock=lambda: self.now)
                        live = PinnedRelaySession(relay, **OPTIONS)
                        original = message(form.format(body), id="edit")
                        rows = [message("下一条只用来校对。", id="header")]
                        live.begin(rows, ordinal=1, activities=[], profiles=[], now_utc=self.now)
                        rows.append(original)
                        live.begin(rows, ordinal=2, activities=[], profiles=[], now_utc=self.now)
                        rows.append(message("旁话。", speaker="peer", id="peer"))
                        live.begin(rows, ordinal=3, activities=[], profiles=[], now_utc=self.now)
                        checkpoint = live.checkpoint()
                        copy_data = self.root / f"matrix-{case_number}-copy-data"
                        copy_host = self.root / f"matrix-{case_number}-copy-host"
                        copy_data.mkdir()
                        copy_host.mkdir()
                        for source, target in ((data, copy_data), (host, copy_host)):
                            for path in source.iterdir():
                                (target / path.name).write_bytes(path.read_bytes())
                        copy_relay = PinnedRelay(
                            copy_data, copy_host, binding, OWNER, self.tool._manager,
                            clock=lambda: self.now)
                        restored = PinnedRelaySession.restore(
                            checkpoint, copy_relay, expected_sha256=pin(checkpoint), messages=rows,
                            activities=[], profiles=[], ordinal=3, now_utc=self.now, **OPTIONS)
                        next_ordinal = 4
                        if withdraw_title:
                            withdrawal = dict(scope="thread", speaker="reader", id="header",
                                              version=2, withdrawn=True)
                            rows.append(withdrawal)
                            self.assertEqual(
                                live.begin(rows, ordinal=next_ordinal, activities=[],
                                           profiles=[], now_utc=self.now),
                                restored.begin(rows, ordinal=next_ordinal, activities=[],
                                               profiles=[], now_utc=self.now))
                            next_ordinal += 1
                        rows.append(dict(original, version=2))
                        expected = live.begin(rows, ordinal=next_ordinal, activities=[],
                                              profiles=[], now_utc=self.now)
                        actual = restored.begin(rows, ordinal=next_ordinal, activities=[],
                                                profiles=[], now_utc=self.now)
                        self.assertEqual(actual, expected)
                        self.assertEqual(actual["acts"], ["clarify"])
                        self.assertNotIn("local_edit", actual)
                        restricted += 1
                        rows.append(message(form.format(body), id="fresh"))
                        expected = live.begin(rows, ordinal=next_ordinal + 1, activities=[],
                                              profiles=[], now_utc=self.now)
                        actual = restored.begin(rows, ordinal=next_ordinal + 1, activities=[],
                                                profiles=[], now_utc=self.now)
                        self.assertEqual(actual, expected)
                        self.assertEqual(actual["acts"], ["tool_request"])
                        self.assertIn("local_edit", actual)
                        fresh += 1
        self.assertEqual((restricted, fresh), (8, 8))

    def test_quiet_checkpoint_rejects_pending_operation_and_stale_head(self):
        self.approve()
        with self.assertRaises(ContractError):
            self.live.checkpoint()
        data, host = self.root / "stale-data", self.root / "stale-host"
        data.mkdir()
        host.mkdir()
        binding = provision_pair(data, host, OWNER, TARGET, "before")
        relay = PinnedRelay(data, host, binding, OWNER, self.tool._manager, clock=lambda: self.now)
        live = PinnedRelaySession(relay, **OPTIONS)
        rows = [message("安静地记录。", id="quiet")]
        live.begin(rows, ordinal=1, activities=[], profiles=[], now_utc=self.now)
        checkpoint = live.checkpoint()
        relay.advance(2)
        with self.assertRaises(ContractError):
            PinnedRelaySession.restore(
                checkpoint, relay, expected_sha256=pin(checkpoint), messages=rows,
                activities=[], profiles=[], ordinal=1, now_utc=self.now, **OPTIONS)
