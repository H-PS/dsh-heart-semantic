"""A lost relay reply cannot turn content, order or a version into proof of an operation."""
from contextlib import closing
from dataclasses import replace
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .api import CapabilityManager
from .local_draft import DRAFT, LocalDraftRuntime
from .pinned_draft import PinnedDraftRuntime, provision_pinned
from .quarantine import RecoveryError
from .runtime import Principal, Target


class TransitionTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "draft.db"
        self.pin = self.path.with_suffix(".latest")
        self.owner = Principal("writer", "room")
        self.base = Target("room", "note", 1)
        self.generation = provision_pinned(self.path, self.pin, self.owner, self.base, "original")
        self.now = 10
        self.live = self.reopen()

    def reopen(self):
        manager = CapabilityManager((DRAFT,))
        manager.install(DRAFT.provider, DRAFT)
        return PinnedDraftRuntime(manager, self.path, self.generation, self.pin, clock=lambda: self.now)

    def prepare(self, operation, version=1, undo=None):
        grant = self.live.grant(self.owner, replace(self.base, version=version),
                                self.live.discover()[0], expires_utc=30)
        payload = dict(undo_of=undo) if undo else dict(body="equal")
        preview = self.live.preview(self.owner, grant, operation, deadline_utc=20, **payload)
        return self.live.confirm(self.owner, preview)

    def interrupt(self, approval, method="reconcile"):
        with patch.object(self.live, method, side_effect=TimeoutError), self.assertRaises(TimeoutError):
            self.live.execute(self.owner, approval)

    def recover(self, version=1):
        from .draft_transition import reconcile_transition
        return reconcile_transition(self.reopen(), self.owner, replace(self.base, version=version),
                                    generation=self.generation)

    def test_committed_edit_unlocks_new_preview_without_dispatch(self):
        self.interrupt(self.prepare("first"))
        with self.assertRaisesRegex(ValueError, "unresolved"):
            self.prepare("next", 2)
        with patch.object(PinnedDraftRuntime, "_apply", side_effect=AssertionError("redispatch")):
            receipt = self.recover()
            self.assertEqual((receipt.operation, receipt.verified_version), ("first", 2))
            self.assertEqual(self.reopen().inspect(self.owner, "first"), receipt)
            self.assertEqual(self.prepare("next", 2).preview.operation, "next")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM revisions").fetchone()[0], 2)

    def test_claim_before_write_stays_unknown_and_allows_original_writer(self):
        approval = self.prepare("active")
        apply = self.live._apply

        def during_claim(owner, preview):
            claim = self.recover()
            self.assertEqual((claim.operation, claim.status, claim.verified_version),
                             ("active", "unknown", None))
            self.assertIsNone(claim.settled_utc)
            apply(owner, preview)

        with patch.object(self.live, "_apply", during_claim):
            written = self.live.execute(self.owner, approval)
        self.assertEqual(written.verified_version, 2)
        self.assertEqual(self.recover(), written)

    def test_cancelled_claim_and_same_body_replacement_are_distinct(self):
        self.interrupt(self.prepare("abandoned"), "_apply")
        cancelled = self.live.cancel(self.owner, "abandoned")
        self.assertIsNone(self.recover())
        self.interrupt(self.prepare("replacement"))
        recovered = self.recover()
        self.assertEqual(recovered.digest, cancelled.digest)
        self.assertEqual(recovered.operation, "replacement")
        self.assertEqual(self.reopen().inspect(self.owner, "abandoned"), cancelled)

    def test_rechecking_old_base_does_not_settle_the_next_edit(self):
        first = self.live.execute(self.owner, self.prepare("first"))
        self.interrupt(self.prepare("later", 2))
        self.assertEqual(self.recover(), first)
        self.assertEqual(self.live.inspect(self.owner, "later").status, "unknown")
        self.assertEqual(self.recover(2).operation, "later")

    def test_undo_survives_second_lost_reply_and_revocation(self):
        self.live.execute(self.owner, self.prepare("change"))
        self.interrupt(self.prepare("undo", 2, "change"))
        self.live.revoke(self.owner)
        self.now = 31
        first = self.recover(2)
        self.now += 1
        self.assertEqual(self.recover(2), first)
        self.assertEqual((first.undo_of, first.verified_version, first.settled_utc), ("change", 3, 31))
        self.assertIsNone(self.recover(3))

    def test_confirmed_is_not_a_claim(self):
        self.assertIsNone(self.recover())
        approval = self.prepare("confirmed")
        self.assertIsNone(self.recover())
        self.assertEqual(self.live.execute(self.owner, approval).verified_version, 2)

    def test_principal_target_and_independent_generation_required(self):
        from .draft_transition import reconcile_transition
        self.interrupt(self.prepare("pending"))
        for reader, target, generation in (
            (replace(self.owner, actor="other"), self.base, self.generation),
            (self.owner, replace(self.base, space="other"), self.generation),
            (self.owner, replace(self.base, name="other"), self.generation),
            (self.owner, replace(self.base, version=3), self.generation),
            (self.owner, self.base, self.generation + "-other"),
        ):
            with self.subTest(reader=reader, target=target), self.assertRaises(ValueError):
                reconcile_transition(self.reopen(), reader, target, generation=generation)
        with self.assertRaises(ValueError):
            reconcile_transition(object.__new__(LocalDraftRuntime), self.owner, self.base,
                                 generation=self.generation)
        self.assertEqual(self.live.inspect(self.owner, "pending").status, "unknown")

    def test_rolled_back_data_or_keeper_never_produces_receipt(self):
        approval = self.prepare("pinned")
        before = self.path.read_bytes(), self.pin.read_bytes()
        self.interrupt(approval)
        for path, old in zip((self.path, self.pin), before, strict=True):
            current = path.read_bytes()
            try:
                path.write_bytes(old)
                with self.assertRaisesRegex(RecoveryError, "watermark"):
                    self.recover()
            finally:
                path.write_bytes(current)
        self.assertEqual(self.recover().operation, "pinned")

    def test_matching_target_in_another_generation_cannot_settle(self):
        from .draft_transition import reconcile_transition
        self.interrupt(self.prepare("pending"))
        other = provision_pinned(self.path.with_suffix(".other"), self.pin.with_suffix(".otherpin"),
                                 self.owner, self.base, "original")
        with self.assertRaises(ValueError):
            reconcile_transition(self.reopen(), self.owner, self.base, generation=other)
        self.assertEqual(self.live.inspect(self.owner, "pending").status, "unknown")

    def test_ambiguous_claims_refuse_even_if_revision_names_one(self):
        self.prepare("peer")
        self.interrupt(self.prepare("actual"))
        # SQLite forbids two unknowns. A contradictory terminal row is distinct.
        with self.live._transaction(self.owner) as (db, _, _):
            db.execute("UPDATE calls SET status='verified_local', claimed=10, settled=10 WHERE operation='peer'")
        with self.assertRaisesRegex(RecoveryError, "ambiguous"):
            self.recover()
        self.assertEqual(self.live.inspect(self.owner, "actual").status, "unknown")

    def test_missing_claim_even_with_effect(self):
        self.interrupt(self.prepare("written"))
        with self.live._transaction(self.owner) as (db, _, _):
            db.execute("UPDATE calls SET claimed=NULL")
        with self.assertRaisesRegex(RecoveryError, "unclaimed"):
            self.recover()
        self.assertEqual(self.live.inspect(self.owner, "written").status, "unknown")

    def test_no_inference_from_version_and_matching_text(self):
        self.prepare("other")
        self.interrupt(self.prepare("actual"))
        with self.live._transaction(self.owner) as (db, _, _):
            db.execute("UPDATE revisions SET operation='other' WHERE version=2")
        with self.assertRaises(RecoveryError):
            self.recover()
        self.assertEqual(self.live.inspect(self.owner, "actual").status, "unknown")

    def test_missing_effect_cannot_unlock_later_calls(self):
        self.interrupt(self.prepare("actual"))
        with self.live._transaction(self.owner) as (db, _, _):
            db.execute("DELETE FROM revisions WHERE version=2")
        with self.assertRaises(RecoveryError):
            self.recover()
        self.assertEqual(self.live.inspect(self.owner, "actual").status, "unknown")

    def test_unclaimed_successor_requires_a_journal_entry(self):
        self.interrupt(self.prepare("actual"))
        with self.live._transaction(self.owner) as (db, _, _):
            db.execute("DELETE FROM calls WHERE operation='actual'")
        with self.assertRaises(RecoveryError):
            self.recover()

    def test_keeper_failure_rolls_back_settlement(self):
        from . import pinned_draft
        self.interrupt(self.prepare("persistent"))
        original = pinned_draft._state

        def fail_commit(db, doc):
            if db.execute("SELECT status FROM calls").fetchone()[0] == "verified_local":
                raise sqlite3.OperationalError("commit interrupted")
            return original(db, doc)

        with patch.object(pinned_draft, "_state", fail_commit), self.assertRaises(RecoveryError):
            self.recover()
        self.assertEqual(self.live.inspect(self.owner, "persistent").status, "unknown")
        self.assertEqual(self.recover().verified_version, 2)

    def test_regressing_host_clock_refuses_even_a_verified_edit(self):
        self.live.execute(self.owner, self.prepare("settled"))
        self.now = 9
        with self.assertRaisesRegex(ValueError, "clock regression"):
            self.recover()

    def test_damaged_body_is_not_verified(self):
        self.interrupt(self.prepare("written"))
        with self.live._transaction(self.owner) as (db, _, _):
            db.execute("UPDATE revisions SET body='different' WHERE version=2")
        with self.assertRaises(RecoveryError):
            self.recover()
        self.assertEqual(self.live.inspect(self.owner, "written").status, "unknown")

    def test_no_success_when_revision_is_ahead_of_document(self):
        self.interrupt(self.prepare("written"))
        with self.live._transaction(self.owner) as (db, _, _):
            db.execute("UPDATE document SET version=1")
        with self.assertRaises(RecoveryError):
            self.recover()

    def test_second_receiver_can_settle_before_writer_acknowledges(self):
        approval = self.prepare("active")
        original = self.live.reconcile
        observed = []

        def after_commit(owner, operation):
            observed.append(self.recover())
            return original(owner, operation)

        with patch.object(self.live, "reconcile", after_commit):
            result = self.live.execute(self.owner, approval)
        self.assertEqual(observed, [result])
        self.assertEqual(result.verified_version, 2)
