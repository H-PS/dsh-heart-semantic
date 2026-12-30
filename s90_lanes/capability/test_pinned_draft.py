"""A trusted second store retains the last accepted draft state, never the body."""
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


class PinnedDraftTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "draft.db"
        self.pin = Path(tmp.name) / "keeper.db"
        self.owner = Principal("writer", "local")
        self.target = Target("local", "draft", 1)
        self.generation = provision_pinned(self.path, self.pin, self.owner, self.target, "before")
        self.now = 10
        self.tools = self.reopen()
        self.approval = self.prepare(1, "write")
        self.old = self.path.read_bytes()

    def reopen(self):
        manager = CapabilityManager((DRAFT,))
        manager.install(DRAFT.provider, DRAFT)
        return PinnedDraftRuntime(manager, self.path, self.generation, self.pin, clock=lambda: self.now)

    def prepare(self, version, op, undo=None):
        handle, = self.tools.discover()
        grant = self.tools.grant(self.owner, replace(self.target, version=version), handle, expires_utc=30)
        payload = dict(undo_of=undo) if undo else dict(body="private-body")
        preview = self.tools.preview(self.owner, grant, op, deadline_utc=20, **payload)
        return self.tools.confirm(self.owner, preview)

    def run_write(self):
        return self.tools.execute(self.owner, self.approval)

    def rollback_refused(self):
        self.path.write_bytes(self.old)
        with self.assertRaisesRegex(RecoveryError, "watermark"):
            self.run_write()
        with self.assertRaisesRegex(RecoveryError, "watermark"):
            self.reopen().inspect(self.owner, "write")
        self.assertEqual(self.path.read_bytes(), self.old)

    def test_same_version_cancellation_cannot_be_erased(self):
        self.assertEqual(self.reopen().cancel(self.owner, "write").status, "cancelled")
        self.rollback_refused()

    def test_peer_revocation_survives_restored_confirmation(self):
        self.reopen().revoke(self.owner)
        with self.assertRaises(ValueError):
            self.run_write()
        self.rollback_refused()

    def test_rejected_expiry_advances_both_stores(self):
        self.now = 20
        with self.assertRaisesRegex(ValueError, "expired"):
            self.run_write()
        self.assertEqual(self.reopen().inspect(self.owner, "write").status, "confirmed")
        self.now = 10
        with self.assertRaisesRegex(ValueError, "regression"):
            self.run_write()
        self.rollback_refused()

    def test_prior_verified_revision_cannot_be_reissued(self):
        self.assertEqual(self.run_write().verified_version, 2)
        self.rollback_refused()

    def test_unknown_reservation_cannot_be_replayed_from_confirmed_state(self):
        with patch.object(self.tools, "_apply", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_write()
        self.assertEqual(self.reopen().inspect(self.owner, "write").status, "unknown")
        self.rollback_refused()

    def test_verified_replay_undo_and_private_watermark(self):
        result = self.run_write()
        self.assertEqual(self.run_write(), result)
        self.assertEqual(self.reopen().inspect(self.owner, "write"), result)
        undo = self.prepare(2, "undo", "write")
        self.assertEqual(undo.preview.body, "before")
        self.assertEqual(self.tools.execute(self.owner, undo).verified_version, 3)
        self.assertNotIn(b"private-body", self.pin.read_bytes())
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT operation, body FROM revisions ORDER BY version").fetchall(),
                             [(None, "before"), ("write", "private-body"), ("undo", "before")])

    def test_missing_keeper_is_never_created_by_recovery(self):
        self.pin.unlink()
        with self.assertRaises(RecoveryError):
            self.run_write()
        self.assertFalse(self.pin.exists())
        self.assertEqual(self.path.read_bytes(), self.old)

    def test_no_plain_runtime_fallback_or_implicit_upgrade(self):
        with self.assertRaises(ValueError):
            LocalDraftRuntime(self.tools._manager, self.path, self.generation)
        plain = LocalDraftRuntime(self.tools._manager, self.path, self.generation[-32:])
        with self.assertRaises(RecoveryError):
            plain.inspect(self.owner, "write")
        with self.assertRaises(ValueError):
            PinnedDraftRuntime(self.tools._manager, self.path, self.generation[-32:], self.pin)

    def test_bad_revision_or_operation_on_same_version_refuses_before_read(self):
        for sql in ("UPDATE revisions SET body='changed' WHERE version=1",
                    "UPDATE calls SET expires=31", "UPDATE document SET expires=31"):
            with self.subTest(sql=sql):
                self.path.write_bytes(self.old)
                with closing(sqlite3.connect(self.path)) as db:
                    db.execute(sql)
                    db.commit()
                with self.assertRaisesRegex(RecoveryError, "watermark"):
                    self.reopen().inspect(self.owner, "write")

    def test_dirty_keeper_or_different_generation_cannot_be_used(self):
        other = self.pin.with_name("other")
        provision_pinned(self.path.with_name("another"), other, self.owner, self.target)
        good = self.pin.read_bytes()
        self.pin.write_bytes(other.read_bytes())
        with self.assertRaisesRegex(RecoveryError, "watermark"):
            self.run_write()
        self.pin.write_bytes(good)
        with closing(sqlite3.connect(self.pin)) as db:
            db.execute("CREATE TABLE extra(value TEXT)")
        with self.assertRaisesRegex(RecoveryError, "schema"):
            self.run_write()
        self.assertEqual(self.path.read_bytes(), self.old)

    def test_rollback_when_second_store_cannot_commit(self):
        original = self.pin.read_bytes()
        from . import pinned_draft
        state = pinned_draft._state

        def interrupt(db, doc):
            digest = state(db, doc)
            if db.execute("SELECT status FROM calls").fetchone()[0] == "unknown":
                raise sqlite3.OperationalError("late failure")
            return digest

        with patch.object(pinned_draft, "_state", interrupt):
            with self.assertRaises(RecoveryError):
                self.run_write()
        self.assertEqual(self.path.read_bytes(), self.old)
        self.assertEqual(self.pin.read_bytes(), original)
        self.assertEqual(self.reopen().inspect(self.owner, "write").status, "confirmed")
        self.assertEqual(self.run_write().verified_version, 2)

    def test_completed_but_unsettled_edit_only_reconciles(self):
        with patch.object(self.tools, "reconcile", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_write()
        other = self.reopen()
        self.assertEqual(other.cancel(self.owner, "write").status, "unknown")
        self.assertEqual(other.reconcile(self.owner, "write").verified_version, 2)
        self.assertEqual(self.run_write().verified_version, 2)
        self.rollback_refused()

    def test_parallel_confirmation_replay_leaves_one_revision(self):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            receipts = list(pool.map(lambda _: self.run_write(), range(8)))
        self.assertTrue(all(r.status in ("unknown", "verified_local") for r in receipts))
        self.assertEqual(self.reopen().inspect(self.owner, "write").verified_version, 2)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM revisions").fetchone()[0], 2)
