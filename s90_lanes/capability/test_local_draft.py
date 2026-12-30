"""Local, reversible edits only. Identity and UTC come from a synthetic host."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .api import CapabilityManager
from .local_draft import DRAFT, DraftConfirmation, LocalDraftRuntime, provision
from .quarantine import RecoveryError
from .runtime import Principal, Target, ToolRuntime


class LocalDraftTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "草稿 #1.db"
        self.owner = Principal("actor", "private")
        self.target = Target("private", "note", 1)
        self.generation = provision(self.path, self.owner, self.target, "初始")
        self.manager = CapabilityManager((DRAFT,))
        self.now = 10
        self.tools = self.reopen()
        self.assertEqual(self.tools.discover(), ())
        self.handle, = self.manager.install(DRAFT.provider, DRAFT)
        self.assertEqual(self.tools.discover(), (self.handle,))
        self.grant = self.authorize(1)

    def reopen(self):
        return LocalDraftRuntime(self.manager, self.path, self.generation, clock=lambda: self.now)

    def authorize(self, version):
        return self.tools.grant(self.owner, replace(self.target, version=version),
                                self.handle, expires_utc=30)

    def preview(self, operation="write", body="本地🎈"):
        return self.tools.preview(self.owner, self.grant, operation, deadline_utc=20, body=body)

    def confirm(self, op="write"):
        return self.tools.confirm(self.owner, self.preview(op))

    def versions(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute("SELECT version,operation FROM revisions ORDER BY version").fetchall()

    def test_inherited_runtime_cannot_open_draft_or_change_watermark(self):
        approval = self.confirm()
        self.now = 40
        with patch("os.getpid", return_value=-1), patch("sqlite3.connect") as connect:
            for action in (lambda: self.tools.execute(self.owner, approval),
                           lambda: self.tools.inspect(self.owner, "write"),
                           lambda: self.reopen().revoke(self.owner)):
                with self.subTest(action=action), self.assertRaisesRegex(ValueError, "process"):
                    action()
            connect.assert_not_called()
        self.now = 10
        self.assertEqual(self.tools.execute(self.owner, approval).status, "verified_local")

    def test_fork_cannot_commit_parent_confirmation(self):
        approval = self.confirm()
        if hasattr(os, "fork"):
            child = os.fork()
            if child == 0:
                try:
                    try:
                        self.tools.execute(self.owner, approval)
                    except ValueError:
                        pass
                    else:
                        os._exit(20)
                    fresh = LocalDraftRuntime(CapabilityManager((DRAFT,)), self.path, self.generation, clock=lambda: 10)
                    if fresh.inspect(self.owner, "write").status != "confirmed":
                        os._exit(21)
                    try:
                        fresh.execute(self.owner, approval)
                    except ValueError:
                        os._exit(0)
                    os._exit(22)
                except BaseException:
                    os._exit(23)
            self.assertEqual(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), 0)
        else:
            with patch("os.getpid", return_value=-1), self.assertRaises(ValueError):
                self.tools.execute(self.owner, approval)
        self.assertEqual(self.versions(), [(1, None)])
        result = self.tools.execute(self.owner, approval)
        self.assertEqual(self.tools.execute(self.owner, approval), result)
        self.assertEqual(self.versions(), [(1, None), (2, "write")])

    def test_readback_consent_and_monotone_undo(self):
        ticket = self.preview()
        self.assertIs(ticket, self.preview())
        self.assertEqual(self.tools.read(self.owner, self.grant), "初始")
        self.assertEqual(self.tools.inspect(self.owner, "write").status, "preview")
        with self.assertRaises(ValueError):
            self.preview(body="changed")
        with self.assertRaises(ValueError):
            self.tools.confirm(self.owner, replace(ticket))
        self.now = 11
        approval = self.confirm()
        self.assertIs(self.confirm(), approval)
        for forged in (ticket, None, DraftConfirmation(ticket), replace(approval)):
            with self.assertRaises(ValueError):
                self.tools.execute(self.owner, forged)
        self.assertEqual(self.versions(), [(1, None)])
        self.now = 12
        result = self.tools.execute(self.owner, approval)
        self.assertEqual((result.status, result.verified_version), ("verified_local", 2))
        self.assertEqual((result.previewed_utc, result.confirmed_utc, result.claimed_utc,
                          result.settled_utc), (10, 11, 12, 12))
        self.assertNotIn(ticket.body, repr((result, ticket, approval)))
        self.assertEqual(self.tools.execute(self.owner, approval), result)
        self.assertEqual(self.tools.cancel(self.owner, "write"), result)
        with self.assertRaises(ValueError):
            self.tools.read(self.owner, self.grant)
        grant = self.authorize(2)
        self.assertEqual(self.tools.read(self.owner, grant), ticket.body)
        undo = self.tools.preview(self.owner, grant, "undo", deadline_utc=19, undo_of="write")
        self.assertEqual(undo.body, "初始")
        self.assertEqual(self.tools.read(self.owner, grant), ticket.body)
        restored = self.tools.execute(self.owner, self.tools.confirm(self.owner, undo))
        self.assertEqual((restored.verified_version, restored.undo_of), (3, "write"))
        grant = self.authorize(3)
        self.assertEqual(self.tools.read(self.owner, grant), "初始")
        with self.assertRaises(ValueError):
            self.tools.preview(self.owner, grant, "again", deadline_utc=19, undo_of="write")
        self.assertEqual(self.reopen().reconcile(self.owner, "write"), result)

    def test_foreign_principal_scope_forged_capability_and_simulator_grant(self):
        ticket = self.preview()
        approval = self.confirm()
        for bad in (None, replace(self.owner, actor="other"), replace(self.owner, space="other")):
            for action, obj in ((self.tools.confirm, ticket), (self.tools.execute, approval),
                                (self.tools.inspect, "write"), (self.tools.cancel, "write"),
                                (self.tools.reconcile, "write"), (self.tools.read, self.grant)):
                with self.assertRaises(ValueError):
                    action(bad, obj)
            with self.assertRaises(ValueError):
                self.tools.revoke(bad)
        simulator = ToolRuntime(self.manager)
        simulator.publish(self.target)
        mock_grant = simulator.grant(self.owner, self.target, (self.handle,))
        for bad in (mock_grant, None, replace(self.grant)):
            with self.assertRaises(ValueError):
                self.tools.preview(self.owner, bad, "wrong", deadline_utc=15, body="other")
        with self.assertRaises(ValueError):
            self.tools.grant(self.owner, self.target, replace(self.handle), expires_utc=17)
        for key, value in (("version", 2), ("space", "public"), ("name", "other")):
            with self.assertRaises(ValueError):
                self.tools.grant(self.owner, replace(self.target, **{key: value}),
                                 self.handle, expires_utc=15)
        self.assertEqual(self.versions(), [(1, None)])

    def test_expired_consent_pins_clock_even_on_error(self):
        approval = self.confirm()
        self.now = 20
        with self.assertRaisesRegex(ValueError, "expired"):
            self.tools.execute(self.owner, approval)
        self.now = 19
        with self.assertRaisesRegex(ValueError, "clock regression"):
            self.reopen().inspect(self.owner, "write")
        with self.assertRaisesRegex(ValueError, "clock regression"):
            self.tools.execute(self.owner, approval)
        self.now = 30
        with self.assertRaisesRegex(ValueError, "permission"):
            self.tools.read(self.owner, self.grant)
        self.assertEqual(self.versions(), [(1, None)])

    def test_inputs_and_deadlines_are_strict(self):
        for body in (True, 1, None, b"x", "a"*4097, "\ud800"):
            with self.assertRaises(ValueError):
                self.preview(body=body)
        for deadline in (True, 10, 31, 11.0, None):
            with self.assertRaises(ValueError):
                self.tools.preview(self.owner, self.grant, "bad", body="x", deadline_utc=deadline)
        for op in ("", "x"*49, 1, "a.b"):
            with self.assertRaises(ValueError):
                self.preview(op)
        self.assertEqual(self.preview(body="").body, "")

    def test_restart_retains_cancel_and_success_without_authority(self):
        first = self.confirm()
        second = self.confirm("next")
        other = self.reopen()
        with self.assertRaises(ValueError):
            other.execute(self.owner, first)
        with self.assertRaises(ValueError):
            other.read(self.owner, self.grant)
        for op in ("write", "next"):
            self.assertEqual(other.inspect(self.owner, op).status, "confirmed")
        cancelled = other.cancel(self.owner, "write")
        self.assertEqual(cancelled.status, "cancelled")
        self.assertEqual(self.tools.execute(self.owner, first), cancelled)
        result = self.tools.execute(self.owner, second)
        self.tools = self.reopen()
        self.assertEqual(self.tools.inspect(self.owner, "next"), result)
        self.grant = self.authorize(2)
        for op in ("write", "next"):
            for body in ("本地🎈", "other"):
                with self.assertRaisesRegex(ValueError, "conflict"):
                    self.preview(op, body)
        self.assertEqual(self.versions(), [(1, None), (2, "next")])

    def test_revocation_reinstall_and_competing_edit_invalidate_prior_confirmation(self):
        approval = self.confirm("old")
        self.reopen().revoke(self.owner)
        with self.assertRaisesRegex(ValueError, "permission"):
            self.tools.execute(self.owner, approval)
        self.grant = self.authorize(1)
        before = self.confirm("before")
        self.manager.uninstall(self.handle)
        self.handle, = self.manager.install(DRAFT.provider, DRAFT)
        with self.assertRaisesRegex(ValueError, "permission"):
            self.tools.execute(self.owner, before)
        self.grant = self.authorize(1)
        current, stale = self.confirm(), self.confirm("other")
        self.tools.execute(self.owner, current)
        with self.assertRaisesRegex(ValueError, "permission"):
            self.tools.execute(self.owner, stale)
        self.assertEqual(self.versions(), [(1, None), (2, "write")])

    def test_concurrent_redelivery_makes_one_attempt(self):
        approval = self.confirm()
        with patch.object(self.tools, "_apply", wraps=self.tools._apply) as action:
            with ThreadPoolExecutor(8) as pool:
                results = list(pool.map(lambda _: self.tools.execute(self.owner, approval), range(24)))
            self.assertEqual(action.call_count, 1)
        self.assertTrue(all(r.status in ("unknown", "verified_local") for r in results))
        self.assertIn("verified_local", {r.status for r in results})
        self.assertEqual(self.versions(), [(1, None), (2, "write")])

    def test_cancel_wins_before_reserved_write_and_cannot_erase_it_after(self):
        approval = self.confirm()
        apply = self.tools._apply
        other = self.reopen()

        def cancel_then_apply(owner, preview):
            self.assertEqual(other.cancel(owner, preview.operation).status, "cancelled")
            apply(owner, preview)

        with patch.object(self.tools, "_apply", cancel_then_apply):
            self.assertEqual(self.tools.execute(self.owner, approval).status, "cancelled")
        self.assertEqual(self.versions(), [(1, None)])
        second = self.confirm("second")
        with patch.object(self.tools, "reconcile", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                self.tools.execute(self.owner, second)
        self.assertEqual(other.cancel(self.owner, "second").status, "unknown")
        self.assertEqual(self.tools.execute(self.owner, second).status, "unknown")
        other.revoke(self.owner)
        self.assertEqual(other.reconcile(self.owner, "second").verified_version, 2)
        self.assertEqual(self.versions(), [(1, None), (2, "second")])

    def test_unknown_blocks_preconfirmed_and_reauthorized_requests_until_fenced(self):
        pending, second = self.confirm(), self.confirm("second")
        with patch.object(self.tools, "_apply", side_effect=TimeoutError) as apply:
            with self.assertRaises(TimeoutError):
                self.tools.execute(self.owner, pending)
            with self.assertRaisesRegex(ValueError, "unresolved"):
                self.tools.execute(self.owner, second)
            self.assertEqual(self.tools.execute(self.owner, pending).status, "unknown")
            self.assertEqual(apply.call_count, 1)
        self.tools = self.reopen()
        self.grant = self.authorize(1)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            self.preview("third")
        self.assertEqual(self.tools.reconcile(self.owner, "write").status, "unknown")
        self.assertEqual(self.tools.cancel(self.owner, "write").status, "cancelled")
        self.assertEqual(self.versions(), [(1, None)])
        self.assertEqual(self.tools.execute(self.owner, self.confirm("third")).verified_version, 2)

    def test_grant_withdrawal_or_expiry_between_claim_and_write(self):
        apply = self.tools._apply
        for op in ("revoke", "expiry"):
            self.grant = self.authorize(1)
            approval = self.confirm(op)

            def intervene(owner, preview):
                if op == "revoke":
                    self.reopen().revoke(owner)
                else:
                    self.now = 20
                apply(owner, preview)

            with patch.object(self.tools, "_apply", intervene), self.assertRaises(ValueError):
                self.tools.execute(self.owner, approval)
            self.assertEqual(self.tools.reconcile(self.owner, op).status, "unknown")
            self.assertEqual(self.tools.cancel(self.owner, op).status, "cancelled")
        self.assertEqual(self.versions(), [(1, None)])

    def test_version_alone_and_matching_text_are_not_proof(self):
        approval = self.confirm()
        with patch.object(self.tools, "reconcile", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                self.tools.execute(self.owner, approval)
        for op, body in (("foreign", "本地🎈"), ("write", "changed")):
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute("UPDATE revisions SET operation=?, body=? WHERE version=2", (op, body))
            self.assertEqual(self.reopen().reconcile(self.owner, "write").status, "unknown")
            self.assertEqual(self.tools.cancel(self.owner, "write").status, "unknown")
            self.assertEqual(self.tools.execute(self.owner, approval).status, "unknown")

    def test_inconsistent_verified_effect_cannot_be_read_or_undone(self):
        self.tools.execute(self.owner, self.confirm())
        self.grant = self.authorize(2)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM revisions WHERE version=2")
        for check in (lambda: self.tools.inspect(self.owner, "write"),
                      lambda: self.tools.read(self.owner, self.grant),
                      lambda: self.preview("replacement")):
            with self.assertRaises(RecoveryError):
                check()

    def test_missing_wrong_generation_and_unexpected_schema_do_not_recreate(self):
        approval = self.confirm()
        wrong = LocalDraftRuntime(self.manager, self.path, "0"*32, clock=lambda: self.now)
        with self.assertRaises(RecoveryError):
            wrong.inspect(self.owner, "write")
        with self.assertRaises(FileExistsError):
            provision(self.path, self.owner, self.target)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE extra(value)")
        with self.assertRaises(RecoveryError):
            self.tools.execute(self.owner, approval)
        self.path.unlink()
        with self.assertRaises(RecoveryError):
            self.tools.execute(self.owner, approval)
        self.assertFalse(self.path.exists())
