"""Case 27, exercising actual local calls through the existing minimum planner."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import local_catalog as catalog
from .api import Capability, Manifest
from .runtime import Principal
from .local_catalog import LocalCatalog, NFC, NFC2, NFKC, SIZER, COUNTER, provision

OWNER = Principal("reader", "workspace")
ALL = NFC, NFC2, NFKC, SIZER, COUNTER
TEXT = "Ａe\u0301🙂"


class CatalogTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/"providers.db"
        self.generation = provision(self.path, OWNER, ALL)
        self.live = self.reopen()

    def reopen(self):
        return LocalCatalog(self.path, self.generation)

    def start(self, *items):
        for item in items:
            self.live.install(OWNER, item)
        return tuple(self.live.resolve(OWNER, m.capabilities[0].name, provider=m.provider) for m in items)

    def combined(self, version=NFC):
        normal, size, count = self.start(version, SIZER, COUNTER)
        return self.live.preview(OWNER, ("units", "fits", "points"),
                                 {normal: {"text": TEXT}, size: {"limit": 4}, count: {}})

    def test_explicit_name_and_category_before_invocation(self):
        self.assertEqual(self.live.discover(OWNER), ())
        first, second, size = self.start(NFC, NFKC, SIZER)
        self.assertEqual(set(self.live.discover(OWNER, category="transform")), {first, second})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.live.resolve(OWNER, "normalize")
        with self.assertRaises(ValueError):
            self.live.preview(OWNER, ("normalized",), {first: dict(text=TEXT), second: dict(text=TEXT)})
        for handle, expected in ((first, "Ａé🙂"), (second, "Aé🙂")):
            plan = self.live.preview(OWNER, ("normalized",), {handle: dict(text=TEXT)})
            self.assertEqual(self.live.execute(OWNER, plan), {"normalized": expected})
        self.assertEqual(self.live.discover(OWNER, provider=SIZER.provider), (size,))

    def test_minimum_actual_calls_and_per_provider_isolation(self):
        for manifest, n in ((NFC, 3), (NFC2, 2)):
            plan = self.combined(manifest)
            self.assertEqual(len(plan.steps), n)
            self.assertNotIn(TEXT, repr(plan))
            with patch.object(catalog, "_call", wraps=catalog._call) as calls:
                self.assertEqual(self.live.execute(OWNER, plan), dict(units=4, fits=True, points=3))
                self.assertEqual(calls.call_count, n)
                for call in calls.call_args_list:
                    handle, args = call.args
                    spec = handle.capability
                    self.assertEqual(set(args), set(spec.inputs + spec.requires))
                    if handle.provider == SIZER.provider:
                        self.assertEqual(args, dict(limit=4, normalized="Ａé🙂"))
                with self.assertRaises(ValueError):
                    self.live.execute(OWNER, plan)
                self.assertEqual(calls.call_count, n)
        self.assertNotIn(TEXT.encode(), self.path.read_bytes())

    def test_uninstall_reinstall_in_peer_does_not_revive_plan(self):
        plan = self.combined()
        peer = self.reopen()
        peer.uninstall(OWNER, peer.resolve(OWNER, "normalize"))
        self.assertFalse(self.live.discover(OWNER, provider=NFC.provider))
        peer.install(OWNER, NFC)
        with patch.object(catalog, "_call") as calls:
            with self.assertRaises(ValueError):
                self.live.execute(OWNER, plan)
            calls.assert_not_called()
        self.assertNotIn(plan.steps[0], self.live.discover(OWNER))

    def test_upgrade_and_revoke_are_durable_and_do_not_downgrade(self):
        old = self.combined()
        peer = self.reopen()
        peer.install(OWNER, NFC2)
        with self.assertRaises(ValueError):
            self.live.execute(OWNER, old)
        self.assertEqual(self.live.resolve(OWNER, "normalize").version, 2)
        self.assertTrue(peer.revoke(OWNER, NFC))
        self.assertEqual(self.live.resolve(OWNER, "normalize").version, 2)
        self.assertTrue(peer.revoke(OWNER, NFC2))
        self.assertFalse(self.reopen().revoke(OWNER, NFC2))
        for version in (NFC, NFC2):
            with self.assertRaises(ValueError):
                self.reopen().install(OWNER, version)

    def test_no_ambient_grant_or_manifest_injection(self):
        rogue = Manifest("other", 1, (Capability("normalize", "transform", (), ("normalized",)),))
        disguised = replace(NFC, capabilities=(replace(NFC.capabilities[0], inputs=("command",)),))
        for item in (rogue, disguised, "normalize", dict(kind="command")):
            with self.assertRaises(ValueError):
                self.live.install(OWNER, item)
        path = self.path.with_name("empty.db")
        empty = LocalCatalog(path, provision(path, OWNER))
        with self.assertRaises(ValueError):
            empty.install(OWNER, NFC)
        with self.assertRaises(ValueError):
            provision(self.path.with_name("bad.db"), OWNER, (rogue,))

    def test_immutable_preview_binds_inputs_and_manager(self):
        h, = self.start(NFC)
        bound = {h: dict(text="e\u0301")}
        plan = self.live.preview(OWNER, ("normalized",), bound)
        bound[h]["text"] = "changed"
        with self.assertRaises(ValueError):
            self.reopen().execute(OWNER, plan)
        with self.assertRaises(ValueError):
            self.live.execute(OWNER, replace(plan))
        for other in (Principal("other","workspace"), Principal("reader","elsewhere")):
            with self.assertRaises(ValueError):
                self.live.execute(other, plan)
        self.assertEqual(self.live.execute(OWNER, plan), dict(normalized="é"))

    def test_invalid_inputs_and_empty_authority_never_dispatch(self):
        h, size = self.start(NFC, SIZER)
        with patch.object(catalog, "_call") as calls:
            for arguments in (dict(text=1), dict(text="x", command="normalize"),
                              dict(text="a"*8193), dict(text="\ud800")):
                with self.assertRaises(ValueError):
                    self.live.preview(OWNER, ("normalized",), {h: arguments})
            for limit in (True, -1, "4"):
                with self.assertRaises(ValueError):
                    self.live.preview(OWNER, ("units",), {h:dict(text="abc"), size:dict(limit=limit)})
            calls.assert_not_called()

    def test_only_one_consumer_can_use_the_preview(self):
        plan = self.combined()
        def attempt(_):
            try:
                return self.live.execute(OWNER, plan)["units"]
            except ValueError:
                return None
        with ThreadPoolExecutor(4) as pool:
            outcomes = list(pool.map(attempt, range(8)))
        self.assertEqual(outcomes.count(4), 1)
        self.assertEqual(outcomes.count(None), 7)

    def test_fork_requires_fresh_directory_and_preview(self):
        if not hasattr(os, "fork"):
            with patch("os.getpid", return_value=-1), self.assertRaises(ValueError):
                self.live.discover(OWNER)
            return
        plan = self.combined()
        pinned = self.live.checkpoint(OWNER)
        child = os.fork()
        if child == 0:
            try:
                with patch.object(catalog, "_call", side_effect=lambda *_: os._exit(21)):
                    try:
                        self.live.execute(OWNER, plan)
                    except ValueError:
                        pass
                    else:
                        os._exit(22)
                fresh = LocalCatalog.restore(self.path, self.generation, OWNER, expected=pinned)
                os._exit(0 if len(fresh.discover(OWNER)) == 3 else 23)
            except BaseException:
                os._exit(24)
        _, status = os.waitpid(child, 0)
        self.assertEqual(os.waitstatus_to_exitcode(status), 0)
        self.assertEqual(self.live.execute(OWNER, plan), dict(units=4, fits=True, points=3))
        with self.assertRaises(ValueError):
            self.live.execute(OWNER, plan)

    def test_expired_preview_never_dispatches_or_revives(self):
        with patch("time.monotonic_ns", return_value=100) as clock:
            valid, expired = self.combined(), self.combined()
            clock.return_value = 100 + 300 * 10**9 - 1
            self.assertEqual(self.live.execute(OWNER, valid)["points"], 3)
            with patch.object(catalog, "_call", wraps=catalog._call) as calls:
                clock.return_value += 1
                with self.assertRaises(ValueError):
                    self.live.execute(OWNER, expired)
                clock.return_value -= 1
                with self.assertRaises(ValueError):
                    self.live.execute(OWNER, expired)
                calls.assert_not_called()

    def test_shorter_lifetime_stops_at_next_step(self):
        h, size = self.start(NFC, SIZER)
        bindings = {h: dict(text=TEXT), size: dict(limit=4)}
        for invalid in (False, 0, -1, 1.5, 301, None):
            with self.assertRaises(ValueError):
                self.live.preview(OWNER, ("fits",), bindings, valid_for_s=invalid)
        with patch("time.monotonic_ns", return_value=0) as clock:
            plan = self.live.preview(OWNER, ("fits",), bindings, valid_for_s=2)
            dispatch = catalog._call

            def first_step(handle, args):
                clock.return_value = 2 * 10**9
                return dispatch(handle, args)

            with patch.object(catalog, "_call", side_effect=first_step) as calls:
                for _ in range(2):
                    with self.assertRaises(ValueError):
                        self.live.execute(OWNER, plan)
                self.assertEqual(calls.call_count, 1)
                self.assertIs(calls.call_args.args[0], h)

    def test_unexpected_upstream_stops_downstream_and_consumes_permit(self):
        plan = self.combined()
        with patch.object(catalog, "_call", return_value={"normalized": False}) as invalid:
            for _ in range(2):
                with self.assertRaises(ValueError):
                    self.live.execute(OWNER, plan)
            self.assertEqual(invalid.call_count, 1)

    def test_inconsistent_lifecycle_cannot_reinstate_revoked_version_on_reopen(self):
        self.start(NFC)
        self.live.revoke(OWNER, NFC)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE providers SET state='removed' WHERE provider=? AND version=1", (NFC.provider,))
            db.commit()
        with self.assertRaises(ValueError):
            self.reopen().install(OWNER, NFC)

    def test_writer_rejects_previous_snapshot_immediately_after_commit(self):
        for action in ("revoke", "uninstall", "upgrade"):
            with self.subTest(action=action):
                path = self.path.with_name(action + ".db")
                writer = LocalCatalog(path, provision(path, OWNER, ALL))
                writer.install(OWNER, NFC)
                h = writer.resolve(OWNER, "normalize")
                plan = writer.preview(OWNER, ("normalized",), {h: dict(text=TEXT)})
                before = path.read_bytes()
                if action == "revoke":
                    self.assertTrue(writer.revoke(OWNER, NFC))
                elif action == "uninstall":
                    writer.uninstall(OWNER, h)
                else:
                    self.assertTrue(writer.install(OWNER, NFC2))
                after = path.read_bytes()
                # Both snapshots are coherent and every SQLite connection is closed.
                path.write_bytes(before)
                with patch.object(catalog, "_call", wraps=catalog._call) as calls:
                    with self.assertRaises(ValueError):
                        writer.execute(OWNER, plan)
                    with self.assertRaises(ValueError):
                        writer.discover(OWNER)
                    calls.assert_not_called()
                path.write_bytes(after)
                self.assertEqual([x.version for x in writer.discover(OWNER)],
                                 [2] if action == "upgrade" else [])
                with self.assertRaises(ValueError):
                    writer.execute(OWNER, plan)

    def test_rolled_back_change_does_not_advance_the_writer(self):
        plan = self.combined()
        transaction = catalog._transaction

        @contextmanager
        def abort(path):
            with transaction(path) as db:
                yield db
                raise sqlite3.OperationalError("interrupted before commit")

        with patch.object(catalog, "_transaction", abort):
            with self.assertRaisesRegex(ValueError, "catalog unavailable"):
                self.live.revoke(OWNER, NFC)
        self.assertEqual(self.live.execute(OWNER, plan), dict(units=4, fits=True, points=3))

    def test_later_revision_cannot_erase_seen_or_revoked_provider_history(self):
        for action in ("revoke", "upgrade"):
            with self.subTest(action=action):
                path = self.path.with_name(action + ".db")
                generation = provision(path, OWNER, ALL)
                writer = LocalCatalog(path, generation)
                writer.install(OWNER, NFC)
                branch = self.path.with_name(action + "-copy.db")
                branch.write_bytes(path.read_bytes())
                if action == "revoke":
                    writer.revoke(OWNER, NFC)
                else:
                    writer.install(OWNER, NFC2)
                peer = LocalCatalog(path, generation)
                peer.install(OWNER, SIZER)
                peer.install(OWNER, COUNTER)
                self.assertEqual(len(writer.discover(OWNER, category="observe")), 2)
                divergent = LocalCatalog(branch, generation)
                for manifest in (SIZER, COUNTER, NFKC):
                    divergent.install(OWNER, manifest)
                divergent.revoke(OWNER, SIZER)
                path.write_bytes(branch.read_bytes())
                with self.assertRaises(ValueError):
                    writer.discover(OWNER)

    def test_restore_checks_host_checkpoint_even_for_same_revision(self):
        self.start(NFC)
        old = self.live.checkpoint(OWNER)
        branch = self.path.with_name("copy.db")
        branch.write_bytes(self.path.read_bytes())
        self.live.revoke(OWNER, NFC)
        latest = self.live.checkpoint(OWNER)
        self.assertNotEqual(old, latest)
        restored = LocalCatalog.restore(self.path, self.generation, OWNER, expected=latest)
        self.assertFalse(restored.discover(OWNER))
        with self.assertRaises(ValueError):
            restored.install(OWNER, NFC)
        with self.assertRaises(ValueError):
            restored.checkpoint(Principal("reader", "elsewhere"))
        for expected in (None, True, old, latest[:-1], latest.encode()):
            with self.assertRaises(ValueError):
                LocalCatalog.restore(self.path, self.generation, OWNER, expected=expected)
        with self.assertRaises(ValueError):
            LocalCatalog.restore(branch, self.generation, OWNER, expected=latest)
        LocalCatalog(branch, self.generation).install(OWNER, SIZER)
        with self.assertRaises(ValueError):
            LocalCatalog.restore(branch, self.generation, OWNER, expected=latest)

    def test_unobserved_uninstall_and_reinstall_invalidates_old_permit(self):
        plan = self.combined()
        peer = self.reopen()
        peer.uninstall(OWNER, peer.resolve(OWNER, "normalize"))
        peer.install(OWNER, NFC)
        with self.assertRaises(ValueError):
            self.live.execute(OWNER, plan)
        self.assertEqual(self.live.resolve(OWNER, "normalize").version, 1)

    def test_no_downgrade_after_removal_and_failed_operations_do_not_consume(self):
        plan = self.combined(NFC2)
        peer = self.reopen()
        self.assertFalse(peer.install(OWNER, NFC2))
        with self.assertRaises(ValueError):
            peer.install(OWNER, NFC)
        self.assertEqual(self.live.execute(OWNER, plan)["units"], 4)
        peer.uninstall(OWNER, peer.resolve(OWNER, "normalize"))
        with self.assertRaises(ValueError):
            self.reopen().install(OWNER, NFC)
        self.assertTrue(self.reopen().install(OWNER, NFC2))

    def test_wrong_generation_or_missing_database_never_creates_authority(self):
        self.start(NFC)
        second = self.path.with_name("second.db")
        other = provision(second, OWNER, ALL)
        with self.assertRaises(ValueError):
            LocalCatalog(self.path, other).discover(OWNER)
        second.unlink()
        with self.assertRaises(ValueError):
            LocalCatalog(second, other).discover(OWNER)
        self.assertFalse(second.exists())
