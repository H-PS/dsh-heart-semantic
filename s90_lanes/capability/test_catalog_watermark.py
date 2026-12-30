"""Case 27. The reader may have missed every intervening lifecycle event."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import local_catalog as catalog
from .local_catalog import LocalCatalog, NFC, NFC2, NFKC, SIZER, COUNTER, provision
from .runtime import Principal


OWNER = Principal("reader", "workspace")
ALL = NFC, NFC2, NFKC, SIZER, COUNTER


class GuardedFixture(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "catalog.db"
        self.mark = Path(tmp.name) / "host.db"
        self.generation = provision(self.path, OWNER, ALL, watermark=self.mark)
        self.writer = self.reopen()
        self.writer.install(OWNER, NFC)
        self.initial = self.writer.checkpoint(OWNER)
        self.reader = LocalCatalog.restore(self.path, self.generation, OWNER,
                                           expected=self.initial, watermark=self.mark)

    def reopen(self):
        return LocalCatalog(self.path, self.generation, watermark=self.mark)

    def preview(self):
        first = self.reader.resolve(OWNER, "normalize")
        return self.reader.preview(OWNER, ("normalized",), {first: dict(text="Ａ")})


class WatermarkTests(GuardedFixture):
    def test_read_only_operations_do_not_commit_a_multi_file_transaction(self):
        statements = []
        connect = sqlite3.connect

        def observe(*args, **kwargs):
            db = connect(*args, **kwargs)
            db.set_trace_callback(lambda statement: statements.append(statement.split()[0]))
            return db

        with patch.object(catalog.sqlite3, "connect", observe):
            plan = self.preview()
            approval = self.reader.approve(OWNER, plan, {plan.steps[0]: dict(text="Ａ")})
            self.assertFalse(self.writer.install(OWNER, NFC))
            self.assertEqual(self.reader.execute(OWNER, plan, approval=approval), {"normalized": "Ａ"})
            self.assertEqual(len(self.reader.discover(OWNER)), 1)
            self.assertNotIn("COMMIT", statements)
            self.assertEqual(statements.count("BEGIN"), 6)
            self.writer.revoke(OWNER, NFC)
            self.assertEqual(statements.count("COMMIT"), 1)
        self.assertEqual(self.reopen().discover(OWNER), ())

    def test_missed_peer_change_cannot_be_hidden_by_restoring_the_directory(self):
        plan = self.preview()
        approval = self.reader.approve(OWNER, plan, {plan.steps[0]: dict(text="Ａ")})
        before = self.path.read_bytes()
        self.writer.revoke(OWNER, NFC)
        after = self.path.read_bytes()
        latest = self.writer.checkpoint(OWNER)
        self.path.write_bytes(before)
        with patch.object(catalog, "_call", wraps=catalog._call) as calls:
            with self.assertRaises(ValueError):
                self.reader.discover(OWNER)
            with self.assertRaises(ValueError):
                self.reader.execute(OWNER, plan)
            with self.assertRaises(ValueError):
                self.reader.execute(OWNER, plan, approval=approval)
            with self.assertRaises(ValueError):
                self.reopen().install(OWNER, SIZER)
            with self.assertRaises(ValueError):
                LocalCatalog.restore(self.path, self.generation, OWNER,
                                     expected=self.initial, watermark=self.mark)
            calls.assert_not_called()
        self.path.write_bytes(after)
        self.assertEqual(self.reader.checkpoint(OWNER), latest)
        self.assertEqual(self.reader.discover(OWNER), ())

    def test_an_old_watermark_cannot_be_caught_up_by_a_new_writer(self):
        old = self.mark.read_bytes()
        self.writer.install(OWNER, NFC2)
        latest = self.writer.checkpoint(OWNER)
        self.mark.write_bytes(old)
        with self.assertRaises(ValueError):
            self.reopen().install(OWNER, SIZER)
        with self.assertRaises(ValueError):
            LocalCatalog.restore(self.path, self.generation, OWNER, expected=latest, watermark=self.mark)
        self.assertEqual(self.mark.read_bytes(), old)

    def test_an_external_checkpoint_is_still_required_after_loss_of_both_files(self):
        before = self.path.read_bytes(), self.mark.read_bytes()
        self.writer.revoke(OWNER, NFC)
        latest = self.writer.checkpoint(OWNER)
        self.path.write_bytes(before[0])
        self.mark.write_bytes(before[1])
        with self.assertRaises(ValueError):
            LocalCatalog.restore(self.path, self.generation, OWNER, expected=latest, watermark=self.mark)

    def test_same_revision_other_branch_and_newer_unpinned_state_are_denied(self):
        path = self.path.with_name("branch.db")
        mark = self.mark.with_name("branch-host.db")
        path.write_bytes(self.path.read_bytes())
        mark.write_bytes(self.mark.read_bytes())
        divergent = LocalCatalog(path, self.generation, watermark=mark)
        self.writer.revoke(OWNER, NFC)
        for manifest in (SIZER, COUNTER):
            divergent.install(OWNER, manifest)
            self.path.write_bytes(path.read_bytes())
            with self.assertRaises(ValueError):
                self.reader.resolve(OWNER, "normalize")
            with self.assertRaises(ValueError):
                self.reopen().checkpoint(OWNER)

    def test_missing_watermark_never_creates_or_downgrades_a_directory(self):
        with self.assertRaises(ValueError):
            LocalCatalog(self.path, self.generation).discover(OWNER)
        with self.assertRaises(ValueError):
            LocalCatalog(self.path, self.generation, watermark=self.path).discover(OWNER)
        self.mark.unlink()
        with self.assertRaises(ValueError):
            self.writer.install(OWNER, NFC2)
        with self.assertRaises(ValueError):
            self.reader.discover(OWNER)
        self.assertFalse(self.mark.exists())

    def test_rollback_of_both_files_preserves_the_last_committed_state(self):
        transaction = catalog._transaction

        @contextmanager
        def interrupt(*paths):
            with transaction(*paths) as db:
                yield db
                self.assertGreaterEqual(db.total_changes, 3)
                raise sqlite3.OperationalError("interrupted")

        with patch.object(catalog, "_transaction", interrupt):
            with self.assertRaisesRegex(ValueError, "catalog unavailable"):
                self.writer.revoke(OWNER, NFC)
        for live in (self.reader, self.writer, self.reopen()):
            self.assertEqual(live.checkpoint(OWNER), self.initial)
            self.assertEqual(live.resolve(OWNER, "normalize").version, 1)
        self.assertTrue(self.writer.revoke(OWNER, NFC))
        self.assertFalse(self.reopen().revoke(OWNER, NFC))
        self.assertNotEqual(self.reader.checkpoint(OWNER), self.initial)

    def test_peer_updates_and_identical_noops_converge(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            installed = list(pool.map(lambda m: self.reopen().install(OWNER, m),
                                      (SIZER, COUNTER, SIZER, COUNTER)))
        self.assertEqual(sorted(installed), [False, False, True, True])
        self.assertEqual(len(self.reader.discover(OWNER)), 3)
        self.assertEqual(self.reader.checkpoint(OWNER), self.writer.checkpoint(OWNER))

    def test_untrusted_file_shapes_and_journal_modes_fail_closed(self):
        mark = self.mark.read_bytes()
        for sql in ("DELETE FROM watermark", "INSERT INTO watermark SELECT * FROM watermark",
                    "CREATE TABLE extra(x)", "PRAGMA journal_mode=WAL"):
            with self.subTest(sql=sql):
                self.mark.write_bytes(mark)
                with closing(sqlite3.connect(self.mark)) as db:
                    db.execute(sql).fetchall()
                    db.commit()
                with self.assertRaises(ValueError):
                    self.reader.discover(OWNER)


class ApprovalTests(GuardedFixture):
    def test_installation_alone_cannot_authorize_a_preview(self):
        plan = self.preview()
        with patch.object(catalog, "_call", wraps=catalog._call) as calls:
            with self.assertRaises(ValueError):
                self.reader.execute(OWNER, plan)
            calls.assert_not_called()

    def test_only_the_selected_steps_and_original_scalar_inputs_can_be_approved(self):
        for manifest in (SIZER, COUNTER, NFKC):
            self.writer.install(OWNER, manifest)
        for manifest, steps in ((NFC, 3), (NFC2, 2)):
            self.writer.install(OWNER, manifest)
            first = self.reader.resolve(OWNER, "normalize", provider=NFC.provider)
            other = self.reader.resolve(OWNER, "normalize", provider=NFKC.provider)
            size = self.reader.resolve(OWNER, "measure")
            count = self.reader.resolve(OWNER, "count")
            request = {first: dict(text="Ａ"), size: dict(limit=1), count: {}}
            plan = self.reader.preview(OWNER, ("units", "points"), request)
            self.assertEqual(len(plan.steps), steps)
            exact = {k: request[k] for k in plan.steps}
            wrong = {k: v for k,v in exact.items() if k is not first}
            for bad in (None, {}, wrong, {**wrong, other: request[first]},
                        {**exact, other: request[first]}, {**exact, first: dict(text="A")},
                        {**exact, size: dict(limit=True)}, {**exact, size: dict(limit=1, text="Ａ")}):
                with self.assertRaises(ValueError):
                    self.reader.approve(OWNER, plan, bad)
            if steps == 2:
                with self.assertRaises(ValueError):
                    self.reader.approve(OWNER, plan, request)
            approval = self.reader.approve(OWNER, plan, exact)
            with self.assertRaises(ValueError):
                self.reader.approve(OWNER, plan, exact)
            exact[first]["text"] = "different"
            with patch.object(catalog, "_call", wraps=catalog._call) as calls:
                self.assertEqual(self.reader.execute(OWNER, plan, approval=approval),
                                 dict(units=1, points=1))
                self.assertEqual(calls.call_count, steps)
                self.assertEqual(calls.call_args_list[0].args[1], dict(text="Ａ"))
                with self.assertRaises(ValueError):
                    self.reader.execute(OWNER, plan, approval=approval)
                self.assertEqual(calls.call_count, steps)

    def test_same_steps_cannot_transfer_consent_between_plans_or_owners(self):
        plan, other = self.preview(), self.preview()
        inputs = {plan.steps[0]: dict(text="Ａ")}
        approval = self.reader.approve(OWNER, plan, inputs)
        second = self.reader.approve(OWNER, other, inputs)
        with patch.object(catalog, "_call", wraps=catalog._call) as calls:
            for supplied in (None, True, object(), second):
                with self.assertRaises(ValueError):
                    self.reader.execute(OWNER, plan, approval=supplied)
            for owner in (Principal("reader", "other"), Principal("other", "workspace")):
                with self.assertRaises(ValueError):
                    self.reader.execute(owner, plan, approval=approval)
            calls.assert_not_called()
            self.assertEqual(self.reader.execute(OWNER, plan, approval=approval), {"normalized": "Ａ"})
            self.assertEqual(self.reader.execute(OWNER, other, approval=second), {"normalized": "Ａ"})
            self.assertEqual(calls.call_count, 2)

    def test_repeated_consumers_cannot_dispatch_twice_or_retry_a_failed_step(self):
        plan = self.preview()
        inputs = {plan.steps[0]: dict(text="Ａ")}
        approval = self.reader.approve(OWNER, plan, inputs)

        def attempt(_):
            try:
                return self.reader.execute(OWNER, plan, approval=approval)
            except ValueError:
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(attempt, range(4)))
        self.assertCountEqual(results, [None, None, None, {"normalized": "Ａ"}])
        plan = self.preview()
        approval = self.reader.approve(OWNER, plan, inputs)
        with patch.object(catalog, "_call", return_value={}) as calls:
            self.assertIsNone(attempt(0))
            self.assertIsNone(attempt(1))
            self.assertEqual(calls.call_count, 1)

    def test_lifecycle_change_or_expiry_retires_consent(self):
        with patch.object(catalog.time, "monotonic_ns", return_value=1) as now:
            plan, other = self.preview(), self.preview()
            inputs = {plan.steps[0]: dict(text="Ａ")}
            approval = self.reader.approve(OWNER, plan, inputs)
            now.return_value = 1 + catalog.MAX_PREVIEW_SECONDS * 10**9
            with self.assertRaises(ValueError):
                self.reader.approve(OWNER, other, inputs)
            with self.assertRaises(ValueError):
                self.reader.execute(OWNER, plan, approval=approval)
            now.return_value = 1
            with self.assertRaises(ValueError):
                self.reader.approve(OWNER, other, inputs)
        fresh = self.preview()
        approval = self.reader.approve(OWNER, fresh, inputs)
        self.writer.uninstall(OWNER, self.writer.resolve(OWNER, "normalize"))
        self.writer.install(OWNER, NFC)
        with patch.object(catalog, "_call") as calls:
            with self.assertRaises(ValueError):
                self.reader.execute(OWNER, fresh, approval=approval)
            calls.assert_not_called()
