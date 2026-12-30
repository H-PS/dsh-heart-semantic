"""Live readers that missed a lifecycle change must honor independent host progress."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import local_catalog as local
from .anchored_catalog import AnchoredCatalog, provision_anchored
from .local_catalog import LocalCatalog, NFC, NFC2, SIZER, COUNTER, NFKC
from .runtime import Principal


OWNER = Principal("reader", "workspace")
APPROVED = (NFC, NFC2, SIZER, COUNTER, NFKC)


class AnchoredTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path, self.mark, self.anchor = (Path(tmp.name)/name for name in ("catalog", "mark", "host"))
        self.generation = provision_anchored(self.path, OWNER, APPROVED, watermark=self.mark, anchor=self.anchor)
        self.writer = self.open()
        self.writer.install(OWNER, NFC)
        self.reader = self.open()

    def open(self):
        return AnchoredCatalog(self.path, self.generation, watermark=self.mark, anchor=self.anchor)

    def plan(self):
        inputs = {self.reader.resolve(OWNER, "normalize"): dict(text="Ａ")}
        return self.reader.preview(OWNER, ("normalized",), inputs), inputs

    def test_already_approved_missed_revoke_then_pair_rollback(self):
        plan, inputs = self.plan()
        approval = self.reader.approve(OWNER, plan, inputs)
        path, mark = self.path.read_bytes(), self.mark.read_bytes()
        self.writer.revoke(OWNER, NFC)
        self.path.write_bytes(path)
        self.mark.write_bytes(mark)
        with patch.object(local, "_call", wraps=local._call) as calls:
            with self.assertRaises(ValueError):
                self.reader.execute(OWNER, plan, approval=approval)
            calls.assert_not_called()
        with self.assertRaises(ValueError):
            self.open().install(OWNER, NFC2)

    def test_immediate_approval_after_pair_rollback(self):
        plan, inputs = self.plan()
        path, mark = self.path.read_bytes(), self.mark.read_bytes()
        self.writer.uninstall(OWNER, self.writer.resolve(OWNER, "normalize"))
        self.path.write_bytes(path)
        self.mark.write_bytes(mark)
        with patch.object(local, "_call", wraps=local._call) as calls:
            with self.assertRaises(ValueError):
                self.reader.approve_and_execute(OWNER, plan, inputs)
            calls.assert_not_called()

    def test_new_generation_cannot_use_legacy_open_or_untrusted_recovery(self):
        with self.assertRaises(ValueError):
            LocalCatalog(self.path, self.generation, watermark=self.mark)
        old = self.writer.checkpoint(OWNER)
        self.writer.install(OWNER, NFC2)
        new = self.writer.checkpoint(OWNER)
        self.assertNotEqual(old, new)
        opts = dict(watermark=self.mark, anchor=self.anchor)
        for value in (old, None, False):
            with self.assertRaises(ValueError):
                AnchoredCatalog.restore(self.path, self.generation, OWNER, expected=value, **opts)
        restored = AnchoredCatalog.restore(self.path, self.generation, OWNER, expected=new, **opts)
        self.assertEqual(restored.resolve(OWNER, "normalize").version, 2)
        with self.assertRaises(ValueError):
            restored.discover(Principal("other", OWNER.space))
        with self.assertRaises(ValueError):
            self.open().discover(Principal(OWNER.actor, "elsewhere"))

    def test_every_proper_nonempty_subset_and_live_update(self):
        paths = self.path, self.mark, self.anchor
        snapshots = [p.read_bytes() for p in paths]
        self.writer.revoke(OWNER, NFC)
        latest = [p.read_bytes() for p in paths]
        for mask in range(1, 7):
            with self.subTest(mask=mask):
                for i, path in enumerate(paths):
                    path.write_bytes((snapshots if mask & (1 << i) else latest)[i])
                with self.assertRaises(ValueError):
                    self.reader.discover(OWNER)
                with self.assertRaises(ValueError):
                    self.open().install(OWNER, SIZER)
                self.assertEqual([p.read_bytes() for p in paths],
                                 [snapshots[i] if mask & (1 << i) else latest[i] for i in range(3)])
        for path, data in zip(paths, latest):
            path.write_bytes(data)
        self.assertEqual(self.reader.discover(OWNER), ())
        self.assertEqual(self.writer.checkpoint(OWNER), self.reader.checkpoint(OWNER))

    def test_same_revision_fork_and_different_generation(self):
        old = self.path.read_bytes(), self.mark.read_bytes(), self.anchor.read_bytes()
        self.writer.install(OWNER, SIZER)
        stale = self.anchor.read_bytes()
        for path, data in zip((self.path, self.mark, self.anchor), old):
            path.write_bytes(data)
        self.open().revoke(OWNER, NFC)
        correct = self.anchor.read_bytes()
        self.anchor.write_bytes(stale)
        with self.assertRaises(ValueError):
            self.open().install(OWNER, NFC2)
        other = self.path.with_name("other-anchor")
        provision_anchored(self.path.with_name("other"), OWNER, APPROVED,
                           watermark=self.path.with_name("other-mark"), anchor=other)
        self.anchor.write_bytes(other.read_bytes())
        with self.assertRaises(ValueError):
            self.open().checkpoint(OWNER)
        self.anchor.write_bytes(correct)
        self.assertFalse(self.open().discover(OWNER))

    def test_all_files_are_locked_for_both_steps_and_approval_consumed_once(self):
        from contextlib import closing
        import sqlite3
        self.writer.install(OWNER, SIZER)
        inputs = {self.reader.resolve(OWNER, "normalize"): dict(text="e\u0301🙂"),
                  self.reader.resolve(OWNER, "measure"): dict(limit=3)}
        plan = self.reader.preview(OWNER, ("units", "fits"), inputs)
        count = []
        original = local._call

        def dispatch(handle, args):
            for path in (self.path, self.mark, self.anchor):
                with closing(sqlite3.connect(path, timeout=0)) as peer:
                    with self.assertRaises(sqlite3.OperationalError) as error:
                        peer.execute("BEGIN IMMEDIATE")
                    self.assertEqual(error.exception.sqlite_errorcode, sqlite3.SQLITE_BUSY)
                    count.append(handle)
            return original(handle, args)

        with patch.object(local, "_call", dispatch):
            self.assertEqual(self.reader.approve_and_execute(OWNER, plan, inputs), dict(units=3, fits=True))
            with self.assertRaises(ValueError):
                self.reader.approve_and_execute(OWNER, plan, inputs)
        self.assertEqual(count, [h for h in plan.steps for _ in range(3)])

    def test_failed_advance_aborts_all_files_before_publication(self):
        from . import anchored_catalog as impl
        old = self.writer.checkpoint(OWNER)
        before = self.writer._revision
        original = impl._advance

        def interrupt(db, previous):
            original(db, previous)
            raise RuntimeError("before commit")

        with patch.object(impl, "_advance", interrupt), self.assertRaises(RuntimeError):
            self.writer.revoke(OWNER, NFC)
        self.assertEqual(self.writer._revision, before)
        self.assertEqual(self.open().checkpoint(OWNER), old)
        self.assertTrue(self.writer.revoke(OWNER, NFC))
        self.assertNotEqual(self.open().checkpoint(OWNER), old)

    def test_malformed_anchor_missing_replaced_and_aliased(self):
        from contextlib import closing
        import sqlite3
        data = self.anchor.read_bytes()
        self.anchor.unlink()
        with self.assertRaises(ValueError):
            self.open().checkpoint(OWNER)
        self.assertFalse(self.anchor.exists())
        for make in (self.anchor.hardlink_to, self.anchor.symlink_to):
            make(self.mark)
            with self.assertRaises(ValueError):
                self.reader.discover(OWNER)
            self.anchor.unlink()
        for sql in ("DELETE FROM position", "INSERT INTO position SELECT * FROM position",
                    "CREATE TABLE extra (id)", "PRAGMA journal_mode=WAL"):
            self.anchor.write_bytes(data)
            with closing(sqlite3.connect(self.anchor)) as db, db:
                db.execute(sql).fetchall()
            with self.assertRaises(ValueError):
                self.open().discover(OWNER)
        self.anchor.write_bytes(data)
        self.assertEqual(len(self.open().discover(OWNER)), 1)

    def test_sidecar_names_rejected_before_open(self):
        # Patch connect so that no live database is opened on a conflicting path.
        for suffix in ("-journal", "-wal", "-shm"):
            root = self.path.with_name("new"+suffix+"-db")
            shadow = root.with_name(root.name+suffix)
            third = root.with_name(root.name+"-extra")
            with self.subTest(suffix=suffix), patch.object(local.sqlite3, "connect") as connect:
                connect.side_effect = AssertionError("attempted conflicting SQLite open")
                with self.assertRaises(ValueError):
                    provision_anchored(root, OWNER, watermark=third, anchor=shadow)
                for path in (root, shadow, third):
                    self.assertFalse(path.exists())
                connect.assert_not_called()

    def test_unavailable_position_invalidates_cached_approval(self):
        plan, inputs = self.plan()
        approval = self.reader.approve(OWNER, plan, inputs)
        data = self.anchor.read_bytes()
        self.anchor.unlink()
        with self.assertRaises(ValueError):
            self.reader.execute(OWNER, plan, approval=approval)
        self.anchor.write_bytes(data)
        with self.assertRaises(ValueError):
            self.reader.execute(OWNER, plan, approval=approval)
        fresh, inputs = self.plan()
        self.assertEqual(self.reader.approve_and_execute(OWNER, fresh, inputs), dict(normalized="Ａ"))

    def test_directory_alias_for_same_file_leaves_no_initial_state(self):
        folder = self.path.parent
        link = folder/"alias"
        link.symlink_to(folder, target_is_directory=True)
        with self.assertRaises(ValueError):
            provision_anchored(folder/"fresh", OWNER, watermark=folder/"new-mark", anchor=link/"fresh")
        self.assertFalse((folder/"fresh").exists())

    def test_retry_of_incorrect_inputs_needs_the_exact_review(self):
        plan, inputs = self.plan()
        with self.assertRaises(ValueError):
            self.reader.approve_and_execute(OWNER, plan, {plan.steps[0]: dict(text="A")})
        self.assertEqual(self.reader.approve_and_execute(OWNER, plan, inputs), dict(normalized="Ａ"))
