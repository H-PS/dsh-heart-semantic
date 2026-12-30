"""The host already retains a restart checkpoint. Active readers need it too."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import local_catalog as local
from .anchored_catalog import AnchoredCatalog, provision_anchored
from .host_pinned_reader import HostPinnedReader
from .runtime import Principal

OWNER = Principal("reader", "local")
APPROVED = (local.NFC, local.NFC2, local.SIZER)


class PinnedReaderTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.db, self.mark, self.keeper, self.pin = [root/k for k in ("db", "mark", "keeper", "pin")]
        self.paths = self.db, self.mark, self.keeper
        self.options = dict(watermark=self.mark, anchor=self.keeper)
        self.generation = provision_anchored(self.db, OWNER, APPROVED, **self.options)
        self.writer = AnchoredCatalog(self.db, self.generation, **self.options)
        self.writer.install(OWNER, local.NFC)
        self.writer.install(OWNER, local.SIZER)
        self.initial = self.confirm()
        self.reader = self.open()

    def confirm(self):
        value = self.writer.checkpoint(OWNER)
        pending = self.pin.with_name("next")
        pending.write_bytes(value.encode("ascii"))
        pending.replace(self.pin)
        return value

    def open(self):
        return HostPinnedReader.restore(self.db, self.generation, OWNER, expected=self.initial,
                                        checkpoint_path=self.pin, **self.options)

    def plan(self):
        inputs = {self.reader.resolve(OWNER, "normalize"): dict(text="e\u0301🙂"),
                  self.reader.resolve(OWNER, "measure"): dict(limit=3)}
        return self.reader.preview(OWNER, ("units", "fits"), inputs), inputs

    def test_preapproved_plan_cannot_outlive_three_file_restore(self):
        plan, inputs = self.plan()
        approval = self.reader.approve(OWNER, plan, inputs)
        old = [p.read_bytes() for p in self.paths]
        self.writer.revoke(OWNER, local.NFC)
        self.assertNotEqual(self.confirm(), self.initial)
        for path, content in zip(self.paths, old, strict=True):
            path.write_bytes(content)
        with patch.object(local, "_call", wraps=local._call) as calls:
            with self.assertRaises(ValueError):
                self.reader.execute(OWNER, plan, approval=approval)
            calls.assert_not_called()
        with self.assertRaises(ValueError):
            self.open()

    def test_immediate_cannot_outlive_three_file_restore(self):
        plan, inputs = self.plan()
        old = [p.read_bytes() for p in self.paths]
        self.writer.uninstall(OWNER, self.writer.resolve(OWNER, "normalize"))
        self.confirm()
        for path, content in zip(self.paths, old, strict=True):
            path.write_bytes(content)
        with patch.object(local, "_call", wraps=local._call) as calls:
            with self.assertRaises(ValueError):
                self.reader.approve_and_execute(OWNER, plan, inputs)
            calls.assert_not_called()

    def test_unconfirmed_writer_progress_blocks_until_confirmed(self):
        plan, inputs = self.plan()
        self.writer.install(OWNER, local.NFC2)
        with self.assertRaises(ValueError):
            self.reader.discover(OWNER)
        self.assertEqual(self.pin.read_bytes(), self.initial.encode())
        self.confirm()
        self.assertEqual(self.reader.resolve(OWNER, "normalize").version, 2)
        with self.assertRaises(ValueError):
            self.reader.approve_and_execute(OWNER, plan, inputs)
        fresh, approved = self.plan()
        self.assertEqual(self.reader.approve_and_execute(OWNER, fresh, approved), dict(units=3, fits=True))

    def test_unavailable_checkpoint_retires_previews_even_after_repair(self):
        for value in (None, b"", b"?"*64, self.initial.encode()+b"\n", b"x"*10000):
            with self.subTest(length=None if value is None else len(value)):
                plan, inputs = self.plan()
                approval = self.reader.approve(OWNER, plan, inputs)
                immediate, args = self.plan()
                if value is None:
                    self.pin.unlink()
                else:
                    self.pin.write_bytes(value)
                with self.assertRaises(ValueError):
                    self.reader.resolve(OWNER, "normalize")
                self.assertEqual(self.pin.read_bytes() if self.pin.exists() else None, value)
                self.confirm()
                with self.assertRaises(ValueError):
                    self.reader.execute(OWNER, plan, approval=approval)
                with self.assertRaises(ValueError):
                    self.reader.approve_and_execute(OWNER, immediate, args)

    def test_pin_checked_for_approval_and_again_before_dispatch(self):
        for split in (False, True):
            plan, inputs = self.plan()
            if split:
                approval = self.reader.approve(OWNER, plan, inputs)
            self.pin.unlink()
            with patch.object(local, "_call", wraps=local._call) as calls:
                with self.assertRaises(ValueError):
                    if split:
                        self.reader.execute(OWNER, plan, approval=approval)
                    else:
                        self.reader.approve(OWNER, plan, inputs)
                calls.assert_not_called()
            self.assertFalse(self.pin.exists())
            self.confirm()
            with self.assertRaises(ValueError):
                self.reader.approve(OWNER, plan, inputs)

    def test_aliased_or_non_regular_pin_is_not_opened(self):
        from os import mkfifo
        other = self.pin.with_name("backup")
        self.pin.replace(other)
        for make in (lambda: self.pin.symlink_to(other), lambda: self.pin.hardlink_to(other),
                     lambda: self.pin.hardlink_to(self.mark), lambda: mkfifo(self.pin)):
            make()
            with patch.object(Path, "open", side_effect=AssertionError("unexpected file read")):
                with self.assertRaises(ValueError):
                    self.reader.checkpoint(OWNER)
            self.pin.unlink()
        other.replace(self.pin)
        self.assertTrue(self.reader.discover(OWNER))

    def test_pin_cannot_be_a_database_or_sidecar_path(self):
        for db in self.paths:
            for suffix in ("", "-journal", "-shm", "-wal"):
                path = db.with_name(db.name + suffix)
                with self.assertRaises(ValueError):
                    HostPinnedReader(self.db, self.generation, checkpoint_path=path, **self.options)

    def test_missing_parent_is_an_unavailable_checkpoint(self):
        gone = self.pin.with_name("missing") / "pin"
        with self.assertRaises(ValueError):
            HostPinnedReader.restore(self.db, self.generation, OWNER, expected=self.initial,
                                     checkpoint_path=gone, **self.options)
        self.assertFalse(gone.parent.exists())

    def test_reader_has_no_lifecycle_authority(self):
        handle = self.reader.resolve(OWNER, "normalize")
        for command, value in ((self.reader.install, local.NFC2), (self.reader.uninstall, handle),
                               (self.reader.revoke, local.NFC)):
            with self.assertRaisesRegex(ValueError, "host writer"):
                command(OWNER, value)
        self.assertEqual(self.reader.checkpoint(OWNER), self.initial)
        with self.assertRaises(ValueError):
            self.reader.discover(Principal("other", OWNER.space))

    def test_equal_revision_fork_and_stale_restore_hint(self):
        original = [p.read_bytes() for p in self.paths]
        self.writer.install(OWNER, local.NFC2)
        first = self.confirm()
        for path, content in zip(self.paths, original, strict=True):
            path.write_bytes(content)
        self.writer = AnchoredCatalog(self.db, self.generation, **self.options)
        self.writer.revoke(OWNER, local.NFC)
        self.assertEqual(self.writer._revision, 3)
        with self.assertRaises(ValueError):
            self.reader.discover(OWNER)
        self.assertNotEqual(self.confirm(), first)
        with self.assertRaises(ValueError):
            self.open()
        self.assertFalse(self.reader.discover(OWNER, provider=local.NFC.provider))

    def test_cannot_detect_loss_of_external_progress_too(self):
        plan, args = self.plan()
        original = [p.read_bytes() for p in (*self.paths, self.pin)]
        self.writer.revoke(OWNER, local.NFC)
        self.confirm()
        for path, content in zip((*self.paths, self.pin), original, strict=True):
            path.write_bytes(content)
        self.assertEqual(self.reader.approve_and_execute(OWNER, plan, args), dict(units=3, fits=True))
