"""A committed change cannot disappear in the gap before host confirmation."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.capability import anchored_catalog as anchored, local_catalog as local
from s90_lanes.capability.host_pinned_reader import HostPinnedReader
from s90_lanes.capability.runtime import Principal
from s90_lanes.capability.host_catalog_writer import HostCatalogWriter

OWNER = Principal("reader", "local")
APPROVED = (local.NFC, local.NFC2, local.SIZER)


@contextmanager
def interrupt_commit(after):
    transaction = anchored._transaction

    @contextmanager
    def interrupted(*paths):
        with transaction(*paths) as db:
            yield db
            changed = db.total_changes > 0
            if changed and not after:
                raise InterruptedError("before commit")
        if changed:
            raise InterruptedError("after commit")

    with patch.object(anchored, "_transaction", interrupted):
        yield


class HostWriterTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.db, mark, anchor, self.pin = (root/n for n in ("main", "mark", "anchor", "pin"))
        self.paths = self.db, mark, anchor
        self.options = dict(watermark=mark, anchor=anchor)
        self.generation = anchored.provision_anchored(self.db, OWNER, APPROVED, **self.options)
        self.raw = anchored.AnchoredCatalog(self.db, self.generation, **self.options)
        self.raw.install(OWNER, local.NFC)
        self.raw.install(OWNER, local.SIZER)
        self.initial = self.raw.checkpoint(OWNER)
        self.pin.write_bytes(self.initial.encode())
        self.before = [path.read_bytes() for path in self.paths]
        self.reader = self.read(self.initial)

    def read(self, expected):
        return HostPinnedReader.restore(self.db, self.generation, OWNER, expected=expected,
                                        checkpoint_path=self.pin, **self.options)

    def writer(self, expected=None):
        return HostCatalogWriter(self.db, self.generation, **self.options, checkpoint_path=self.pin,
                                 expected=self.initial if expected is None else expected)

    def change(self):
        return self.writer().revoke(OWNER, local.NFC)

    def restore_files(self):
        for path, content in zip(self.paths, self.before, strict=True):
            path.write_bytes(content)

    def prepare(self, immediate):
        bindings = {self.reader.resolve(OWNER, "normalize"): dict(text="e\u0301🙂"),
                    self.reader.resolve(OWNER, "measure"): dict(limit=3)}
        plan = self.reader.preview(OWNER, ("units", "fits"), bindings)
        if immediate:
            return lambda: self.reader.approve_and_execute(OWNER, plan, bindings)
        approval = self.reader.approve(OWNER, plan, bindings)
        return lambda: self.reader.execute(OWNER, plan, approval=approval)

    def interrupted_rollback(self, immediate):
        action = self.prepare(immediate)
        with interrupt_commit(True), self.assertRaisesRegex(InterruptedError, "after commit"):
            self.change()
        self.assertFalse(self.raw.discover(OWNER, provider=local.NFC.provider))
        self.restore_files()
        with patch.object(local, "_call", wraps=local._call) as calls:
            with self.assertRaises(ValueError):
                action()
            calls.assert_not_called()
        with self.assertRaises(ValueError):
            self.read(self.initial)

    def test_approval_after_interrupted_confirmation(self):
        self.interrupted_rollback(False)

    def test_immediate_after_interrupted_confirmation(self):
        self.interrupted_rollback(True)

    def test_interrupted_before_commit_does_not_publish_old_state(self):
        with interrupt_commit(False), self.assertRaisesRegex(InterruptedError, "before commit"):
            self.change()
        self.assertEqual(self.raw.checkpoint(OWNER), self.initial)
        with self.assertRaises(ValueError):
            self.read(self.initial)

    def test_only_matching_retry_can_commit(self):
        with interrupt_commit(False), self.assertRaises(InterruptedError):
            self.change()
        pending = self.pin.read_bytes()
        for command, item in (("install", local.NFC2), ("install", local.NFC),
                              ("uninstall", local.NFC), ("revoke", local.SIZER)):
            with self.subTest(command=command, provider=item.provider), self.assertRaises(ValueError):
                getattr(self.writer(), command)(OWNER, item)
            self.assertEqual(self.initial, self.raw.checkpoint(OWNER))
            self.assertEqual(pending, self.pin.read_bytes())
        with self.assertRaises(ValueError):
            self.writer().finish(OWNER)
        self.assertTrue(self.change())
        latest = self.raw.checkpoint(OWNER)
        self.assertEqual(self.pin.read_bytes(), latest.encode())
        self.assertFalse(self.read(latest).discover(OWNER, provider=local.NFC.provider))

    def test_commit_recovered_without_new_revision(self):
        with interrupt_commit(True), self.assertRaises(InterruptedError):
            self.change()
        latest = self.raw.checkpoint(OWNER)
        for caller, before in ((OWNER, latest), (Principal("other", OWNER.space), self.initial)):
            with self.assertRaises(ValueError):
                self.writer(before).finish(caller)
        with self.assertRaises(ValueError):
            self.read(latest)
        self.assertEqual(self.writer().finish(OWNER), latest)
        self.assertEqual(self.read(latest).checkpoint(OWNER), latest)
        with self.assertRaises(ValueError):
            self.change()
        self.assertFalse(self.writer(latest).revoke(OWNER, local.NFC))
        self.assertEqual(self.raw.checkpoint(OWNER), latest)

    def test_same_revision_fork_is_not_confirmed(self):
        with interrupt_commit(True), self.assertRaises(InterruptedError):
            self.change()
        pending = self.pin.read_bytes()
        self.restore_files()
        fork = anchored.AnchoredCatalog(self.db, self.generation, **self.options)
        fork.install(OWNER, local.NFC2)
        with self.assertRaises(ValueError):
            self.writer().finish(OWNER)
        self.assertEqual(self.pin.read_bytes(), pending)
        with self.assertRaises(ValueError):
            self.read(fork.checkpoint(OWNER))

    def test_delayed_confirmation_cannot_replace_another_intent(self):
        with interrupt_commit(True), self.assertRaises(InterruptedError):
            self.change()
        latest = self.writer().finish(OWNER)
        with interrupt_commit(True), self.assertRaises(InterruptedError):
            self.writer(latest).install(OWNER, local.NFC2)
        pending = self.pin.read_bytes()
        with self.assertRaises(ValueError):
            self.writer().finish(OWNER)
        self.assertEqual(self.pin.read_bytes(), pending)
        current = self.writer(latest).finish(OWNER)
        self.assertEqual(self.read(current).resolve(OWNER, "normalize").version, 2)

    def test_corrupted_intent_never_authorizes_replay(self):
        with interrupt_commit(False), self.assertRaises(InterruptedError):
            self.change()
        intent = self.pin.read_bytes()
        for data in (b"", intent[:64], intent[1:], intent[:-1] + b"x", intent + b"!"):
            self.pin.write_bytes(data)
            with self.assertRaises(ValueError):
                self.change()
            with self.assertRaises(ValueError):
                self.read(self.initial)
            self.assertEqual(self.pin.read_bytes(), data)
            self.assertEqual(self.raw.checkpoint(OWNER), self.initial)

    def test_failed_directory_sync_requires_sync_on_replay(self):
        from s90_lanes.capability import host_catalog_writer as host
        with patch.object(host.os, "fsync", side_effect=[None, OSError("directory")]):
            with self.assertRaises(ValueError):
                self.change()
        self.assertNotEqual(self.pin.read_bytes(), self.initial.encode())
        self.assertEqual(self.raw.checkpoint(OWNER), self.initial)
        with patch.object(host.os, "fsync", side_effect=OSError("still unavailable")):
            with self.assertRaises(ValueError):
                self.change()
        self.assertEqual(self.raw.checkpoint(OWNER), self.initial,
                         "retry committed without syncing the pending record")
        self.assertTrue(self.change())

    def test_stale_writer_never_edits_an_unconfirmed_predecessor(self):
        self.change()
        self.restore_files()
        with patch.object(local, "_commit_revision", wraps=local._commit_revision) as update:
            with self.assertRaises(ValueError):
                self.change()
            update.assert_not_called()

    def test_uninstall_replay_validates_version_and_does_not_downgrade(self):
        with interrupt_commit(False), self.assertRaises(InterruptedError):
            self.writer().uninstall(OWNER, local.NFC)
        with self.assertRaises(ValueError):
            self.writer().uninstall(OWNER, local.NFC2)
        self.writer().uninstall(OWNER, local.NFC)
        latest = self.raw.checkpoint(OWNER)
        self.assertFalse(self.read(latest).discover(OWNER, provider=local.NFC.provider))
        self.assertTrue(self.writer(latest).install(OWNER, local.NFC2))
        latest = self.raw.checkpoint(OWNER)
        with self.assertRaises(ValueError):
            self.writer(latest).uninstall(OWNER, local.NFC)
        with self.assertRaises(ValueError):
            self.writer(latest).install(OWNER, local.NFC)
        self.assertEqual(self.read(latest).resolve(OWNER, "normalize").version, 2)

    def test_invalid_paths_do_not_create_or_overwrite_files(self):
        from os import mkfifo
        real = self.pin.with_name("original")
        self.pin.replace(real)
        for create in (lambda: None, lambda: self.pin.symlink_to(real),
                       lambda: self.pin.hardlink_to(real), lambda: mkfifo(self.pin)):
            create()
            with self.assertRaises(ValueError):
                self.change()
            self.pin.unlink(missing_ok=True)
            self.assertEqual(self.raw.checkpoint(OWNER), self.initial)
            self.assertEqual(real.read_bytes(), self.initial.encode())
        for path in self.paths:
            for suffix in ("", "-journal", "-wal", "-shm"):
                with self.assertRaises(ValueError):
                    HostCatalogWriter(self.db, self.generation, **self.options, expected=self.initial,
                                      checkpoint_path=path.with_name(path.name + suffix))

    def test_unknown_request_and_wrong_actor_keep_authority_and_approval(self):
        action = self.prepare(False)
        host = self.writer()
        self.assertFalse(hasattr(host, "execute"))
        for item in (local.NFKC, "normalize", object()):
            with self.assertRaises(ValueError):
                host.install(OWNER, item)
        with self.assertRaises(ValueError):
            host.revoke(Principal(OWNER.actor, "foreign"), local.NFC)
        for expected in ("", "z"*64, 10, self.initial.encode(), "0"*64):
            with self.assertRaises(ValueError):
                self.writer(expected).revoke(OWNER, local.NFC)
        self.assertFalse(host.install(OWNER, local.NFC))
        self.assertEqual(self.pin.read_bytes(), self.initial.encode())
        self.assertEqual(action(), dict(units=3, fits=True))

    def test_publication_failure_leaves_no_temporary_or_partial_file(self):
        from s90_lanes.capability import host_catalog_writer as host
        original = set(self.pin.parent.iterdir())
        for site in ((host.os, "fsync"), (Path, "replace")):
            with patch.object(*site, side_effect=OSError("interrupted")), self.assertRaises(ValueError):
                self.change()
            self.assertEqual(set(self.pin.parent.iterdir()), original)
            self.assertEqual(self.pin.read_bytes(), self.initial.encode())
            self.assertEqual(self.read(self.initial).checkpoint(OWNER), self.initial)

    def test_commit_with_confirmation_sync_failure_must_be_reconciled(self):
        from s90_lanes.capability import host_catalog_writer as host
        with patch.object(host.os, "fsync", side_effect=[None, None, OSError("file")]):
            with self.assertRaises(ValueError):
                self.change()
        current = self.raw.checkpoint(OWNER)
        self.assertNotEqual(current, self.initial)
        with self.assertRaises(ValueError):
            self.read(current)
        with self.assertRaises(ValueError):
            self.change()
        self.assertEqual(self.writer().finish(OWNER), current)
        self.assertEqual(self.raw.checkpoint(OWNER), current)
