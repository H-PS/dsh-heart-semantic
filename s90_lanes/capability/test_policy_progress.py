"""Restores of either local policy file must never refill an approved plan."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import api
from .quarantine import RecoveryError
from .shared_policy import PolicyStore
from .test_shared_policy import Client, OWNER


class PolicyProgress(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.path = root / "book"
        independent = root / "progress"
        independent.mkdir()
        self.progress = independent / "record"
        self.store = PolicyStore.provision(self.path, progress=self.progress)
        self.owner = Client(self.store).join(initial=True)
        self.peer = Client(self.store).join()
        self.approval = self.peer.prepare("pending")
        self.old = self.path.read_bytes()

    def test_old_consumption_cannot_refill_the_tail(self):
        first = self.owner.prepare()
        receipt = self.owner.invoke(first)
        self.assertEqual(receipt.attempted, 2)
        latest = self.path.read_bytes()
        self.path.write_bytes(self.old)
        with patch.object(api, "_mock_call", wraps=api._mock_call) as calls:
            with self.assertRaisesRegex(RecoveryError, "progress"):
                self.peer.invoke(self.approval)
            self.assertEqual(calls.call_count, 0)
            with self.assertRaises(RecoveryError):
                self.owner.invoke(first)
            self.assertIs(self.owner.rt.inspect(OWNER, first.ticket), receipt)
            self.assertEqual(self.owner.rt.policy_for(OWNER, first.ticket)[1].revision, 1)
            self.path.write_bytes(latest)
            self.assertIs(self.owner.invoke(first), receipt)
            with self.assertRaisesRegex(ValueError, "budget"):
                self.peer.invoke(self.approval)
            calls.assert_not_called()
            self.assertEqual(self.peer.rt.inspect(OWNER, self.approval.ticket).attempted, 0)

    def test_same_length_release_rollback_stays_closed(self):
        a = self.owner
        a.rt.configure(a.write, revision=2, audience=(), limit=1)
        self.assertEqual(self.path.stat().st_size, len(self.old))
        self.path.write_bytes(self.old)
        with self.assertRaisesRegex(RecoveryError, "progress"):
            self.peer.invoke(self.approval)
        with self.assertRaises(RecoveryError):
            Client(self.store).join()
        with self.assertRaises(RecoveryError):
            a.rt.configure(a.write, revision=3, audience=(OWNER,), limit=3)

    def test_progress_rollback_neither_advances_nor_clears_the_book(self):
        old = self.progress.read_bytes()
        self.owner.invoke(self.owner.prepare())
        latest = self.progress.read_bytes()
        spent = self.path.read_bytes()
        self.progress.write_bytes(old)
        with self.assertRaisesRegex(RecoveryError, "progress"):
            self.peer.counts()
        with self.assertRaises(RecoveryError):
            self.peer.prepare("later")
        self.assertEqual(self.path.read_bytes(), spent)
        self.assertEqual(self.progress.read_bytes(), old)
        self.progress.write_bytes(latest)
        self.assertEqual(self.peer.counts(), (1, 1))

    def test_new_and_old_formats_cannot_be_interchanged(self):
        legacy = PolicyStore(self.path, self.store.generation)
        with self.assertRaises(RecoveryError):
            Client(legacy).join()
        plain = PolicyStore.provision(self.path.with_name("plain"))
        client = Client(plain).join(initial=True)
        with self.assertRaises(RecoveryError):
            Client(PolicyStore(plain.path, plain.generation, self.progress)).join()
        self.assertEqual(client.counts(), (0, 0))
        with self.assertRaises(FileExistsError):
            PolicyStore.provision(self.path, progress=self.progress.with_name("new"))
        self.assertFalse(self.progress.with_name("new").exists())

    def test_progress_lost_replaced_or_linked_is_not_adopted(self):
        saved = self.progress.with_name("saved")
        self.progress.rename(saved)
        with self.assertRaises(RecoveryError):
            self.peer.invoke(self.approval)
        self.assertFalse(self.progress.exists())
        self.progress.symlink_to(saved)
        with self.assertRaises(RecoveryError):
            self.peer.counts()
        self.progress.unlink()
        self.progress.hardlink_to(self.path)
        with self.assertRaises(RecoveryError):
            self.peer.counts()
        self.progress.unlink()
        other = PolicyStore.provision(self.path.with_name("other"), progress=self.progress)
        Client(other).join(initial=True)
        with self.assertRaises(RecoveryError):
            self.peer.invoke(self.approval)
        saved.replace(self.progress)
        self.assertEqual(self.peer.invoke(self.approval).attempted, 2)

    def test_bad_or_missing_progress_record_and_unexpected_schema(self):
        good = self.progress.read_bytes()
        for sql in ("DELETE FROM latest", "UPDATE latest SET stamp=zeroblob(32)",
                    "CREATE TABLE extra(x)", "PRAGMA journal_mode=WAL"):
            with self.subTest(action=sql):
                self.progress.write_bytes(good)
                with closing(sqlite3.connect(self.progress)) as db:
                    db.execute(sql).fetchall()
                    db.commit()
                with self.assertRaises(RecoveryError):
                    self.peer.invoke(self.approval)
                self.assertEqual(self.path.read_bytes(), self.old)
        self.progress.write_bytes(good)
        self.assertEqual(self.peer.counts(), (0, 0))

    def test_creation_conflict_does_not_strand_a_new_primary(self):
        new = self.path.with_name("unused")
        good = self.progress.read_bytes()
        with self.assertRaises(FileExistsError):
            PolicyStore.provision(new, progress=self.progress)
        self.assertEqual(self.progress.read_bytes(), good)
        self.assertFalse(new.exists())
        with self.assertRaises(FileNotFoundError):
            PolicyStore.provision(new, progress=self.progress.parent / "missing" / "file")
        self.assertFalse(new.exists())
        with self.assertRaises(ValueError):
            PolicyStore.provision(new, progress=new)
        self.assertFalse(new.exists())
        book = PolicyStore.provision(new, progress=self.progress.with_name("unused"))
        self.assertEqual(Client(book).join(initial=True).counts(), (0, 0))

    def test_databases_cannot_be_each_others_sqlite_files(self):
        root = self.path.parent
        for suffix in ("-journal", "-wal", "-shm"):
            for reverse in (False, True):
                with self.subTest(suffix=suffix, reverse=reverse):
                    base = root / "fresh"
                    other = self.progress.parent / ".." / ("fresh" + suffix)
                    first, second = (other, base) if reverse else (base, other)
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        PolicyStore(first, self.store.generation, second)
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        PolicyStore.provision(first, progress=second)
                    self.assertFalse(first.exists())
                    self.assertFalse(second.exists())
        valid = PolicyStore.provision(root / "fresh", progress=root / "fresh-journal.2")
        self.assertEqual(Client(valid).join(initial=True).counts(), (0, 0))

    def test_creation_preserves_neighbouring_files(self):
        for mode in ("single", "book", "progress"):
            for suffix in ("-journal", "-wal", "-shm"):
                with self.subTest(mode=mode, suffix=suffix), TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    book, record = root / "first", root / "second"
                    base = record if mode == "progress" else book
                    neighbour = root / (base.name + suffix)
                    neighbour.write_bytes(b"unrelated")
                    with self.assertRaises(FileExistsError):
                        PolicyStore.provision(book, progress=None if mode == "single" else record)
                    self.assertEqual(list(root.iterdir()), [neighbour])
                    self.assertEqual(neighbour.read_bytes(), b"unrelated")

    def test_existing_book_owns_its_journal_names(self):
        root = self.path.parent
        link = root / "alias"
        link.symlink_to(root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "overlap"):
            PolicyStore.provision(root / "unused", progress=link / "unused-wal")
        for suffix in ("-journal", "-wal", "-shm"):
            name = link / (self.path.name + suffix)
            with self.assertRaises(FileExistsError):
                PolicyStore.provision(root / "extra", progress=name)
            self.assertFalse(name.exists())
            self.assertFalse((root / "extra").exists())
        self.assertEqual(self.path.read_bytes(), self.old)
        self.assertEqual(self.peer.counts(), (0, 0))

    def test_dual_restore_is_a_measured_limit(self):
        # The host must keep progress outside restores of the primary file.
        old_progress = self.progress.read_bytes()
        self.owner.invoke(self.owner.prepare())
        self.path.write_bytes(self.old)
        self.progress.write_bytes(old_progress)
        self.assertEqual(self.peer.invoke(self.approval).attempted, 2)

    def test_interrupted_pair_commit_or_mock_never_splits_the_books(self):
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        for event, code, charged in (("UPDATE PROGRESS.LATEST", 71, 0), ("COMMIT", 72, 0),
                                     ("mock", 73, 1)):
            with self.subTest(event=event):
                child = ctx.Process(target=_exit_at, args=(self.store, event, code))
                child.start()
                try:
                    child.join(25)
                    self.assertEqual(child.exitcode, code)
                finally:
                    if child.is_alive():
                        child.terminate()
                    child.join()
                    child.close()
                self.assertEqual(self.peer.counts(), (charged, charged))
        with self.assertRaisesRegex(ValueError, "budget"):
            self.peer.invoke(self.approval)

    def test_failed_quarantine_refund_commits_the_same_stamp(self):
        from .quarantine import Quarantine, _Batch
        q = Quarantine.provision(self.path.with_name("quarantine"))
        client = Client(self.store, quarantine=q).join()
        approval = client.prepare()
        with patch.object(_Batch, "mark", side_effect=OSError), self.assertRaises(OSError):
            client.invoke(approval)
        self.assertEqual(self.owner.counts(), (0, 0))
        self.assertEqual(client.invoke(approval).attempted, 2)
        self.assertEqual(self.peer.counts(), (1, 1))

    def test_recheck_after_local_validation_catches_an_intervening_restore(self):
        from .shared_policy import SharedRuntime
        first = self.owner.prepare()
        self.owner.invoke(first)
        dispatch = SharedRuntime._dispatch

        def restored(runtime, *args):
            self.path.write_bytes(self.old)
            return dispatch(runtime, *args)

        with patch.object(SharedRuntime, "_dispatch", restored), patch.object(
                api, "_mock_call") as calls:
            with self.assertRaisesRegex(RecoveryError, "progress"):
                self.peer.invoke(self.approval)
            calls.assert_not_called()

    def test_while_mocking_both_files_remain_exclusive(self):
        original = api._mock_call

        def probe(*args, **kwargs):
            for path in (self.path, self.progress):
                with closing(sqlite3.connect(path, timeout=0)) as other:
                    with self.assertRaisesRegex(sqlite3.OperationalError, "locked"):
                        other.execute("BEGIN IMMEDIATE")
            return original(*args, **kwargs)

        with patch.object(api, "_mock_call", probe):
            self.assertEqual(self.peer.invoke(self.approval).attempted, 2)


def _exit_at(store, event, code):
    import os
    from .shared_policy import _Snapshot
    client = Client(store).join()
    approval = client.prepare()
    save = _Snapshot.save

    def trace(statement):
        if statement.upper().startswith(event):
            os._exit(code)

    def before(snapshot):
        snapshot.db.set_trace_callback(trace)
        save(snapshot)

    def inside(*args, **kwargs):
        if event == "mock":
            os._exit(code)
        raise AssertionError("missed precommit interruption")

    with patch.object(_Snapshot, "save", before), patch.object(api, "_mock_call", inside):
        client.invoke(approval)
