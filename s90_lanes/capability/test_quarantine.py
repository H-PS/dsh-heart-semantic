"""Durable unknown-step contract for the local, data-only simulator."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import multiprocessing
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from . import api, quarantine
from .benchmark_replan import BASE, SIDE, CASES
from .benchmark_restart import fresh, observe
from .quarantine import Quarantine, RecoveryError
from .runtime import ToolRuntime


def _race(path, generation, barrier, outcomes):
    lab = fresh(path, generation)
    request = lab.prepare("concurrent", BASE)
    with patch.object(api, "_mock_call", side_effect=TimeoutError()) as calls:
        barrier.wait(15)
        try:
            status = lab.tools.simulate(*request).status
        except ValueError as error:
            if str(error) != "prior matching operation unresolved":
                raise
            status = "blocked"
        outcomes.put((status, calls.call_count))


def _interrupt(path, generation, crash):
    """Child exits without context-manager cleanup or a normal Python shutdown."""
    lab = fresh(path, generation)
    initial = lab.prepare("first", BASE)
    original = api._mock_call
    mark = quarantine._Batch.mark

    def stop(handle, *args, **kwargs):
        if crash == "inside" and handle.capability.name == "process":
            os._exit(65)
        return original(handle, *args, **kwargs)

    def transition(batch, index):
        if index == 1 and crash == "before_commit":
            # Interrupt the transaction that would replace local by process.
            def before(sql):
                if sql == "COMMIT":
                    os._exit(65)
            batch.db.set_trace_callback(before)
        mark(batch, index)
        if ((index == 1 and crash == "after_commit")
                or (index is None and crash == "after_clear")):
            os._exit(65)

    with patch.object(api, "_mock_call", stop), patch.object(quarantine._Batch, "mark", transition):
        lab.tools.simulate(*initial)


class QuarantineTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Quarantine.provision(self.root / "模拟 #.db")

    def ready(self, request=BASE, store=None):
        store = store or self.store
        lab = fresh(store.path, store.generation)
        return lab.tools, lab.prepare("new", request)

    def blocked(self, request=BASE, error=ValueError, store=None):
        tools, args = self.ready(request, store)
        with patch.object(api, "_mock_call") as calls:
            with self.assertRaises(error) as caught:
                tools.simulate(*args)
            if error is ValueError:
                self.assertIn("unresolved", str(caught.exception))
            calls.assert_not_called()
        self.assertEqual(tools.inspect(args[0], args[1].ticket).status, "confirmed")

    def success(self, request=BASE, store=None):
        tools, args = self.ready(request, store)
        with patch.object(api, "_mock_call", wraps=api._mock_call) as calls:
            receipt = tools.simulate(*args)
            self.assertEqual(receipt.status, "simulated_only")
            self.assertFalse(receipt.executed)
            self.assertIs(tools.simulate(*args), receipt)
            self.assertEqual(calls.call_count, len(args[2]))

    def test_replanned_dependencies_checked_before_any_prefix(self):
        for name, (failure, before, after, expected) in CASES.items():
            with self.subTest(name=name):
                result, _, _ = observe(self.root / name, "durable", failure, before, after)
                self.assertEqual(result["blocked"], expected)
                self.assertEqual(result["retry"] == 0, expected)

    def test_unexpected_failure_keeps_only_current_step_and_previous_unknowns(self):
        original = api._mock_call

        def stop(handle, *args, **kwargs):
            if handle.capability.name == "write":
                raise RuntimeError("mock interruption")
            return original(handle, *args, **kwargs)

        requests = [replace(BASE, topic=f"fictional_detail_{n}") for n in range(3)]
        for request in requests:
            tools, args = self.ready(request)
            with patch.object(api, "_mock_call", stop):
                with self.assertRaisesRegex(RuntimeError, "mock interruption"):
                    tools.simulate(*args)
            saved = tools.inspect(args[0], args[1].ticket)
            self.assertEqual((saved.status, saved.attempted, len(saved.completed)), ("unknown", 3, 2))
            self.assertIs(tools.simulate(*args), saved)
            self.success(replace(request, goal="outline"))
        self.success()
        for request in requests:
            self.blocked(request)
        for file in self.root.iterdir():
            self.assertNotIn(b"fictional_detail", file.read_bytes())

    def test_recovery_never_auto_provisions_or_renews_grants(self):
        with self.assertRaises(FileExistsError):
            Quarantine.provision(self.store.path)
        with self.assertRaises(ValueError):
            Quarantine(self.store.path, "invalid")
        old, args = self.ready()
        with self.assertRaises(ValueError):
            ToolRuntime(old._manager, quarantine=True)
        new, _ = self.ready()
        with self.assertRaisesRegex(ValueError, "ticket"):
            new.simulate(*args)
        self.store.path.unlink()
        self.blocked(error=RecoveryError)
        self.assertFalse(self.store.path.exists())
        other = Quarantine.provision(self.store.path)
        self.blocked(error=RecoveryError)
        self.success(store=other)

    def test_damaged_or_incompatible_snapshot_never_dispatches(self):
        for i, query in enumerate((
            "DELETE FROM unresolved",
            "UPDATE unresolved SET data=zeroblob(16)",
            "UPDATE unresolved SET data=zeroblob(1000000)",
            "UPDATE unresolved SET checksum=zeroblob(32)",
            "CREATE TABLE unexpected(id INTEGER)",
            "PRAGMA journal_mode=WAL",
        )):
            with self.subTest(query=query):
                store = Quarantine.provision(self.root / str(i))
                with closing(sqlite3.connect(store.path, isolation_level=None)) as db:
                    db.execute(query).fetchall()
                self.blocked(error=RecoveryError, store=store)
        self.store.path.write_bytes(b"wrong file")
        self.blocked(error=RecoveryError)

    def test_full_store_does_not_evict_or_send(self):
        with patch.object(quarantine, "_LIMIT", 2):
            for topic in ("first", "second"):
                tools, args = self.ready(replace(BASE, topic=topic))
                with patch.object(api, "_mock_call", side_effect=TimeoutError()):
                    self.assertEqual(tools.simulate(*args).status, "unknown")
            self.blocked(error=RecoveryError)
            for topic in ("first", "second"):
                self.blocked(replace(BASE, topic=topic))

    def test_pending_marker_write_or_clear_fault_preserves_completed_observations(self):
        original = quarantine._Batch.mark
        for index, completed in ((0, 0), (1, 1), (2, 2), (None, 3)):
            with self.subTest(index=index):
                store = Quarantine.provision(self.root / str(index))
                tools, args = self.ready(store=store)

                def stop(batch, at):
                    if at == index:
                        raise sqlite3.OperationalError("interrupted update")
                    original(batch, at)

                with patch.object(quarantine._Batch, "mark", stop), patch.object(
                        api, "_mock_call", wraps=api._mock_call) as calls:
                    with self.assertRaises(RecoveryError):
                        tools.simulate(*args)
                    saved = tools.inspect(args[0], args[1].ticket)
                    self.assertEqual((saved.attempted, len(saved.completed)), (completed, completed))
                    if completed:
                        self.assertEqual(saved.status, "unknown")
                        self.assertIs(tools.simulate(*args), saved)
                    else:
                        self.assertEqual(saved.status, "confirmed")
                    self.assertEqual(calls.call_count, completed)
                if completed:
                    self.blocked(SIDE, store=store)
                else:
                    self.success(store=store)

    def test_distinct_managers_concurrently_preflight_one_unknown(self):
        barrier = Barrier(8)

        def dispatch(_):
            tools, args = self.ready()
            barrier.wait(10)
            try:
                return tools.simulate(*args).status
            except ValueError as exc:
                self.assertIn("unresolved", str(exc))
                return "blocked"

        with ThreadPoolExecutor(8) as pool, patch.object(
                api, "_mock_call", side_effect=TimeoutError()) as calls:
            outcomes = list(pool.map(dispatch, range(8)))
            self.assertCountEqual(outcomes, ["unknown"] + ["blocked"] * 7)
            self.assertEqual(calls.call_count, 1)

    def test_exclusive_lock_held_across_marker_commits(self):
        with closing(sqlite3.connect(self.store.path, timeout=0)) as competitor:
            with self.store.batch((b"a" * 32, b"b" * 32)) as batch:
                for index in (0, 1, None):
                    batch.mark(index)
                    with self.assertRaises(sqlite3.OperationalError) as failure:
                        competitor.execute("BEGIN EXCLUSIVE")
                    self.assertEqual(failure.exception.sqlite_errorcode, sqlite3.SQLITE_BUSY)
            competitor.execute("BEGIN EXCLUSIVE")

    def test_concurrent_processes_cannot_repeat_unknown_dispatch(self):
        context = multiprocessing.get_context("spawn")
        workers = 4
        barrier = context.Barrier(workers)
        outcomes = context.Queue()
        self.addCleanup(outcomes.close)
        children = []
        try:
            for _ in range(workers):
                child = context.Process(target=_race, args=(
                    self.store.path, self.store.generation, barrier, outcomes))
                child.start()
                children.append(child)
            for child in children:
                child.join(timeout=20)
                self.assertEqual(child.exitcode, 0)
            results = [outcomes.get(timeout=2) for _ in children]
            self.assertCountEqual(results, [("unknown", 1)] + [("blocked", 0)] * (workers - 1))
        finally:
            for child in children:
                if child.is_alive():
                    child.kill()
                    child.join()
                child.close()
        self.blocked()
        self.success(replace(BASE, topic="independent"))

    def test_abrupt_child_exit_preserves_last_committed_marker_only(self):
        for crash in ("inside", "before_commit", "after_commit", "after_clear"):
            with self.subTest(crash=crash):
                store = Quarantine.provision(self.root / crash)
                child = multiprocessing.get_context("spawn").Process(
                    target=_interrupt, args=(store.path, store.generation, crash))
                child.start()
                child.join(timeout=15)
                if child.is_alive():
                    child.kill()
                    child.join()
                    self.fail("child did not reach the selected interruption point")
                self.assertEqual(child.exitcode, 65)
                child.close()
                if crash == "after_clear":
                    self.success(store=store)
                    continue
                self.blocked(SIDE, store=store)
                prefix = replace(BASE, goal="local_note")
                if crash == "before_commit":
                    self.blocked(prefix, store=store)
                else:
                    self.success(prefix, store=store)
                self.success(replace(BASE, topic="independent"), store=store)
