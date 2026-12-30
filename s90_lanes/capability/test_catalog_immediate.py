"""Trusted control plane accepts a reviewed preview for immediate local use."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import sqlite3
from unittest.mock import patch

from . import local_catalog as catalog
from .local_catalog import LocalCatalog, NFC, NFC2, COUNTER, SIZER, provision
from .runtime import Principal
from .test_catalog_watermark import GuardedFixture, OWNER


class ImmediateApprovalTests(GuardedFixture):
    def test_both_databases_exclude_writers_through_the_last_step(self):
        self.writer.install(OWNER, SIZER)
        normal = self.reader.resolve(OWNER, "normalize")
        size = self.reader.resolve(OWNER, "measure")
        inputs = {normal: dict(text="Ａ"), size: dict(limit=1)}
        plan = self.reader.preview(OWNER, ("units",), inputs)
        attempts = []
        original = catalog._call

        def competing_write(handle, args):
            for path in (self.path, self.mark):
                with closing(sqlite3.connect(path, timeout=0)) as peer:
                    with self.assertRaises(sqlite3.OperationalError) as conflict:
                        peer.execute("BEGIN IMMEDIATE")
                    self.assertEqual(conflict.exception.sqlite_errorcode, sqlite3.SQLITE_BUSY)
                    attempts.append((handle, path))
            return original(handle, args)

        with patch.object(catalog, "_call", competing_write):
            self.assertEqual(self.reader.approve_and_execute(OWNER, plan, inputs), dict(units=1))
        self.assertEqual(attempts, [(h, p) for h in (normal, size) for p in (self.path, self.mark)])
        self.writer.revoke(OWNER, NFC)
        self.assertEqual(self.reader.discover(OWNER), (self.reader.resolve(OWNER, "measure"),))

    def test_watermark_checked_once_under_the_same_lock_as_dispatch(self):
        self.writer.install(OWNER, SIZER)
        first = self.reader.resolve(OWNER, "normalize")
        size = self.reader.resolve(OWNER, "measure")
        inputs = {first: dict(text="Ａ🙂"), size: dict(limit=3)}
        plan = self.reader.preview(OWNER, ("units", "fits"), inputs)
        events = []
        original_check, original_call = catalog._check_watermark, catalog._call
        checked = None

        def verify(db):
            nonlocal checked
            original_check(db)
            self.assertTrue(db.in_transaction)
            checked = db
            events.append("check")

        def dispatch(handle, args):
            self.assertTrue(checked.in_transaction)
            events.append((handle.provider, args.copy()))
            return original_call(handle, args)

        with patch.object(catalog, "_check_watermark", verify), patch.object(catalog, "_call", dispatch):
            result = self.reader.approve_and_execute(OWNER, plan, inputs)
        self.assertEqual(result, dict(units=3, fits=True))
        self.assertEqual(events, ["check", ("canonical", dict(text="Ａ🙂")),
                                  ("utf16", dict(limit=3, normalized="Ａ🙂"))])
        self.assertEqual(inputs[size], dict(limit=3))
        self.assertEqual(self.writer.checkpoint(OWNER), self.reader.checkpoint(OWNER))

    def test_separate_approval_cannot_be_spent_by_immediate_path(self):
        plan = self.preview()
        inputs = {plan.steps[0]: dict(text="Ａ")}
        approval = self.reader.approve(OWNER, plan, inputs)
        with patch.object(catalog, "_call", wraps=catalog._call) as calls:
            with self.assertRaises(ValueError):
                self.reader.approve_and_execute(OWNER, plan, inputs)
            calls.assert_not_called()
            self.assertEqual(self.reader.execute(OWNER, plan, approval=approval), dict(normalized="Ａ"))
            with self.assertRaises(ValueError):
                self.reader.approve_and_execute(OWNER, plan, inputs)
            self.assertEqual(calls.call_count, 1)

    def test_exact_steps_inputs_and_principal_before_dispatch(self):
        for manifest in (NFC2, SIZER, COUNTER):
            self.writer.install(OWNER, manifest)
        first = self.reader.resolve(OWNER, "normalize")
        size = self.reader.resolve(OWNER, "measure")
        counter = self.reader.resolve(OWNER, "count")
        exact = {first: dict(text="🙂"), size: dict(limit=1)}
        all_inputs = {**exact, counter: {}}
        plan = self.reader.preview(OWNER, ("points", "units"), all_inputs)
        self.assertEqual(plan.steps, (first, size))
        invoke = self.reader.approve_and_execute
        with patch.object(catalog, "_call", wraps=catalog._call) as calls:
            for bad in (None, {}, {first: exact[first]}, all_inputs,
                        {**exact, first: dict(text="changed")},
                        {**exact, size: dict(limit=True)}, {**exact, size: dict(limit=2)}):
                with self.assertRaises(ValueError):
                    invoke(OWNER, plan, bad)
            for principal in (Principal("reader", "other"), Principal("other", "workspace")):
                with self.assertRaises(ValueError):
                    invoke(principal, plan, exact)
            with self.assertRaises(ValueError):
                self.reopen().approve_and_execute(OWNER, plan, exact)
            calls.assert_not_called()
            self.assertEqual(invoke(OWNER, plan, exact), dict(points=1, units=2))
            with self.assertRaises(ValueError):
                self.reader.approve(OWNER, plan, exact)
            self.assertEqual(calls.call_count, 2)

    def test_ordinary_generation_has_no_host_approval_path(self):
        path = self.path.with_name("ordinary.db")
        ordinary = LocalCatalog(path, provision(path, OWNER, (NFC,)))
        ordinary.install(OWNER, NFC)
        first = ordinary.resolve(OWNER, "normalize")
        inputs = {first: dict(text="Ａ")}
        plan = ordinary.preview(OWNER, ("normalized",), inputs)
        with patch.object(catalog, "_call") as calls, self.assertRaises(ValueError):
            ordinary.approve_and_execute(OWNER, plan, inputs)
        calls.assert_not_called()

    def test_rewind_and_peer_reinstall_retire_the_preview(self):
        plan = self.preview()
        inputs = {plan.steps[0]: dict(text="Ａ")}
        before = self.path.read_bytes()
        self.writer.uninstall(OWNER, self.writer.resolve(OWNER, "normalize"))
        self.writer.install(OWNER, NFC)
        after = self.path.read_bytes()
        with patch.object(catalog, "_call") as calls:
            for snapshot in (before, after):
                self.path.write_bytes(snapshot)
                with self.assertRaises(ValueError):
                    self.reader.approve_and_execute(OWNER, plan, inputs)
                calls.assert_not_called()
        fresh = self.preview()
        self.writer.revoke(OWNER, NFC)
        with patch.object(catalog, "_call") as calls, self.assertRaises(ValueError):
            self.reader.approve_and_execute(OWNER, fresh, {fresh.steps[0]: dict(text="Ａ")})
        calls.assert_not_called()

    def test_deadline_before_approval_or_before_second_step_retires_the_preview(self):
        self.writer.install(OWNER, SIZER)
        first = self.reader.resolve(OWNER, "normalize")
        size = self.reader.resolve(OWNER, "measure")
        inputs = {first: dict(text="Ａ"), size: dict(limit=1)}
        with patch.object(catalog.time, "monotonic_ns", return_value=1) as now:
            for after_first in (False, True):
                now.return_value = 1
                plan = self.reader.preview(OWNER, ("units",), inputs, valid_for_s=1)
                original = catalog._call

                def expire(handle, args):
                    now.return_value = 10**9 + 1
                    return original(handle, args)

                now.return_value = 10**9 if after_first else 10**9 + 1
                with patch.object(catalog, "_call", side_effect=expire) as calls:
                    with self.assertRaises(ValueError):
                        self.reader.approve_and_execute(OWNER, plan, inputs)
                    now.return_value = 1
                    with self.assertRaises(ValueError):
                        self.reader.approve_and_execute(OWNER, plan, inputs)
                    self.assertEqual(calls.call_count, int(after_first))

    def test_failed_dispatch_cannot_be_reapproved_or_retried(self):
        plan = self.preview()
        inputs = {plan.steps[0]: dict(text="Ａ")}
        with patch.object(catalog, "_call", return_value={}) as calls:
            for _ in range(2):
                with self.assertRaises(ValueError):
                    self.reader.approve_and_execute(OWNER, plan, inputs)
            with self.assertRaises(ValueError):
                self.reader.approve(OWNER, plan, inputs)
            self.assertEqual(calls.call_count, 1)

    def test_only_one_concurrent_consumer_can_win_across_both_paths(self):
        plan = self.preview()
        inputs = {plan.steps[0]: dict(text="Ａ")}

        def consume(i):
            try:
                if i % 2:
                    return self.reader.approve_and_execute(OWNER, plan, inputs)
                approval = self.reader.approve(OWNER, plan, inputs)
                return self.reader.execute(OWNER, plan, approval=approval)
            except ValueError:
                return None

        with patch.object(catalog, "_call", wraps=catalog._call) as calls, ThreadPoolExecutor(4) as pool:
            results = list(pool.map(consume, range(8)))
            self.assertCountEqual(results, [None] * 7 + [dict(normalized="Ａ")])
            self.assertEqual(calls.call_count, 1)
