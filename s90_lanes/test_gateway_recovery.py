"""Recovery of a fixed local provider roster under a separate host watermark."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.gateway import ProviderResult, ProviderSpec
from s90_lanes.gateway_recovery import DurableGateway


def request(operation="op", **changes):
    return dict(dict(operation=operation, scope="thread",
                     input_digest=sha256(operation.encode()).hexdigest(),
                     requested_units=5, providers=("first", "second")), **changes)


class RecoveryTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data"
        self.host = Path(tmp.name) / "host"
        self.data.mkdir()
        self.host.mkdir()
        self.calls = []
        self.replies = {}
        self.specs = [ProviderSpec(name, 1, 3, 10) for name in ("first", "second")]

    def start(self, create=False):
        def respond(name, req):
            self.calls.append((name, req["operation"]))
            result = self.replies.get(name, ProviderResult("completed", 4, True, 6))
            return result(req) if callable(result) else result
        return DurableGateway(self.data, self.host,
                              [(spec, lambda req, name=spec.name: respond(name, req))
                               for spec in self.specs], create=create)

    def test_settled_fallback_charged_once_across_two_restarts(self):
        self.replies["first"] = ProviderResult("failed", 1, True, 3)
        with self.start(True) as gateway:
            result = gateway.submit(**request())
            self.assertEqual((result["status"], result["cost_units"]), ("degraded", 9))
        for _ in range(2):
            with self.start() as gateway:
                self.assertEqual(gateway.submit(**request()), result)
                for name in ("first", "second"):
                    self.assertEqual(gateway.usage()[name], dict(calls=1, units=5))
                for mismatch in (dict(scope="other"), dict(requested_units=1),
                                 dict(input_digest="a" * 64)):
                    with self.assertRaises(ContractError):
                        gateway.submit(**request(**mismatch))
        self.assertEqual(self.calls, [("first", "op"), ("second", "op")])

    def test_pending_after_interrupted_fallback_is_never_dispatched_again(self):
        def abort(req):
            raise KeyboardInterrupt
        self.replies.update(first=ProviderResult("failed", 1, True, 1), second=abort)
        with self.start(True) as gateway:
            with self.assertRaises(KeyboardInterrupt):
                gateway.submit(**request())
        self.replies.clear()
        with self.start() as gateway:
            pending = gateway.submit(**request())
            self.assertEqual((pending["status"], pending["calls"]), ("unknown", 2))
            self.assertIsNone(pending["used_units"])
            self.assertIsNone(pending["cost_units"])
            self.assertEqual(pending["attempts"][0]["cost_units"], 1)
            self.assertEqual(gateway.usage()["second"], dict(calls=1, units=5))
            self.assertFalse(gateway.cancel("op"))
        self.assertEqual(len(self.calls), 2)

    def test_precancel_survives_without_a_receipt(self):
        with self.start(True) as gateway:
            self.assertTrue(gateway.cancel("op"))
        with self.start() as gateway:
            cancelled = gateway.submit(**request())
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertIsNone(cancelled["cost_units"])
        with self.start() as gateway:
            self.assertEqual(gateway.submit(**request()), cancelled)
        self.assertEqual(self.calls, [])

    def test_overrun_survives_reopen_and_exhausts_the_budget(self):
        self.replies["first"] = ProviderResult("completed", 6, True, 3)
        with self.start(True) as gateway:
            unknown = gateway.submit(**request())
        with self.start() as gateway:
            self.assertEqual(gateway.usage()["first"], dict(calls=1, units=6))
            self.assertEqual(gateway.submit(**request()), unknown)
            self.assertIsNone(unknown["cost_units"])
            self.assertEqual(gateway.submit(**request("new", providers=["first"]))["status"], "rejected")
        self.assertEqual(len(self.calls), 1)

    def test_stop_survives_interruption_and_pending_result_stays_unknown(self):
        def interrupt(req):
            self.assertTrue(gateway.stop_remaining(**req))
            raise KeyboardInterrupt
        self.replies["first"] = interrupt
        with self.start(True) as gateway:
            with self.assertRaises(KeyboardInterrupt):
                gateway.submit(**request())
        with self.start() as gateway:
            pending = gateway.submit(**request())
            self.assertEqual(pending["blocked_fallbacks"], ["second"])
            self.assertEqual(pending["status"], "unknown")
            fields = request()
            del fields["providers"]
            self.assertFalse(gateway.stop_remaining(**fields))
            self.assertFalse(gateway.cancel("op"))
            self.assertEqual(gateway.usage()["second"]["calls"], 0)

    def test_roster_budget_or_version_drift_rejected_and_live_change_disabled(self):
        with self.start(True) as gateway:
            with self.assertRaises(ContractError):
                gateway.register(ProviderSpec("new", 1, 1, 5), lambda _: None)
        for version, calls, limit in ((2, 3, 10), (1, 4, 10), (1, 3, 11)):
            self.specs[0] = ProviderSpec("first", version, calls, limit)
            with self.assertRaisesRegex(ContractError, "roster"):
                self.start()
        self.assertFalse(self.calls)

    def test_writer_exclusion_missing_or_existing_store_and_closed_handle(self):
        with self.assertRaises(ContractError):
            self.start()
        with self.start(True) as gateway:
            with self.assertRaises(ContractError):
                self.start()
        with self.assertRaises(ContractError):
            self.start(True)
        with self.assertRaises(ContractError):
            gateway.submit(**request())
        with self.start() as other:
            self.assertEqual(other.submit(**request())["status"], "completed")

    def test_diagnostic_text_is_private_and_status_survives(self):
        self.replies["first"] = ProviderResult("failed", 1, False, detail="untrusted-free-text")
        with self.start(True) as gateway:
            failed = gateway.submit(**request())
        self.assertNotIn(b"untrusted-free-text", (self.data / "gateway.jsonl").read_bytes())
        self.assertEqual((failed["cost_status"], failed["status"]), ("unknown", "failed"))
        with self.start() as gateway:
            self.assertEqual(gateway.submit(**request()), failed)
        self.assertEqual(len(self.calls), 1)

    def test_same_length_rewrite_or_old_watermark_refused(self):
        path, pin = self.data / "gateway.jsonl", self.host / "gateway.head"
        with self.start(True) as gateway:
            old = pin.read_bytes()
            gateway.submit(**request())
        data, head = path.read_bytes(), pin.read_bytes()
        changed = data.replace(b'"completed"', b'"cancelled"')
        self.assertNotEqual(changed, data)
        self.assertEqual(len(changed), len(data))
        for raw, mark in ((changed, head), (data, old), (data[:-1], head), (data + b" ", head)):
            path.write_bytes(raw)
            pin.write_bytes(mark)
            with self.assertRaisesRegex(ContractError, "watermark"):
                with self.start():
                    pass

    def test_live_pin_loss_blocks_new_reservation(self):
        with self.start(True) as gateway:
            (self.host / "gateway.head").unlink()
            with self.assertRaises(ContractError):
                gateway.submit(**request())
            self.assertFalse(self.calls)

    def test_replaced_journal_in_callback_blocks_fallback(self):
        def replace_journal(req):
            path = self.data / "gateway.jsonl"
            path.rename(self.data / "old.jsonl")
            path.write_bytes((self.data / "old.jsonl").read_bytes())
            return ProviderResult("failed", 1, True, 2)
        self.replies["first"] = replace_journal
        with self.start(True) as gateway:
            with self.assertRaises(ContractError):
                gateway.submit(**request())
        self.assertEqual(self.calls, [("first", "op")])

    def test_duplicate_precancel_does_not_grow_log(self):
        path = self.data / "gateway.jsonl"
        with self.start(True) as gateway:
            self.assertTrue(gateway.cancel("pending"))
            size = path.stat().st_size
            self.assertTrue(gateway.cancel("pending"))
            self.assertEqual(path.stat().st_size, size)

    def test_failed_sync_stops_writer_without_leaking_temp_file(self):
        from unittest.mock import patch
        import os
        fsync = os.fsync
        syncs = []
        def fail_head(fd):
            syncs.append(fd)
            if len(syncs) == 2:
                raise OSError("no space")
            fsync(fd)
        with self.start(True) as gateway:
            with patch("s90_lanes.gateway_recovery.os.fsync", fail_head):
                with self.assertRaises(ContractError):
                    gateway.submit(**request())
            with self.assertRaises(ContractError):
                gateway.submit(**request("new"))
        self.assertEqual(sorted(p.name for p in self.host.iterdir()), ["gateway.head"])
        self.assertEqual(self.calls, [])
        with self.assertRaisesRegex(ContractError, "watermark"):
            self.start()

    def test_live_same_length_rewrite_blocks_further_calls_and_reads(self):
        with self.start(True) as gateway:
            gateway.submit(**request())
            path = self.data / "gateway.jsonl"
            raw = path.read_bytes().replace(b'"completed"', b'"cancelled"')
            path.write_bytes(raw)
            with self.assertRaises(ContractError):
                gateway.submit(**request("new"))
            with self.assertRaises(ContractError):
                gateway.usage()
        self.assertEqual(len(self.calls), 1)

    def test_invalid_roster_and_host_layout_fail_before_create(self):
        with self.assertRaises(ContractError):
            DurableGateway(self.data, self.data, [(self.specs[0], lambda _: None)], create=True)
        with self.assertRaises(ContractError):
            DurableGateway(self.data, self.host, [], create=True)
        self.specs.append(self.specs[0])
        with self.assertRaises(ContractError):
            self.start(True)
        self.assertFalse(list(self.data.iterdir()))

    def test_stop_and_duplicate_can_interleave_without_releasing_writer(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        entered, release = Event(), Event()

        def wait(req):
            entered.set()
            if release.wait(5):
                return ProviderResult("failed", 3, True, 2)

        self.replies["first"] = wait
        fields = request()
        del fields["providers"]
        with self.start(True) as gateway, ThreadPoolExecutor(4) as pool:
            submission = pool.submit(gateway.submit, **request())
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaises(ContractError):
                    gateway.close()
                with self.assertRaises(ContractError):
                    gateway.stop_remaining(**dict(fields, scope="wrong"))
                pending = pool.submit(gateway.submit, **request()).result(timeout=2)
                self.assertEqual((pending["status"], pending["cost_units"]), ("unknown", None))
                stops = [pool.submit(gateway.stop_remaining, **fields) for _ in range(6)]
                self.assertEqual(sum(f.result(timeout=2) for f in stops), 1)
            finally:
                release.set()
            result = submission.result(timeout=2)
        self.assertEqual(self.calls, [("first", "op")])
        self.assertEqual((result["status"], result["cost_units"]), ("failed", 2))
        with self.start() as gateway:
            self.assertEqual(gateway.submit(**request()), result)
            self.assertEqual(result["blocked_fallbacks"], ["second"])
            self.assertEqual(gateway.submit(**request("other"))["status"], "degraded")

    def test_reserve_failure_before_callback_disables_a_live_writer(self):
        from unittest.mock import patch
        from s90_lanes import gateway_recovery as store
        publish = store._Writer._publish
        attempts = []

        def fail_reservation(writer):
            attempts.append(1)
            if len(attempts) == 2:
                raise OSError("interrupted")
            publish(writer)

        with self.start(True) as gateway:
            with patch.object(store._Writer, "_publish", fail_reservation):
                with self.assertRaises(ContractError):
                    gateway.submit(**request())
            with self.assertRaises(ContractError):
                gateway.cancel("other")
        self.assertEqual(len(attempts), 2)
        self.assertEqual(self.calls, [])
        with self.assertRaisesRegex(ContractError, "watermark"):
            self.start()
