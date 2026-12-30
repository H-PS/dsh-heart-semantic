"""Cancellation of unreserved provider attempts, not of observed effects."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.gateway import Gateway, ProviderResult, ProviderSpec


class GatewayStopTests(TestCase):
    def setUp(self):
        self.gateway = Gateway()
        self.request = dict(operation="op", scope="thread", input_digest=sha256(b"op").hexdigest(),
                            requested_units=5)
        self.route = ("first", "second", "last")
        self.calls = []

    def register(self, name, reply):
        def adapter(request):
            self.calls.append(name)
            return reply(request) if callable(reply) else reply
        self.gateway.register(ProviderSpec(name, 1, 5, 25), adapter)

    def submit(self):
        return self.gateway.submit(**self.request, providers=self.route)

    def test_stop_between_admission_and_first_reservation(self):
        self.register("first", ProviderResult("completed", 1, True, 1))
        dispatch = self.gateway._dispatch
        accepted = []

        def after_admission(request, route, approved):
            accepted.append(self.gateway.stop_remaining(**request))
            return dispatch(request, route, approved)

        with patch.object(self.gateway, "_dispatch", after_admission):
            receipt = self.submit()
        self.assertEqual(accepted, [True])
        self.assertEqual(receipt["blocked_fallbacks"], list(self.route))
        self.assertEqual((receipt["status"], receipt["calls"], receipt["used_units"], receipt["cost_units"]),
                         ("cancelled", 0, 0, None))
        self.assertEqual(self.calls, [])
        self.assertEqual(self.submit(), receipt)

    def test_concurrent_stop_has_one_winner_and_cannot_stop_other_operation(self):
        accepted = []

        def primary(request):
            if request["operation"] == "op":
                with ThreadPoolExecutor(4) as pool:
                    tasks = [pool.submit(self.gateway.stop_remaining, **request) for _ in range(8)]
                    accepted.extend(task.result(timeout=2) for task in tasks)
            return ProviderResult("failed", 1, True, 1)

        self.register("first", primary)
        self.register("second", ProviderResult("completed", 1, True, 1))
        receipt = self.submit()
        self.assertEqual(sorted(accepted), [False] * 7 + [True])
        self.assertEqual(receipt["blocked_fallbacks"], ["second", "last"])
        other = self.gateway.submit(**dict(self.request, operation="other"), providers=self.route)
        self.assertEqual(other["status"], "degraded")
        self.assertNotIn("blocked_fallbacks", other)
        self.assertEqual(self.calls, ["first", "first", "second"])

    def test_last_reservation_cannot_be_recalled(self):
        accepted = []

        def last(request):
            accepted.append(self.gateway.stop_remaining(**request))
            return ProviderResult("completed", 2, True, 7)

        self.register("last", last)
        result = self.submit()
        self.assertEqual(accepted, [False])
        self.assertEqual((result["status"], result["calls"], result["cost_units"]), ("degraded", 1, 7))
        self.assertNotIn("blocked_fallbacks", result)

    def test_stop_after_reservation_blocks_only_the_remaining_route(self):
        entered, release = Event(), Event()

        def wait_for_stop(request):
            entered.set()
            if release.wait(5):
                return ProviderResult("failed", 2, True, 3)

        self.register("first", ProviderResult("failed", 1, True, 2))
        self.register("second", wait_for_stop)
        self.register("last", ProviderResult("completed", 4, True, 7))
        with ThreadPoolExecutor(2) as pool:
            future = pool.submit(self.submit)
            try:
                self.assertTrue(entered.wait(5))
                before = self.submit()
                self.assertFalse(self.gateway.cancel("op"))
                self.assertTrue(self.gateway.stop_remaining(**self.request))
                self.assertFalse(self.gateway.stop_remaining(**self.request))
                pending = self.submit()
            finally:
                release.set()
            settled = future.result(timeout=2)
        self.assertEqual(self.calls, ["first", "second"])
        self.assertNotIn("blocked_fallbacks", before)
        self.assertEqual(pending["blocked_fallbacks"], ["last"])
        self.assertEqual((pending["status"], pending["calls"], pending["cost_units"]), ("unknown", 2, None))
        self.assertEqual(settled["blocked_fallbacks"], ["last"])
        self.assertEqual((settled["status"], settled["calls"], settled["used_units"], settled["cost_units"]),
                         ("failed", 2, 3, 5))
        self.assertEqual(self.gateway.usage()["last"], dict(calls=0, units=0))
        self.assertFalse(self.gateway.stop_remaining(**self.request))
        self.assertEqual(self.submit(), settled)

    def test_stop_is_bound_to_the_original_request(self):
        rejected = []

        def primary(request):
            for fields in (dict(scope="other"), dict(input_digest="0" * 64),
                           dict(requested_units=2), dict(requested_units=True)):
                try:
                    self.gateway.stop_remaining(**dict(request, **fields))
                except ContractError:
                    rejected.append(fields)
            return ProviderResult("failed", 1, True, 2)

        self.register("first", primary)
        self.register("second", ProviderResult("completed", 1, True, 1))
        self.assertFalse(self.gateway.stop_remaining(**self.request))
        result = self.submit()
        self.assertEqual(len(rejected), 4)
        self.assertEqual(self.calls, ["first", "second"])
        self.assertEqual(result["status"], "degraded")
        self.assertNotIn("blocked_fallbacks", result)
        self.assertFalse(self.gateway.stop_remaining(**self.request))

    def test_stop_keeps_observed_success_and_unknown_billing(self):
        accepted = []

        def primary(request):
            accepted.append(self.gateway.stop_remaining(**request))
            return ProviderResult("completed", 4, False)

        self.register("first", primary)
        receipt = self.submit()
        self.assertEqual(accepted, [True])
        self.assertEqual(receipt["blocked_fallbacks"], ["second", "last"])
        self.assertEqual((receipt["status"], receipt["provider"], receipt["used_units"],
                          receipt["cost_status"], receipt["cost_units"]),
                         ("completed", "first", 4, "unknown", None))
        self.assertEqual(self.submit(), receipt)

    def test_interruption_leaves_no_live_stop_target(self):
        def interrupt(request):
            raise KeyboardInterrupt

        self.register("first", interrupt)
        with self.assertRaises(KeyboardInterrupt):
            self.submit()
        self.assertFalse(self.gateway.stop_remaining(**self.request))
        receipt = self.submit()
        self.assertEqual((receipt["status"], receipt["calls"], receipt["cost_units"]), ("unknown", 1, None))
        self.assertNotIn("blocked_fallbacks", receipt)
        self.assertEqual(self.calls, ["first"])
