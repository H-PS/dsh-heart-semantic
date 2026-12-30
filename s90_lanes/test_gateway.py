"""Gateway contract tests use local adapters only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.gateway import Gateway, ProviderResult, ProviderSpec


def digest(text):
    return sha256(text.encode()).hexdigest()


class GatewayTests(TestCase):
    def setUp(self):
        self.gateway = Gateway()
        self.calls = []

    def register(self, name, fn, *, version=1, max_calls=10, max_units=100):
        self.gateway.register(ProviderSpec(name, version, max_calls, max_units), fn)

    def submit(self, operation="op", providers=("primary",), units=5):
        return self.gateway.submit(operation=operation, scope="thread",
                                   input_digest=digest(operation), requested_units=units,
                                   providers=providers)

    def test_completion_is_idempotent_and_cost_is_observable(self):
        def adapter(request):
            self.calls.append(request)
            return ProviderResult("completed", 4, True, 7, "ok")

        self.register("primary", adapter)
        first = self.submit()
        second = self.submit()
        self.assertEqual(first, second)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual((first["status"], first["calls"], first["cost_status"], first["cost_units"]),
                         ("completed", 1, "known", 7))
        self.assertEqual(dict(self.gateway.usage()["primary"]), {"calls": 1, "units": 5})
        with self.assertRaises(ContractError):
            self.gateway.submit(operation="op", scope="thread", input_digest=digest("changed"),
                                requested_units=5, providers=("primary",))

    def test_failure_falls_back_once_and_marks_degraded(self):
        def fail(request):
            self.calls.append(("first", request))
            return ProviderResult("failed", 1, True, 1, "temporary")

        def succeed(request):
            self.calls.append(("second", request))
            return ProviderResult("completed", 4, True, 2, "ok")

        self.register("first", fail)
        self.register("second", succeed)
        result = self.submit(providers=("first", "second"))
        self.assertEqual(result["status"], "degraded")
        self.assertTrue(result["degraded"])
        self.assertEqual([item["status"] for item in result["attempts"]], ["failed", "completed"])
        self.assertEqual((result["calls"], result["cost_status"], result["cost_units"]), (2, "known", 3))
        self.assertEqual(len(self.calls), 2)

    def test_unknown_stops_fallback_and_does_not_fake_cost_zero(self):
        def unknown(request):
            self.calls.append(request)
            return ProviderResult("unknown", 2, False, None, "lost receipt")

        def forbidden(request):
            raise AssertionError("fallback must not run after unknown")

        self.register("first", unknown)
        self.register("second", forbidden)
        result = self.submit(providers=("first", "second"))
        self.assertEqual((result["status"], result["cost_status"], result["cost_units"]),
                         ("unknown", "unknown", None))
        self.assertEqual(result["calls"], 1)

    def test_failed_attempt_with_unknown_cost_cannot_fall_back(self):
        self.register("first", lambda request: ProviderResult("failed", 3, False))
        self.register("next", lambda request: ProviderResult("completed", 2, True, 1))
        receipt = self.submit(providers=("first", "next"))
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual((receipt["cost_status"], receipt["cost_units"]), ("unknown", None))
        self.assertEqual(self.gateway.usage()["next"]["calls"], 0)

    def test_overrun_is_recorded_once_and_charged_to_provider_budget(self):
        self.register("first", lambda request: ProviderResult("completed", 6, True, 2),
                      max_units=10)
        self.register("next", lambda request: ProviderResult("completed", 1, True, 1))
        receipt = self.submit(providers=("first", "next"))
        self.assertEqual(receipt["status"], "unknown")
        self.assertEqual((receipt["used_units"], receipt["cost_units"]), (6, None))
        self.assertEqual(receipt["attempts"][0]["detail"], "unit_overrun")
        self.assertEqual(self.submit(providers=("first", "next")), receipt)
        self.assertEqual(self.submit("another", ("first",))["status"], "rejected")
        self.assertEqual(self.gateway.usage()["first"], {"calls": 1, "units": 6})
        self.assertEqual(self.gateway.usage()["next"]["calls"], 0)

    def test_interruption_preserves_unknown_for_same_request(self):
        def abort(request):
            raise KeyboardInterrupt

        self.register("primary", abort)
        with self.assertRaises(KeyboardInterrupt):
            self.submit()
        self.assertFalse(self.gateway.cancel("op"))
        replay = self.submit()
        self.assertEqual((replay["status"], replay["calls"]), ("unknown", 1))
        self.assertIsNone(replay["used_units"])
        self.assertIsNone(replay["cost_units"])
        self.assertEqual(self.gateway.usage()["primary"]["calls"], 1)

    def test_malformed_adapter_reply_is_unknown_without_echoing_detail(self):
        self.register("primary", lambda request: None)
        receipt = self.submit()
        self.assertEqual(receipt["status"], "unknown")
        self.assertIsNone(receipt["used_units"])
        self.assertEqual(self.submit(), receipt)
        self.assertEqual(self.gateway.usage()["primary"]["calls"], 1)

    def test_while_waiting_duplicate_is_read_only_and_cannot_switch_versions(self):
        started, release = Event(), Event()

        def pause(request):
            started.set()
            if not release.wait(5):
                return None
            return ProviderResult("failed", 1, True, 2)

        self.register("primary", pause)
        self.register("next", lambda request: ProviderResult("completed", 1, True, 1))
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(self.submit, providers=("primary", "next"))
            try:
                self.assertTrue(started.wait(5))
                pending = pool.submit(self.submit).result(timeout=2)
                self.assertEqual((pending["status"], pending["calls"]), ("unknown", 1))
                self.assertIsNone(pending["used_units"])
                self.assertFalse(self.gateway.cancel("op"))
                self.register("next", lambda request: ProviderResult("completed", 1, True, 5),
                              version=2)
            finally:
                release.set()
            result = first.result(timeout=2)
        self.assertEqual((result["status"], result["calls"], result["cost_units"]), ("failed", 1, 2))
        self.assertEqual(self.submit(), result)
        self.assertEqual(self.gateway.usage()["next"]["calls"], 0)
        self.assertEqual(pending["status"], "unknown")

    def test_cancel_budget_and_unavailable_provider_have_no_dispatch(self):
        def adapter(request):
            self.calls.append(request)
            return ProviderResult("completed", 1, True, 1)

        self.register("primary", adapter, max_calls=0)
        self.assertTrue(self.gateway.cancel("cancelled"))
        cancelled = self.submit(operation="cancelled")
        self.assertEqual((cancelled["status"], cancelled["calls"]), ("cancelled", 0))
        rejected = self.submit(operation="over", providers=("primary",), units=5)
        self.assertEqual((rejected["status"], rejected["calls"]), ("rejected", 0))
        missing = self.submit(operation="missing", providers=("absent",))
        self.assertEqual((missing["status"], missing["calls"], missing["cost_status"]),
                         ("rejected", 0, "unknown"))
        self.assertFalse(self.calls)

    def test_provider_result_validation_and_route_shape(self):
        self.register("primary", lambda request: ProviderResult("completed", 1, True, 1))
        with self.assertRaises(ContractError):
            self.submit(providers=("primary", "primary"))
        with self.assertRaises(ContractError):
            self.submit(units=0)
        with self.assertRaises(ContractError):
            self.gateway.register(ProviderSpec("primary", 1, 2, 2), lambda request: None)
        self.register("new", lambda request: ProviderResult("completed", 1, True, 1))
        with self.assertRaises(ContractError):
            self.gateway.register(ProviderSpec("new", 1, 2, 2), lambda request: None)

