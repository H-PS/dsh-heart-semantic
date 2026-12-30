"""Offline contract for consent, ownership, retries and target revisions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import repeat
from threading import Barrier, Event
from unittest import TestCase
from unittest.mock import patch

from . import api
from .runtime import Confirmation, Principal, Target, ToolRuntime
from .test_contract import LOCAL, REMOTE, UPGRADE, WRITER


class Runtime(TestCase):
    def setUp(self):
        self.manager = api.CapabilityManager((LOCAL, WRITER, REMOTE, UPGRADE))
        self.local, = self.manager.install("local", LOCAL)
        self.writer, = self.manager.install("writer", WRITER)
        self.remote, = self.manager.install("remote", REMOTE)
        self.values = {self.local: {"topic": "fictional_text"}, self.writer: {"brief": True}}
        self.owner = Principal("a", "private_room")
        self.target = Target("private_room", "document", 1)
        self.tools = ToolRuntime(self.manager, capacity=4)
        self.tools.publish(self.target)
        self.grant = self.tools.grant(self.owner, self.target, (self.local, self.writer))
        self.ticket = self.preview()

    def preview(self, operation="first", grant=None, values=None):
        return self.tools.preview(self.owner, grant or self.grant, operation, ("card",),
                                  values if values is not None else self.values)

    def confirm(self):
        return self.tools.confirm(self.owner, self.ticket, self.values)

    def invoke(self, confirmation):
        return self.tools.simulate(self.owner, confirmation, self.values)

    def test_copied_manager_and_simulation_cannot_run_in_a_child(self):
        approval = self.confirm()
        with patch("os.getpid", return_value=-1), patch.object(api, "_mock_call") as sink:
            with self.assertRaisesRegex(ValueError, "process"):
                self.manager.discover()
            with self.assertRaisesRegex(ValueError, "process"):
                self.invoke(approval)
            sink.assert_not_called()
        self.assertEqual(self.invoke(approval).status, "simulated_only")

    def test_child_does_not_wait_on_inherited_mutex(self):
        with patch.object(api, "RLock") as factory:
            manager = api.CapabilityManager()
            tools = ToolRuntime(manager)
        mutex = factory.return_value
        with patch("os.getpid", return_value=-1):
            for action in (manager.discover, lambda: tools.publish(self.target)):
                with self.subTest(action=action), self.assertRaisesRegex(ValueError, "process"):
                    action()
        self.assertEqual(mutex.mock_calls, [])

    def test_read_only_preview_confirm_and_repeated_call(self):
        with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
            self.assertEqual(self.tools.inspect(self.owner, self.ticket).status, "preview")
            for fake in (self.ticket, Confirmation(self.ticket), None):
                with self.assertRaises(ValueError):
                    self.invoke(fake)
            approval = self.confirm()
            self.assertIs(self.confirm(), approval)
            self.assertEqual(self.tools.inspect(self.owner, self.ticket).status, "confirmed")
            with self.assertRaises(ValueError):
                self.invoke(replace(approval))
            sink.assert_not_called()
            receipt = self.invoke(approval)
            self.assertEqual(receipt.status, "simulated_only")
            self.assertFalse(receipt.executed)
            self.assertEqual(receipt.attempted, 2)
            self.assertEqual(receipt.completed[-1].upstream, (("facts", 0),))
            self.assertIs(self.preview(), self.ticket)
            for _ in range(10):
                self.assertIs(self.invoke(approval), receipt)
            self.assertEqual(sink.call_count, 2)
            self.assertIs(self.tools.cancel(self.owner, self.ticket), receipt)
            with self.assertRaises(ValueError):
                self.confirm()
        for value in (self.ticket, approval, receipt, self.tools._journal):
            self.assertNotIn("fictional_text", repr(value))

    def test_exact_input_types_and_value_at_both_boundaries(self):
        changes = ({self.local: {"topic": "second"}}, {self.writer: {"brief": 1}},
                   {self.local: {"topic": []}}, {self.remote: {"topic": 1}})
        with patch.object(api, "_mock_call") as sink:
            for change in changes:
                edited = {**self.values, **change}
                with self.assertRaises(ValueError):
                    self.preview(values=edited)
                with self.assertRaises(ValueError):
                    self.tools.confirm(self.owner, self.ticket, edited)
            approval = self.confirm()
            for edited in [{self.writer: {"brief": True}}, *({**self.values, **c} for c in changes)]:
                with self.assertRaises(ValueError):
                    self.tools.simulate(self.owner, approval, edited)
            self.values[self.local]["topic"] = "other"
            with self.assertRaisesRegex(ValueError, "changed"):
                self.invoke(approval)
            sink.assert_not_called()

    def test_minimal_plan_only_permitted_steps_and_pin_identity(self):
        grant = self.tools.grant(self.owner, self.target, (self.local, self.remote, self.writer))
        fields = {**self.values, self.remote: {"topic": "different"}}
        def pinned(producer):
            return self.tools.preview(self.owner, grant, "pinned", ("card",), fields,
                                      sources={(self.writer, "facts"): producer})
        ticket = pinned(self.local)
        self.assertEqual(ticket.plan.steps, (self.local, self.writer))
        with self.assertRaisesRegex(ValueError, "conflict"):
            pinned(self.remote)
        with self.assertRaises(ValueError):
            self.tools.confirm(self.owner, ticket, fields)
        approval = self.tools.confirm(self.owner, ticket, self.values)
        self.assertEqual(self.invoke(approval).attempted, 2)

    def test_actor_and_space_isolation_including_audit_and_cancellation(self):
        approval = self.confirm()
        for other in (replace(self.owner, actor="b"), replace(self.owner, space="public_room"), None):
            for method, args in (
                    (self.tools.preview, (self.grant, "different", ("card",), self.values)),
                    (self.tools.inspect, (self.ticket,)), (self.tools.cancel, (self.ticket,)),
                    (self.tools.confirm, (self.ticket, self.values)),
                    (self.tools.simulate, (approval, self.values))):
                with self.assertRaises(ValueError):
                    method(other, *args)
        with self.assertRaises(ValueError):
            self.tools.grant(replace(self.owner, space="public_room"), self.target, (self.local,))
        with self.assertRaises(ValueError):
            self.tools.inspect(self.owner, replace(self.ticket))
        with self.assertRaises(ValueError):
            self.preview(grant=replace(self.grant))
        other = replace(self.owner, actor="b")
        grant = self.tools.grant(other, self.target, self.grant.handles)
        separate = self.tools.preview(other, grant, "first", ("card",), self.values)
        self.assertNotEqual(separate, self.ticket)
        self.assertEqual(self.invoke(approval).status, "simulated_only")

    def test_cancel_before_or_after_confirmation_and_grant_withdrawal(self):
        with patch.object(api, "_mock_call") as sink:
            before = self.preview("before")
            self.tools.cancel(self.owner, before)
            with self.assertRaises(ValueError):
                self.tools.confirm(self.owner, before, self.values)
            approval = self.confirm()
            cancelled = self.tools.cancel(self.owner, self.ticket)
            self.assertEqual(cancelled.status, "cancelled")
            self.assertIs(self.invoke(approval), cancelled)
            pending = self.preview("pending")
            self.assertTrue(self.tools.revoke(self.grant))
            self.assertFalse(self.tools.revoke(self.grant))
            with self.assertRaises(ValueError):
                self.tools.confirm(self.owner, pending, self.values)
            self.assertEqual(self.tools.cancel(self.owner, pending).status, "cancelled")
            sink.assert_not_called()

    def test_upgrade_reinstall_revoke_or_target_change_before_dispatch(self):
        def reinstall():
            self.manager.uninstall(self.writer)
            self.manager.install("writer", WRITER)

        changes = (reinstall, lambda: self.manager.install("local", UPGRADE),
                   lambda: self.manager.revoke(LOCAL), lambda: self.tools.revoke(self.grant),
                   lambda: self.tools.publish(replace(self.target, version=2)))
        for index, change in enumerate(changes):
            with self.subTest(change=index), patch.object(api, "_mock_call") as sink:
                self.setUp()
                approval = self.confirm()
                change()
                with self.assertRaises(ValueError):
                    self.invoke(approval)
                with self.assertRaises(ValueError):
                    self.confirm()
                sink.assert_not_called()

    def test_target_monotonicity_scope_and_invalid_versions(self):
        approval = self.confirm()
        for wrong in (0, False, 1.5):
            with self.assertRaises(ValueError):
                replace(self.target, version=wrong)
        self.tools.publish(replace(self.target, space="group", version=2))
        self.assertEqual(self.invoke(approval).status, "simulated_only")
        self.tools.publish(replace(self.target, version=3))
        with self.assertRaises(ValueError):
            self.tools.publish(self.target)
        with self.assertRaises(ValueError):
            self.tools.grant(self.owner, self.target, self.grant.handles)

    def test_no_duplicate_after_timeout_missing_receipt_or_wrong_provider(self):
        for outcome in (TimeoutError(), None, api.Simulation(self.remote, ("topic",), ())):
            with self.subTest(outcome=type(outcome).__name__), patch.object(
                    api, "_mock_call", side_effect=[outcome]) as sink:
                self.setUp()
                approval = self.confirm()
                for retry in range(10):
                    self.assertIs(self.preview(), self.ticket)
                    receipt = self.invoke(approval)
                    self.assertEqual((receipt.status, receipt.attempted, receipt.completed), ("unknown", 1, ()))
                    self.assertIs(self.tools.cancel(self.owner, self.ticket), receipt)
                self.tools.revoke(self.grant)
                new = self.tools.grant(self.owner, self.target, self.grant.handles)
                with self.assertRaisesRegex(ValueError, "conflict"):
                    self.preview(grant=new)
                self.assertIs(self.tools.inspect(self.owner, self.ticket), receipt)
                self.assertEqual(sink.call_count, 1)

    def test_partial_result_is_preserved_and_unexpected_fault_still_blocks_replay(self):
        approval = self.confirm()
        first = api.Simulation(self.local, ("topic",), ())

        def interrupted(handle, arguments, upstream, *, attempt):
            if handle is self.writer:
                raise RuntimeError()
            return api._Reply(attempt, first)

        with patch.object(api, "_mock_call", side_effect=interrupted) as sink:
            with self.assertRaises(RuntimeError):
                self.invoke(approval)
            receipt = self.invoke(approval)
            self.assertEqual((receipt.status, receipt.attempted, receipt.completed), ("unknown", 2, (first,)))
            self.assertEqual(sink.call_count, 2)

    def test_journal_never_evicts_an_unknown_operation(self):
        approval = self.confirm()
        with patch.object(api, "_mock_call", side_effect=TimeoutError()) as sink:
            receipt = self.invoke(approval)
            for index in range(3):
                self.preview("other" + str(index))
            with self.assertRaisesRegex(ValueError, "full"):
                self.preview("overflow")
            self.assertIs(self.invoke(approval), receipt)
            self.assertEqual(sink.call_count, 1)

    def test_simultaneous_preview_confirm_and_dispatch_share_one_receipt(self):
        start = Barrier(16)
        def worker(_):
            start.wait(timeout=10)
            ticket = self.preview()
            approval = self.tools.confirm(self.owner, ticket, self.values)
            return ticket, approval

        with ThreadPoolExecutor(16) as pool, patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
            pairs = list(pool.map(worker, range(16)))
            self.assertEqual(len(set(pairs)), 1)
            results = list(pool.map(self.invoke, repeat(pairs[0][1], 128)))
            self.assertTrue(all(item is results[0] for item in results))
            self.assertEqual(sink.call_count, 2)

    def test_provider_removal_serializes_with_batch_and_input_snapshot(self):
        approval = self.confirm()
        inside, release, removing = Event(), Event(), Event()
        original = api._mock_call
        def slow(handle, arguments, upstream, *, attempt):
            if handle is self.local:
                inside.set()
                self.assertTrue(release.wait(10))
            return original(handle, arguments, upstream, attempt=attempt)
        def remove():
            removing.set()
            self.manager.uninstall(self.writer)

        with ThreadPoolExecutor(2) as pool, patch.object(api, "_mock_call", side_effect=slow) as sink:
            future = pool.submit(self.invoke, approval)
            self.assertTrue(inside.wait(10))
            self.values[self.writer]["brief"] = False
            revoke = pool.submit(remove)
            self.assertTrue(removing.wait(10))
            self.assertFalse(revoke.done())
            release.set()
            self.assertEqual(future.result(10).status, "simulated_only")
            revoke.result(10)
            self.assertIs(sink.call_args_list[1].args[1]["brief"], True)
            self.assertFalse(self.manager.is_current(self.ticket.plan))

    def test_unicode_scalar_identity_not_json_escape_equivalence(self):
        self.values[self.local]["topic"] = "\U00010000"
        ticket = self.preview("unicode")
        self.values[self.local]["topic"] = "\ud800\udc00"
        with self.assertRaisesRegex(ValueError, "scalar text"):
            self.tools.confirm(self.owner, ticket, self.values)
        self.values[self.local]["topic"] = "\U00010000"
        self.assertEqual(self.invoke(self.tools.confirm(self.owner, ticket, self.values)).attempted, 2)

    def test_unknown_identical_request_cannot_reset_with_new_id_or_reinstall(self):
        with patch.object(api, "_mock_call", side_effect=TimeoutError()) as sink:
            self.assertEqual(self.invoke(self.confirm()).status, "unknown")
            self.manager.uninstall(self.local)
            previous = self.local
            self.local, = self.manager.install("local", LOCAL)
            self.values[self.local] = self.values.pop(previous)
            self.target = replace(self.target, version=2)
            self.tools.publish(self.target)
            self.grant = self.tools.grant(self.owner, self.target, (self.local, self.writer))
            self.ticket = self.preview("another")
            with self.assertRaisesRegex(ValueError, "unresolved"):
                self.invoke(self.confirm())
            self.assertEqual(sink.call_count, 1)
            self.values[self.local]["topic"] = "independent"
            self.ticket = self.preview("independent")
            self.assertEqual(self.invoke(self.confirm()).status, "unknown")
            self.assertEqual(sink.call_count, 2)

    def test_wrong_receipt_type_is_not_equal_to_step_zero(self):
        first = api.Simulation(self.local, ("topic",), ())
        malformed = api.Simulation(self.writer, ("brief",), (("facts", False),))

        def misnumbered(handle, arguments, upstream, *, attempt):
            return api._Reply(attempt, first if handle is self.local else malformed)

        with patch.object(api, "_mock_call", side_effect=misnumbered) as sink:
            approval = self.confirm()
            receipt = self.invoke(approval)
            self.assertEqual(receipt.completed, (first,))
            self.assertEqual(receipt.status, "unknown")
            self.assertIs(self.invoke(approval), receipt)
            self.assertEqual(sink.call_count, 2)

    def test_manager_rejects_previous_invocation_even_for_same_preview(self):
        plan = self.ticket.plan
        saved = []
        original = api._mock_call

        def record(*args, **kwargs):
            saved.append(original(*args, **kwargs))
            return saved[-1]

        with patch.object(api, "_mock_call", record):
            completed = self.manager.simulate(plan, self.values)
        self.assertEqual(tuple(reply.observation for reply in saved), completed)
        self.assertIsNot(saved[0].attempt, saved[1].attempt)
        for previous in (saved[0], completed[0]):
            with patch.object(api, "_mock_call", return_value=previous) as sink:
                with self.assertRaisesRegex(OSError, "reply"):
                    self.manager.simulate(plan, self.values)
                self.assertEqual(sink.call_count, 1)

    def test_correct_attempt_cannot_substitute_another_providers_observation(self):
        def substitute(handle, arguments, upstream, *, attempt):
            return api._Reply(attempt, api.Simulation(self.remote, ("topic",), ()))

        with patch.object(api, "_mock_call", side_effect=substitute) as sink:
            receipt = self.invoke(self.confirm())
            self.assertEqual((receipt.status, receipt.completed), ("unknown", ()))
            self.assertEqual(sink.call_count, 1)
