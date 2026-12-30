"""In-process receipt isolation through the real preview, consent and simulation path."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import ANY, patch

from . import api
from .runtime import Principal, Target, ToolRuntime


OWNER = Principal("owner", "room")
PEER = Principal("peer", "room")
ELSEWHERE = Principal("owner", "studio")
STEPS = ("east", "north", "weave", "write")
PAPER = api.Manifest("paper", 1, (
    api.Capability("appendix", "observe", (), ("extra",)),
    api.Capability("east", "lookup", ("item",), ("left", "right")),
    api.Capability("north", "lookup", ("item",), ("left", "right")),
    api.Capability("weave", "transform", (), ("summary",), ("left", "right")),
    api.Capability("write", "draft", ("short",), ("sheet",), ("summary",)),
))


class SheetFixture:
    def __init__(self):
        self.manager = api.CapabilityManager((PAPER,))
        self.handles = self.manager.install(PAPER.provider, PAPER)

    def prepare(self, runtime, operation, owner=OWNER, *, extra=False, swap=False,
                east_value=True, north_value=False, short=True, target="page", version=1):
        appendix, east, north, weave, write = self.handles
        fields = {east: {"item": east_value}, north: {"item": north_value},
                  weave: {}, write: {"short": short}}
        goals = ("sheet",)
        if extra:
            fields[appendix] = {}
            goals += ("extra",)
        left, right = (north, east) if swap else (east, north)
        pins = {(weave, "left"): left, (weave, "right"): right}
        page = Target(owner.space, target, version)
        runtime.publish(page)
        grant = runtime.grant(owner, page, tuple(fields))
        ticket = runtime.preview(owner, grant, operation, goals, fields, sources=pins)
        return owner, runtime.confirm(owner, ticket, fields), fields


class ReceiptIsolation(TestCase):
    def assert_trace(self, receipt, request, calls, failed=None):
        plan = request[1].ticket.plan
        names = tuple(handle.capability.name for handle in plan.steps)
        count = names.index(failed) if failed else len(names)
        attempted = count + int(failed is not None)
        self.assertIs(receipt.ticket, request[1].ticket)
        self.assertIs(receipt.executed, False)
        self.assertEqual(receipt.status, "unknown" if failed else "simulated_only")
        self.assertEqual(receipt.attempted, attempted)
        self.assertEqual(tuple(call.args[0] for call in calls), plan.steps[:attempted])
        self.assertEqual(tuple(step.handle for step in receipt.completed), plan.steps[:count])
        for step in receipt.completed:
            self.assertIs(step.executed, False)
            self.assertEqual(step.status, "simulated_only")

    def test_same_number_does_not_confer_access_to_the_other_live_ticket(self):
        for boundary, owner in (("runtime", OWNER), ("actor", PEER), ("space", ELSEWHERE)):
            with self.subTest(boundary=boundary):
                sheet = SheetFixture()
                first = ToolRuntime(sheet.manager)
                second = ToolRuntime(sheet.manager) if boundary == "runtime" else first
                origin = sheet.prepare(first, "batch")
                current = sheet.prepare(second, "batch", owner)
                with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
                    for runtime, own, foreign in ((first, origin, current), (second, current, origin)):
                        principal, approval, values = own
                        other = foreign[1]
                        for method, args in ((runtime.inspect, (other.ticket,)),
                                             (runtime.cancel, (other.ticket,)),
                                             (runtime.confirm, (other.ticket, values)),
                                             (runtime.simulate, (other, values))):
                            with self.assertRaises(ValueError):
                                method(principal, *args)
                        self.assertEqual(runtime.inspect(principal, approval.ticket).status, "confirmed")
                    sink.assert_not_called()

    def test_late_reply_at_each_position_and_fresh_controls(self):
        for boundary, owner in (("runtime", OWNER), ("actor", PEER), ("space", ELSEWHERE)):
            for fault in (None, *STEPS):
                with self.subTest(boundary=boundary, fault=fault):
                    self.check_pair(boundary, owner, fault)

    def check_pair(self, boundary, owner, fault):
        sheet = SheetFixture()
        first = ToolRuntime(sheet.manager)
        second = ToolRuntime(sheet.manager) if boundary == "runtime" else first
        origin = sheet.prepare(first, "batch")
        current = sheet.prepare(second, "batch", owner)
        self.assertEqual(origin[1].ticket.plan.steps, current[1].ticket.plan.steps)
        self.assertEqual(origin[1].ticket.plan.links, current[1].ticket.plan.links)
        original = api._mock_call
        saved = {}

        def record(handle, *args, **kwargs):
            reply = original(handle, *args, **kwargs)
            saved[handle] = reply
            return reply

        def delayed(handle, *args, **kwargs):
            fresh = original(handle, *args, **kwargs)
            previous = saved[handle]
            self.assertEqual(previous.observation, fresh.observation)
            self.assertIsNot(previous.attempt, fresh.attempt)
            return previous if handle.capability.name == fault else fresh

        with patch.object(api, "_mock_call", side_effect=record) as sink:
            source = first.simulate(*origin)
            self.assert_trace(source, origin, sink.call_args_list)
        with patch.object(api, "_mock_call", side_effect=delayed) as sink:
            result = second.simulate(*current)
            self.assertIs(second.simulate(*current), result)
            self.assertIs(first.simulate(*origin), source)
            self.assert_trace(result, current, sink.call_args_list, fault)
        retry = sheet.prepare(second, "reordered", owner, extra=True)
        self.check_retry(second, retry, blocked=fault is not None)

    def test_equal_but_not_identical_attempt_cannot_complete_a_step(self):
        sheet = SheetFixture()
        runtime = ToolRuntime(sheet.manager)
        request = sheet.prepare(runtime, "batch")
        original = api._mock_call

        def value_equal(handle, *args, **kwargs):
            reply = original(handle, *args, **kwargs)
            return replace(reply, attempt=ANY) if handle.capability.name == "weave" else reply

        with patch.object(api, "_mock_call", side_effect=value_equal) as sink:
            result = runtime.simulate(*request)
            self.assert_trace(result, request, sink.call_args_list, "weave")

    def check_retry(self, runtime, request, *, blocked):
        principal, approval, _ = request
        before = runtime.inspect(principal, approval.ticket)
        self.assertEqual((before.status, before.attempted), ("confirmed", 0))
        with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
            if blocked:
                with self.assertRaisesRegex(ValueError, "unresolved"):
                    runtime.simulate(*request)
                sink.assert_not_called()
                self.assertIs(runtime.inspect(principal, approval.ticket), before)
            else:
                result = runtime.simulate(*request)
                self.assertIs(runtime.simulate(*request), result)
                self.assert_trace(result, request, sink.call_args_list)

    def test_unknown_follows_named_dependencies_when_positions_shift(self):
        cases = (
            ("shift", {}, STEPS),
            ("revision", {"version": 2}, STEPS),
            ("east_type", {"east_value": 1}, ("north",)),
            ("north_type", {"north_value": 0}, ("east",)),
            ("swap_ports", {"swap": True}, ("east", "north")),
            ("leaf", {"short": False}, ("east", "north", "weave")),
            ("actor", {"owner": PEER}, ()),
            ("space", {"owner": ELSEWHERE}, ()),
            ("target", {"target": "other"}, ()),
        )
        for extra in (False, True):
            for fault in STEPS:
                for label, changes, blocked in cases:
                    with self.subTest(extra=extra, fault=fault, change=label):
                        self.check_shift(extra, fault, changes, fault in blocked)

    def check_shift(self, extra, fault, changes, blocked):
        sheet = SheetFixture()
        runtime = ToolRuntime(sheet.manager)
        first = sheet.prepare(runtime, "first", extra=extra)
        original = api._mock_call

        def missing(handle, *args, **kwargs):
            return None if handle.capability.name == fault else original(handle, *args, **kwargs)

        with patch.object(api, "_mock_call", side_effect=missing) as sink:
            unknown = runtime.simulate(*first)
            self.assertIs(runtime.simulate(*first), unknown)
            self.assert_trace(unknown, first, sink.call_args_list, fault)
        self.assertTrue(runtime.revoke(first[1].ticket.grant))
        retry = sheet.prepare(runtime, "retry", extra=not extra, **changes)
        for request, added in ((first, extra), (retry, not extra)):
            names = tuple(handle.capability.name for handle in request[1].ticket.plan.steps)
            self.assertEqual(names, ("appendix", *STEPS) if added else STEPS)
        self.check_retry(runtime, retry, blocked=blocked)
        self.assertIs(runtime.inspect(OWNER, first[1].ticket), unknown)
        again = sheet.prepare(runtime, "again", extra=extra, version=changes.get("version", 1))
        self.check_retry(runtime, again, blocked=True)
