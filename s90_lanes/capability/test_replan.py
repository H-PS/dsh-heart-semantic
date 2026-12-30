"""Lost mock receipts must survive unrelated edits and changes of step number."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from . import api
from .benchmark_replan import BASE, CASES, SIDE, Lab, Request, observe
from .runtime import Principal, Target, ToolRuntime


class Replans(TestCase):
    def test_isolated_plan_pairs(self):
        for name, (step, original, second, expected) in CASES.items():
            with self.subTest(case=name):
                blocked, _, calls, _, _ = observe(step, original, second)
                self.assertEqual(blocked, expected)
                self.assertEqual(calls == 0, expected)

    def test_concurrent_new_confirmations_only_attempt_one_common_step(self):
        lab = Lab()
        tasks = [lab.prepare(f"op{i}", Request(style=f"form{i}")) for i in range(16)]
        barrier = Barrier(len(tasks))

        def submit(args):
            barrier.wait(timeout=10)
            try:
                return lab.tools.simulate(*args).status
            except ValueError as exc:
                self.assertIn("unresolved", str(exc))
                return "blocked"

        with ThreadPoolExecutor(len(tasks)) as pool, patch.object(
                api, "_mock_call", side_effect=TimeoutError()) as sink:
            results = list(pool.map(submit, tasks))
            self.assertEqual((results.count("unknown"), results.count("blocked")), (1, 15))
            self.assertEqual(sink.call_count, 1)
            self.assertEqual(len(lab.tools._unresolved), 1)
            for args, status in zip(tasks, results):
                owner, approval, _ = args
                receipt = lab.tools.cancel(owner, approval.ticket)
                if status == "blocked":
                    self.assertEqual((receipt.status, receipt.attempted), ("cancelled", 0))
                else:
                    self.assertIs(receipt, lab.tools.simulate(*args))
                    self.assertEqual((receipt.status, receipt.attempted), ("unknown", 1))

    def test_failure_of_final_step_blocks_before_even_an_independent_prefix(self):
        original = api._mock_call
        for error in (RuntimeError, TimeoutError, None):
            with self.subTest(error=error):
                lab = Lab()
                first = lab.prepare("first", BASE)
                pending = lab.prepare("pending", SIDE)

                def interrupt(handle, fields, upstream, *, attempt):
                    if handle is lab.items["write"]:
                        if error:
                            raise error()
                        return None
                    return original(handle, fields, upstream, attempt=attempt)

                with patch.object(api, "_mock_call", side_effect=interrupt) as sink:
                    if error is RuntimeError:
                        with self.assertRaises(RuntimeError):
                            lab.tools.simulate(*first)
                    receipt = lab.tools.simulate(*first)
                    self.assertEqual((receipt.status, receipt.attempted, len(receipt.completed)),
                                     ("unknown", 3, 2))
                    with self.assertRaisesRegex(ValueError, "unresolved"):
                        lab.tools.simulate(*pending)
                    self.assertEqual(sink.call_count, 3)
                    self.assertEqual(lab.tools.inspect(pending[0], pending[1].ticket).attempted, 0)
                    self.assertNotIn(BASE.topic, repr(lab.tools._unresolved))
                    self.assertEqual(len(lab.tools._unresolved), 1)

    def test_reordered_inputs_on_provider_upgrade_are_bound_by_name(self):
        capability = api.Capability("compose", "draft", ("left", "right"), ("card",))
        v1 = api.Manifest("writer", 1, (capability,))
        v2 = api.Manifest("writer", 2, (replace(capability, inputs=("right", "left")),))
        manager = api.CapabilityManager((v1, v2))
        tools = ToolRuntime(manager)
        owner, target = Principal("owner", "room"), Target("room", "draft", 1)
        tools.publish(target)

        def submit(version, operation, left, right):
            handle, = manager.install("writer", version)
            grant = tools.grant(owner, target, (handle,))
            values = {handle: dict(left=left, right=right)}
            ticket = tools.preview(owner, grant, operation, ("card",), values)
            return tools.simulate(owner, tools.confirm(owner, ticket, values), values)

        with patch.object(api, "_mock_call", side_effect=TimeoutError()) as sink:
            self.assertEqual(submit(v1, "first", 7, 9).status, "unknown")
            with self.assertRaisesRegex(ValueError, "unresolved"):
                submit(v2, "retry", 7, 9)
            self.assertEqual(sink.call_count, 1)
            self.assertEqual(submit(v2, "edited", 9, 7).status, "unknown")
            self.assertEqual(sink.call_count, 2)
            self.assertEqual(len(tools._unresolved), 2)

    def test_maximum_chain_binds_a_shared_ancestor_through_two_paths(self):
        size = api.MAX_CANDIDATES
        manifest = api.Manifest("graph", 1, tuple(
            api.Capability(f"step{i}", "transform", ("value",), (f"v{i}",),
                           tuple(f"v{p}" for p in range(i)))
            for i in range(size)))
        manager = api.CapabilityManager((manifest,))
        handles = manager.install("graph", manifest)
        tools = ToolRuntime(manager, capacity=3)
        owner, target = Principal("owner", "room"), Target("room", "draft", 1)
        tools.publish(target)
        grant = tools.grant(owner, target, handles)
        original = api._mock_call

        def submit(index, changed=False):
            values = {h: {"value": i + 100 if changed and i == 0 else i} for i, h in enumerate(handles)}
            ticket = tools.preview(owner, grant, f"op{index}", (f"v{size-1}",), values)
            return tools.simulate(owner, tools.confirm(owner, ticket, values), values)

        def timeout(handle, fields, upstream, *, attempt):
            if handle is handles[-1]:
                raise TimeoutError()
            return original(handle, fields, upstream, attempt=attempt)

        with patch.object(api, "_mock_call", side_effect=timeout) as sink:
            first = submit(0)
            self.assertEqual((first.status, len(first.completed)), ("unknown", size-1))
            with self.assertRaisesRegex(ValueError, "unresolved"):
                submit(1)
            self.assertEqual(sink.call_count, size)
            self.assertEqual(submit(2, changed=True).status, "unknown")
            self.assertEqual(sink.call_count, 2*size)
            with self.assertRaisesRegex(ValueError, "full"):
                submit(3)
            self.assertEqual(len(tools._unresolved), 2)
