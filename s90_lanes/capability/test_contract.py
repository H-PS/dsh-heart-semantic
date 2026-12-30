import unittest
from dataclasses import replace
from itertools import permutations
from unittest.mock import patch

from s90_lanes.capability import api
from s90_lanes.capability.api import Capability, CapabilityManager, Manifest


LOCAL = Manifest("local", 1, (
    Capability("read", "lookup", ("topic",), ("local_note", "facts")),
))
REMOTE = Manifest("remote", 1, (
    Capability("search", "lookup", ("topic",), ("remote_note", "facts")),
))
WRITER = Manifest("writer", 1, (
    Capability("compose", "draft", ("brief",), ("card",), ("facts",)),
))
UPGRADE = replace(LOCAL, version=2)


class Routing(unittest.TestCase):
    def setUp(self):
        self.manager = CapabilityManager((LOCAL, REMOTE, WRITER, UPGRADE))
        self.local, = self.manager.install("local", LOCAL)
        self.remote, = self.manager.install("remote", REMOTE)
        self.writer, = self.manager.install("writer", WRITER)
        self.bindings = {
            self.local: {"topic": "first"},
            self.remote: {"topic": "second"},
            self.writer: {"brief": False},
        }
        self.port = self.writer, "facts"

    def test_never_infer_authority_from_order_or_a_shared_output_name(self):
        for order in permutations(self.bindings):
            bindings = {handle: self.bindings[handle] for handle in order}
            for goals in (("card",), ("local_note", "remote_note", "card")):
                with self.subTest(order=tuple(item.provider for item in order), goals=goals):
                    with self.assertRaisesRegex(ValueError, "ambiguous dependency"):
                        self.manager.preview(goals, bindings)

    def test_explicit_route_controls_the_minimum_not_just_its_explanation(self):
        for producer in (self.local, self.remote):
            pins = {self.port: producer}
            plan = self.manager.preview(("card",), self.bindings, sources=pins)
            pins.clear()
            self.assertEqual(plan.steps, (producer, self.writer))
            self.assertEqual(plan.links, (api.Link(producer, "facts", self.writer),))
        plan = self.manager.preview(("local_note",), self.bindings)
        self.assertEqual(plan.steps, (self.local,))
        self.assertFalse(plan.links)

    def test_invalid_edges_never_fall_back_to_an_unpinned_route(self):
        foreign = CapabilityManager((LOCAL,)).install("local", LOCAL)[0]
        subset = {self.local: {"topic": 1}, self.writer: {"brief": 2}}
        for pins in ([], {"facts": self.local}, {(self.writer,): self.local},
                     {(self.local, "facts"): self.remote}, {self.port: self.remote},
                     {self.port: foreign}, {self.port: self.writer}, {self.port: "read"},
                     {(self.writer, "brief"): self.local}, {(self.writer, "local_note"): self.local},
                     {(self.writer, "command"): self.local}):
            with self.assertRaises(ValueError):
                self.manager.preview(("card",), subset, sources=pins)
        plan = self.manager.preview(("card",), subset)
        self.assertEqual(plan.links, (api.Link(self.local, "facts", self.writer),))

    def test_mock_receives_only_its_fields_and_bound_output_references(self):
        pins = {self.port: self.local}
        plan = self.manager.preview(("local_note", "remote_note", "card"), self.bindings, sources=pins)
        with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
            calls = self.manager.simulate(plan, self.bindings)
        self.assertEqual(tuple(call.handle for call in calls), plan.steps)
        self.assertEqual(sink.call_count, 3)
        self.assertEqual([call.args[1:] for call in sink.call_args_list],
                         [({"topic": "first"}, {}), ({"topic": "second"}, {}), ({"brief": False}, {"facts": 0})])
        for call, invocation in zip(calls, sink.call_args_list):
            self.assertIsNot(invocation.args[1], self.bindings[call.handle])
            self.assertEqual(call.status, "simulated_only")
            self.assertIs(call.executed, False)
        self.assertEqual(calls[-1].upstream, (("facts", 0),))
        self.assertNotIn("first", repr(calls))
        self.assertNotIn("second", repr(calls))

    def test_no_partial_mock_calls_on_invalid_or_stale_request(self):
        plan = self.manager.preview(("card",), self.bindings, sources={self.port: self.remote})
        selected = {step: self.bindings[step] for step in plan.steps}
        with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
            for bindings in (self.bindings, {}, {**selected, self.writer: {"brief": {}}},
                             {**selected, self.writer: {"brief": 0, "facts": 1}}):
                with self.assertRaises(ValueError):
                    self.manager.simulate(plan, bindings)
            for copy in (replace(plan), plan.steps, self.remote):
                with self.assertRaises(ValueError):
                    self.manager.simulate(copy, selected)
            self.manager.uninstall(self.remote)
            self.manager.install("remote", REMOTE)
            with self.assertRaises(ValueError):
                self.manager.simulate(plan, selected)
            sink.assert_not_called()

    def test_upgrade_does_not_retarget_old_edge_or_invalidate_unrelated_plan(self):
        plans = [self.manager.preview(("card",), self.bindings, sources={self.port: item})
                 for item in (self.local, self.remote)]
        fresh, = self.manager.install("local", UPGRADE)
        self.assertFalse(self.manager.is_current(plans[0]))
        self.assertTrue(self.manager.is_current(plans[1]))
        self.bindings[fresh] = self.bindings.pop(self.local)
        with self.assertRaises(ValueError):
            self.manager.preview(("card",), self.bindings, sources={self.port: self.local})
        with self.assertRaises(ValueError):
            self.manager.simulate(plans[0], {step: self.bindings[step] for step in (fresh, self.writer)})
        calls = self.manager.simulate(plans[1], {step: self.bindings[step] for step in plans[1].steps})
        self.assertEqual(len(calls), 2)

    def test_external_field_cannot_shadow_a_required_output(self):
        with self.assertRaises(ValueError):
            replace(WRITER.capabilities[0], inputs=("facts",))
