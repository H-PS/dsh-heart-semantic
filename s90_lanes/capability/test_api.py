import unittest
from dataclasses import replace
from itertools import permutations
from unittest.mock import Mock

from s90_lanes.capability.api import MAX_CANDIDATES, Capability, CapabilityManager, Manifest


READ = Capability("read", "lookup", ("topic",), ("facts",))
FORMAT = Capability("format", "transform", ("width",), ("card",), ("facts",))
DRAFT = Capability("compose", "draft", ("brief",), ("note",), ("facts",))
ALPHA = Manifest("alpha", 1, (READ, FORMAT))
BETA = Manifest("beta", 1, (replace(READ, category="observe"), DRAFT))
UPGRADE = Manifest("alpha", 2, (replace(READ, inputs=("label",)),))


class Registry(unittest.TestCase):
    def setUp(self):
        self.manager = CapabilityManager((ALPHA, BETA, UPGRADE))
        self.other, self.duplicate = self.manager.install("beta", BETA)
        self.format, self.read = self.manager.install("alpha", ALPHA)

    def test_discovery_and_explicit_resolution(self):
        self.assertEqual(self.manager.discover(), (self.format, self.read, self.other, self.duplicate))
        self.assertEqual(self.manager.discover(category="lookup"), (self.read,))
        self.assertEqual(self.manager.discover(category="observe", provider="alpha"), ())
        self.assertEqual(self.manager.discover(provider="absent"), ())
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.manager.resolve("read")
        with self.assertRaisesRegex(ValueError, "unknown"):
            self.manager.resolve("read", provider="absent")
        self.assertIs(self.manager.resolve("read", provider="beta"), self.duplicate)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.manager.preview(("facts",), {self.read: {"topic": 1}, self.duplicate: {"topic": 2}})

    def test_upgrade_replaces_whole_provider_and_blocks_downgrade(self):
        before = self.manager.preview(("note",), {self.read: {"topic": 1}, self.other: {"brief": 2}})
        self.assertIs(self.manager.install("alpha", ALPHA)[1], self.read)
        self.assertTrue(self.manager.is_current(before))
        current, = self.manager.install("alpha", UPGRADE)
        self.assertEqual(current.version, 2)
        self.assertEqual(self.manager.discover(provider="alpha"), (current,))
        for item in (before, self.read, self.format):
            self.assertFalse(self.manager.is_current(item))
        with self.assertRaisesRegex(ValueError, "current"):
            self.manager.uninstall(self.read)
        with self.assertRaisesRegex(ValueError, "input"):
            self.manager.preview(("facts",), {current: {"topic": 1}})
        with self.assertRaisesRegex(ValueError, "obsolete"):
            self.manager.install("alpha", ALPHA)
        self.manager.uninstall(current)
        with self.assertRaisesRegex(ValueError, "obsolete"):
            self.manager.install("alpha", ALPHA)
        self.assertIs(self.manager.resolve("read"), self.duplicate)

    def test_uninstall_reinstall_same_version_does_not_revive_references(self):
        plan = self.manager.preview(("facts",), {self.read: {"topic": 1}})
        unrelated = self.manager.preview(("facts",), {self.duplicate: {"topic": 2}})
        self.manager.uninstall(self.format)
        self.assertEqual(self.manager.discover(provider="alpha"), ())
        self.assertFalse(self.manager.is_current(plan))
        fresh = self.manager.install("alpha", ALPHA)[1]
        self.assertIsNot(fresh, self.read)
        self.assertTrue(self.manager.is_current(unrelated))
        self.assertFalse(self.manager.is_current(plan))
        with self.assertRaisesRegex(ValueError, "current"):
            self.manager.preview(("facts",), {self.read: {"topic": 1}})
        with self.assertRaisesRegex(ValueError, "current"):
            self.manager.uninstall(self.format)
        self.assertTrue(self.manager.is_current(fresh))

    def test_foreign_copies_and_raw_commands_have_no_authority(self):
        foreign = CapabilityManager((ALPHA,)).install("alpha", ALPHA)[1]
        plan = self.manager.preview(("facts",), {self.read: {"topic": 1}})
        for item in (foreign, replace(self.read), replace(plan), "read", "command", READ):
            with self.subTest(item_type=type(item).__name__):
                self.assertFalse(self.manager.is_current(item))
                with self.assertRaisesRegex(ValueError, "current"):
                    self.manager.preview(("facts",), {item: {"topic": 1}})
        with self.assertRaisesRegex(ValueError, "identifier"):
            self.manager.resolve("read; extra")

    def test_exact_approval_is_atomic_and_default_deny(self):
        with self.assertRaisesRegex(ValueError, "unapproved"):
            CapabilityManager().install("alpha", ALPHA)
        with self.assertRaisesRegex(ValueError, "provider"):
            self.manager.install("beta", ALPHA)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            CapabilityManager((ALPHA, ALPHA))
        for altered in (replace(READ, inputs=("command",)), replace(READ, category="draft"),
                        replace(READ, outputs=("effect",)), replace(READ, requires=("control",)),
                        replace(READ, name="command")):
            with self.assertRaisesRegex(ValueError, "unapproved"):
                self.manager.install("alpha", Manifest("alpha", 1, (altered, FORMAT)))
        with self.assertRaisesRegex(ValueError, "unapproved"):
            self.manager.install("alpha", replace(UPGRADE, capabilities=(READ, FORMAT)))
        self.assertEqual(self.manager.discover(provider="alpha"), (self.format, self.read))

    def test_closed_manifest_shape(self):
        for change in ({"kind": "command"}, {"category": "command"}, {"name": "Read"},
                       {"inputs": ("key", "key")}, {"outputs": ()}, {"requires": ["facts"]}):
            with self.assertRaises(ValueError):
                replace(READ, **change)
        for change in ({"version": True}, {"version": 0}, {"capabilities": (READ, READ)},
                       {"capabilities": ("command",)}, {"capabilities": [READ]}):
            with self.assertRaises(ValueError):
                replace(ALPHA, **change)

    def test_per_handle_exact_keys_no_values_retained(self):
        payload = {"topic": "simulated-data"}
        bindings = {self.read: payload, self.format: {"width": 0}, self.other: {"brief": False}}
        plan = self.manager.preview(("note", "card"), bindings)
        self.assertEqual(plan.steps, (self.read, self.format, self.other))
        self.assertEqual(plan.status, "preview_only")
        self.assertIs(plan.executed, False)
        self.assertNotIn("simulated-data", repr(plan))
        callback = Mock()
        for invalid in ({}, {"topic": 1, "extra": 2}, {"width": 0}, {"topic": {"command": 1}},
                        {"topic": callback}, {"command": "simulated-data"}, {"topic": None}):
            with self.assertRaises(ValueError) as caught:
                self.manager.preview(("card",), {**bindings, self.read: invalid})
            self.assertNotIn("simulated-data", str(caught.exception))
        callback.assert_not_called()
        self.assertEqual(payload, {"topic": "simulated-data"})
        with self.assertRaisesRegex(ValueError, "input"):
            self.manager.preview(("facts",), {**bindings, self.other: {"topic": 1}})


def fixture(*capabilities):
    manifest = Manifest("mock", 1, capabilities)
    manager = CapabilityManager((manifest,))
    return manager, manager.install("mock", manifest)


class Composition(unittest.TestCase):
    def test_exact_cover_beats_greedy_for_every_order(self):
        manager, handles = fixture(Capability("broad", "lookup", (), tuple("abcd")),
                                   Capability("left", "lookup", (), tuple("abe")),
                                   Capability("right", "lookup", (), tuple("cdf")))
        for order in permutations(handles):
            plan = manager.preview(tuple("abcdef"), {item: {} for item in order})
            self.assertEqual(plan.steps, handles[1:])

    def test_infeasible_shortcuts_and_cycles(self):
        manager, handles = fixture(Capability("a", "draft", (), ("note",), ("facts",)),
                                   Capability("b", "lookup", (), ("facts",), ("note",)),
                                   Capability("c", "observe", (), ("facts",)))
        with self.assertRaisesRegex(ValueError, "unreachable"):
            manager.preview(("note",), {item: {} for item in handles[:2]})
        plan = manager.preview(("note",), {item: {} for item in handles})
        self.assertEqual(plan.steps, (handles[2], handles[0]))

    def test_stable_ties_and_bounds(self):
        manager, handles = fixture(*(Capability(f"choice{index}", "lookup", (), ("facts",))
                                     for index in range(MAX_CANDIDATES + 1)))
        options = {item: {} for item in reversed(handles[:MAX_CANDIDATES])}
        self.assertEqual(manager.preview(("facts",), options).steps, (handles[0],))
        with self.assertRaisesRegex(ValueError, "count"):
            manager.preview(("facts",), {item: {} for item in handles})
        for goals in ((), ("facts", "facts"), ("unknown",), "facts"):
            with self.assertRaises(ValueError):
                manager.preview(goals, options)
