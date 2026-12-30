import gc
import unittest
from dataclasses import replace
from itertools import permutations
from unittest.mock import patch
from weakref import ref

from s90_lanes.capability import api
from s90_lanes.capability.test_contract import LOCAL, REMOTE, WRITER, UPGRADE


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.manager = api.CapabilityManager((LOCAL, REMOTE, WRITER, UPGRADE))
        self.local, = self.manager.install("local", LOCAL)
        self.remote, = self.manager.install("remote", REMOTE)
        self.writer, = self.manager.install("writer", WRITER)
        self.selected = {self.local: {"topic": 1}, self.writer: {"brief": True}}
        self.plan = self.manager.preview(("card",), self.selected)

    def test_revoke_before_or_after_uninstall_is_permanent_within_manager(self):
        for first_uninstall in (False, True):
            with self.subTest(first_uninstall=first_uninstall):
                manager = api.CapabilityManager((LOCAL, UPGRADE))
                local, = manager.install("local", LOCAL)
                if first_uninstall:
                    manager.uninstall(local)
                self.assertTrue(manager.revoke(LOCAL))
                self.assertFalse(manager.revoke(LOCAL))
                self.assertFalse(manager.is_current(local))
                with self.assertRaisesRegex(ValueError, "unapproved"):
                    manager.install("local", LOCAL)
                fresh, = manager.install("local", UPGRADE)
                self.assertTrue(manager.is_current(fresh))

    def test_revoke_checks_snapshot_version_and_exact_manifest(self):
        altered = replace(LOCAL, capabilities=REMOTE.capabilities)
        with self.assertRaises(ValueError):
            self.manager.revoke(altered)
        self.assertTrue(self.manager.is_current(self.plan))
        self.assertTrue(self.manager.revoke(UPGRADE))
        with self.assertRaisesRegex(ValueError, "unapproved"):
            self.manager.install("local", UPGRADE)
        self.assertTrue(self.manager.is_current(self.plan))
        self.assertTrue(self.manager.revoke(LOCAL))
        self.assertFalse(self.manager.is_current(self.plan))
        self.assertTrue(self.manager.is_current(self.remote))
        self.assertTrue(self.manager.is_current(self.writer))
        with patch.object(api, "_mock_call") as sink:
            with self.assertRaises(ValueError):
                self.manager.simulate(self.plan, self.selected)
            sink.assert_not_called()

    def test_late_revoke_does_not_touch_upgrade_and_previews_are_collectible(self):
        fresh, = self.manager.install("local", UPGRADE)
        self.assertTrue(self.manager.revoke(LOCAL))
        self.assertTrue(self.manager.is_current(fresh))
        old = ref(self.plan)
        del self.plan
        gc.collect()
        self.assertIsNone(old())

    def test_matching_field_names_with_different_types_never_coerce(self):
        names = ("text", "integer", "boolean")
        caps = tuple(api.Capability(f"op{i}", "lookup", ("key",), (name,), input_types=(name,))
                     for i, name in enumerate(names))
        manifest = api.Manifest("typed", 1, caps)
        manager = api.CapabilityManager((manifest,))
        handles = manager.install("typed", manifest)
        values = ("0", 0, False)
        valid = {item: {"key": value} for item, value in zip(handles, values)}
        plan = manager.preview(names, valid)
        self.assertEqual(len(manager.simulate(plan, valid)), 3)
        with patch.object(api, "_mock_call") as sink:
            for order in list(permutations(values))[1:]:
                swapped = {item: {"key": value} for item, value in zip(handles, order)}
                with self.assertRaises(ValueError):
                    manager.preview(names, swapped)
                with self.assertRaises(ValueError):
                    manager.simulate(plan, swapped)
            sink.assert_not_called()
        for types in (("unknown",), ["text"], ("integer", "text"), (str,)):
            with self.assertRaises(ValueError):
                replace(caps[0], input_types=types)
        with self.assertRaisesRegex(ValueError, "unapproved"):
            manager.install("typed", replace(manifest, capabilities=(replace(caps[0], input_types=()), *caps[1:])))
