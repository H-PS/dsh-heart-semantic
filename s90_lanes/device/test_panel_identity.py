"""SIM 28–30. A panel description can outlive the window it describes."""
from dataclasses import asdict, replace

from .api import Panel
from .test_device import ALL, LEFT, MID, PANEL, Fixture


class WindowContinuity(Fixture):
    def test_continuity_is_not_a_shared_number_or_empty_marker(self):
        for invalid in (None, False, PANEL.window, "window", object()):
            with self.subTest(value=type(invalid)):
                self.assertRaises(ValueError, replace, PANEL, _instance=invalid)

    def test_rebuilt_window_cannot_inherit_preview_with_recycled_numbers(self):
        skill = self.finish()
        self.sim.disconnect()
        new = Panel(PANEL.window, PANEL.revision, ALL, PANEL.controls)
        self.sim.connect(new)
        lease = self.sim.grant(17, ALL, ttl=10, simulate=True)
        params = dict(power=False, level=2)
        self.assertRaises(ValueError, self.sim.reuse, lease, skill, params)
        self.assertIsNone(self.sim.current_plan(lease))
        self.assertEqual(self.sim.status["simulated_attempts"], 2)
        # The valid grant still supports independent previews, without old frames.
        self.assertRaises(ValueError, self.sim.sample, lease, PANEL, ALL, params)
        plan = self.sim.preview(lease, params)
        self.assertEqual(plan.done, 0)
        self.assertEqual(self.sim.status["phase"], "preview")
        self.assertEqual(self.sim.sample(lease, new, ALL, params).changed, ("power", "level"))

    def test_a_valid_reuse_does_not_discard_the_original_binding(self):
        skill = self.finish()
        self.sim.revoke(self.lease)
        lease = self.sim.grant(17, ALL, ttl=10, simulate=True)
        self.sim.reuse(lease, skill, dict(level=2, power=False))
        self.sim.takeover()
        self.sim.disconnect()
        self.sim.connect(Panel(PANEL.window, PANEL.revision, ALL, PANEL.controls))
        fresh = self.sim.grant(17, ALL, ttl=10, simulate=True)
        self.assertRaises(ValueError, self.sim.reuse, fresh, skill, dict(level=2, power=False))
        self.assertIsNone(self.sim.current_plan(fresh))

    def test_reconnect_does_not_rebind_old_confirmations_or_frames(self):
        before = self.read()
        plan = self.sim.preview(self.lease, dict(power=True))
        approval = self.sim.confirm(self.lease, plan, before)
        self.sim.emergency_stop()
        self.sim.reset()
        successor = replace(PANEL)
        self.sim.connect(successor)
        fresh = self.sim.grant(17, ALL, ttl=10, simulate=True)
        self.assertRaises(ValueError, self.sim.simulate, fresh, approval)
        next_plan = self.sim.preview(fresh, dict(power=True))
        self.assertRaises(ValueError, self.sim.confirm, fresh, next_plan, before)
        self.assertRaises(ValueError, self.sim.sample, fresh, PANEL, ALL, {})
        self.assertEqual(self.sim.status["retained_frames"], 0)
        self.assertEqual(self.sim.status["simulated_attempts"], 0)


class TargetPosition(Fixture):
    def test_switching_two_target_boxes_invalidates_the_template(self):
        skill = self.finish()
        power, level, mute = PANEL.controls
        moved = replace(PANEL, controls=(replace(power, box=MID), replace(level, box=LEFT), mute))
        self.sim.disconnect()
        self.sim.connect(moved)
        fresh = self.sim.grant(17, ALL, ttl=10, simulate=True)
        self.assertRaises(ValueError, self.sim.reuse, fresh, skill, dict(level=2, power=False))
        self.assertIsNone(self.sim.current_plan(fresh))
        self.assertEqual(self.sim.status["phase"], "idle")
        self.assertEqual(self.sim.status["simulated_attempts"], 2)

    def test_reordering_descriptions_and_unrelated_changes_keep_the_targets(self):
        skill = self.finish()
        power, level, mute = PANEL.controls
        continued = replace(PANEL, controls=(replace(mute, version=8), level, power))
        self.sim.disconnect()
        self.sim.connect(continued)
        lease = self.sim.grant(17, ALL, ttl=10, simulate=True)
        params = dict(level=0, power=False)
        plan = self.sim.reuse(lease, skill, params)
        self.assertEqual(plan.steps, (("power", False), ("level", 0)))
        self.assertEqual(self.sim.status["phase"], "preview")
        self.assertEqual(self.sim.status["simulated_attempts"], 2)
        self.assertEqual(asdict(skill), dict(version=1, target_revision=31,
                         parameters=(("power", 1, "bool"), ("level", 2, "int[0,100]"))))
        self.assertEqual(self.sim.sample(lease, continued, ALL, dict(mute=object(), **params)).readings,
                         (("level", 0), ("power", False)))
