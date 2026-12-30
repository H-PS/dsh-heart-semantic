"""SIM 28–30. All operators, targets and feedback are local fixtures."""
from dataclasses import asdict, replace
import unittest

from .api import Control, Panel, Region, Simulator


ALL = Region(0, 0, 6, 2)
LEFT = Region(0, 0, 2, 2)
MID = Region(2, 0, 4, 2)
RIGHT = Region(4, 0, 6, 2)
PANEL = Panel(10, 31, ALL, (Control("power", 1, LEFT), Control("level", 2, MID),
                            Control("mute", 1, RIGHT, sensitive=True)))


class Fixture(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator(11)
        self.sim.connect(PANEL)
        self.lease = self.sim.grant(17, ALL, ttl=20, simulate=True)

    def read(self, power=False, level=2):
        return self.sim.sample(self.lease, PANEL, ALL, dict(power=power, level=level))

    def approve(self, **goal):
        plan = self.sim.preview(self.lease, goal or dict(power=True))
        return self.sim.confirm(self.lease, plan, self.read())

    def progress(self):
        ticket = self.sim.simulate(self.lease, self.approve(power=True, level=4))
        result = self.sim.verify(self.lease, ticket, self.read(True))
        self.assertEqual((result.status, result.proven_steps), ("progress", 1))
        return self.sim.current_plan(self.lease)

    def finish(self):
        plan = self.progress()
        approval = self.sim.confirm(self.lease, plan, self.read(True))
        ticket = self.sim.simulate(self.lease, approval)
        verdict = self.sim.verify(self.lease, ticket, self.read(True, 4))
        self.assertEqual((verdict.status, verdict.proven_steps), ("complete", 2))
        return self.sim.learn(self.lease)


class Scope(Fixture):
    def test_closed_input(self):
        for bad in ((0, 0, 0, 1), (False, 0, 1, 1), (0, -1, 1, 1), (0, 0, 1.0, 1)):
            self.assertRaises(ValueError, Region, *bad)
        for bad in (Control("level", 1, LEFT), Control("power", 1, MID),
                    Control("level", 1, Region(5, 0, 7, 1))):
            self.assertRaises(ValueError, Panel, 0, 1, ALL, (PANEL.controls[0], bad))
        self.assertRaises(ValueError, Control, "label", 1, LEFT)
        self.assertRaises(ValueError, self.sim.advance, -1)

    def test_same_fields_never_confer_access(self):
        self.assertRaises(ValueError, self.sim.preview, replace(self.lease), {"power": True})
        other = Simulator(11)
        other.connect(PANEL)
        foreign = other.grant(17, ALL, ttl=20, simulate=True)
        self.assertEqual(foreign, self.lease)
        self.assertRaises(ValueError, self.sim.sample, foreign, PANEL, ALL, {})

    def test_mask_and_minimal_diff(self):
        initial = self.sim.sample(self.lease, PANEL, ALL, dict(power=False, level=2, mute=object()))
        self.assertNotIn("mute", repr(initial))
        self.assertEqual(initial.changed, ("power", "level"))
        self.assertEqual(self.read().changed, ())
        self.assertEqual(self.read(level=3).changed, ("level",))
        self.assertEqual(self.sim.sample(self.lease, PANEL, LEFT, {"power": False}).changed, ("power",))
        self.assertEqual((initial.device, initial.window, initial.revision, initial.epoch), (11, 10, 31, 1))
        self.assertEqual(initial.expires - initial.captured, 3)
        self.sim.advance(3)
        self.assertEqual(self.sim.status["retained_frames"], 0)
        self.assertEqual(self.read().changed, initial.changed)

    def test_scope_half_open_and_partial_control(self):
        self.sim.revoke(self.lease)
        region = Region(0, 0, 3, 2)
        lease = self.sim.grant(4, region, ttl=1)
        for panel, box, values in [(replace(PANEL), LEFT, {}), (PANEL, MID, {}),
                                   (PANEL, region, {"level": 2}), (PANEL, LEFT, {"power": 1})]:
            self.assertRaises(ValueError, self.sim.sample, lease, panel, box, values)
        frame = self.sim.sample(lease, PANEL, region, {"power": True})
        self.assertEqual(frame.expires, 1)
        self.assertEqual(frame.readings, (("power", True),))
        self.sim.advance()
        self.assertEqual(self.sim.status["state"], "ready")
        self.assertRaises(ValueError, self.sim.preview, lease, {"power": True})

    def test_transfer_does_not_escalate(self):
        approval = self.approve()
        self.sim.advance(5)
        transferred = self.sim.transfer(self.lease, 2)
        self.assertEqual(transferred.expires, self.lease.expires)
        self.assertFalse(transferred.simulate)
        self.assertEqual(self.sim.status["retained_frames"], 0)
        self.assertRaises(ValueError, self.sim.simulate, self.lease, approval)
        self.assertRaises(ValueError, self.sim.simulate, transferred, approval)
        plan = self.sim.preview(transferred, {"power": True})
        frame = self.sim.sample(transferred, PANEL, ALL, dict(power=False, level=4))
        self.assertRaises(ValueError, self.sim.confirm, transferred, plan, frame)

    def test_stop_revokes_even_after_reconnect(self):
        approval = self.approve()
        self.sim.emergency_stop()
        self.sim.disconnect()
        self.assertRaises(ValueError, self.sim.connect, PANEL)
        self.assertRaises(ValueError, self.sim.grant, 17, ALL, ttl=3)
        self.sim.reset()
        self.sim.connect(PANEL)
        new = self.sim.grant(17, ALL, ttl=2, simulate=True)
        for lease in (self.lease, new):
            self.assertRaises(ValueError, self.sim.simulate, lease, approval)
        self.assertEqual(self.sim.status["simulated_attempts"], 0)

    def test_inflight_cancel_and_target_change(self):
        ticket = self.sim.simulate(self.lease, self.approve())
        self.sim.takeover()
        self.assertEqual(self.sim.status["state"], "manual")
        self.assertEqual(self.sim.status["retained_frames"], 0)
        self.assertRaises(ValueError, self.sim.verify, self.lease, ticket, None)
        self.sim.disconnect()
        self.sim.connect(replace(PANEL, revision=32))
        fresh = self.sim.grant(17, ALL, ttl=5, simulate=True)
        self.assertRaises(ValueError, self.sim.verify, fresh, ticket, None)
        self.assertRaises(ValueError, self.sim.sample, fresh, PANEL, ALL, {})


class Planning(Fixture):
    def test_preview_only_and_exact_types(self):
        for bad in ({}, {"mute": False}, {"power": 0}, {"level": True}, {"level": -1},
                    {"level": 101}, {"level": "5"}, {"foreign": True}):
            self.assertRaises(ValueError, self.sim.preview, self.lease, bad)
        goal = {"level": 0}
        plan = self.sim.preview(self.lease, goal)
        goal["level"] = 10
        self.assertEqual(plan.steps, (("level", 0),))
        self.assertRaises(ValueError, self.sim.simulate, self.lease, None)
        self.assertRaises(ValueError, self.sim.confirm, self.lease, plan, self.read(level=0))
        self.assertEqual(self.sim.status["simulated_attempts"], 0)

    def test_pause_revision_requires_new_confirmation(self):
        approval = self.approve()
        old = self.sim.current_plan(self.lease)
        self.sim.pause(self.lease, old)
        self.assertRaises(ValueError, self.sim.simulate, self.lease, approval)
        new = self.sim.revise(self.lease, old, {"level": 40})
        self.assertGreater(new.revision, old.revision)
        self.assertRaises(ValueError, self.sim.confirm, self.lease, old, self.read())
        fresh = self.sim.confirm(self.lease, new, self.read())
        self.assertRaises(ValueError, self.sim.simulate, self.lease, approval)
        self.sim.simulate(self.lease, fresh)

    def test_cannot_edit_or_ignore_done_steps(self):
        plan = self.progress()
        self.sim.pause(self.lease, plan)
        for goal in (dict(power=False, level=8), dict(level=8), dict(power=True)):
            self.assertRaises(ValueError, self.sim.revise, self.lease, plan, goal)
        new = self.sim.revise(self.lease, plan, dict(power=True, level=8))
        self.assertEqual(new.done, 1)
        self.assertRaises(ValueError, self.sim.confirm, self.lease, new, self.read())
        attempt = self.sim.simulate(self.lease, self.sim.confirm(self.lease, new, self.read(True)))
        result = self.sim.verify(self.lease, attempt, self.read(True, 2))
        self.assertEqual(result.status, "partial")

    def test_observation_invalidates_confirmation(self):
        approval = self.approve()
        self.read()
        self.assertRaises(ValueError, self.sim.simulate, self.lease, approval)
        self.sim.advance(3)
        self.assertEqual(self.sim.status["retained_frames"], 0)
        self.assertEqual(self.sim.status["phase"], "preview")

    def test_pending_ages_into_unknown(self):
        attempt = self.sim.simulate(self.lease, self.approve())
        self.sim.advance(3)
        self.assertEqual(self.sim.status["retained_frames"], 0)
        result = self.sim.verify(self.lease, attempt, self.read(True))
        self.assertEqual(result.status, "unknown")
        self.assertEqual(result.checks, (("power", None), ("level", None)))

    def test_unknown_partial_failure_no_retry(self):
        for observed, status in ((None, "unknown"), ((True, None), "unknown"),
                                 ((True, 5), "partial"), ((False, 2), "failed")):
            with self.subTest(status=status):
                self.setUp()
                approval = self.approve()
                ticket = self.sim.simulate(self.lease, approval)
                frame = self.read(*observed) if observed else None
                verdict = self.sim.verify(self.lease, ticket, frame)
                self.assertEqual(verdict.status, status)
                self.assertEqual(verdict.proven_steps, 0)
                self.assertIs(self.sim.verify(self.lease, ticket, self.read(True)), verdict)
                self.assertRaises(ValueError, self.sim.verify, self.lease, replace(ticket), None)
                self.assertRaises(ValueError, self.sim.simulate, self.lease, approval)
                self.assertRaises(ValueError, self.sim.preview, self.lease, {"power": True})
                self.assertRaises(ValueError, self.sim.learn, self.lease)
                self.assertEqual(self.sim.status["simulated_attempts"], 1)

    def test_stale_forged_or_narrow_evidence_cannot_prove_success(self):
        plan = self.sim.preview(self.lease, {"power": True})
        before = self.read()
        ticket = self.sim.simulate(self.lease, self.sim.confirm(self.lease, plan, before))
        self.assertRaises(ValueError, self.sim.verify, self.lease, ticket, before)
        narrow = self.sim.sample(self.lease, PANEL, LEFT, {"power": True})
        self.assertRaises(ValueError, self.sim.verify, self.lease, ticket, narrow)
        after = self.read(True)
        self.assertRaises(ValueError, self.sim.verify, self.lease, ticket, replace(after))
        verdict = self.sim.verify(self.lease, ticket, after)
        self.assertEqual(verdict.status, "complete")
        self.assertEqual(verdict.checks, (("power", True), ("level", True)))


class Skills(Fixture):
    def derived(self):
        skill = self.finish()
        self.sim.revoke(self.lease)
        self.lease = self.sim.grant(17, ALL, ttl=10, simulate=True)
        return self.sim.reuse(self.lease, skill, dict(power=False, level=8))

    def test_forget_cancels_unissued_derived_steps_including_revisions(self):
        for phase in ("preview", "paused", "confirmed", "revised"):
            with self.subTest(phase=phase):
                self.setUp()
                plan = self.derived()
                approval = None
                if phase in ("paused", "revised"):
                    self.sim.pause(self.lease, plan)
                if phase == "revised":
                    plan = self.sim.revise(self.lease, plan, dict(power=False, level=9))
                if phase in ("confirmed", "revised"):
                    approval = self.sim.confirm(self.lease, plan, self.read(True, 4))
                self.sim.forget()
                self.sim.forget()
                self.assertIsNone(self.sim.current_plan(self.lease))
                self.assertEqual(self.sim.status["phase"], "idle")
                self.assertRaises(ValueError, self.sim.revise, self.lease, plan, dict(power=False))
                self.assertRaises(ValueError, self.sim.confirm, self.lease, plan, self.read(True, 4))
                self.assertRaises(ValueError, self.sim.simulate, self.lease, approval)
                self.assertEqual(self.sim.status["simulated_attempts"], 2)

    def test_forget_settles_pending_attempt_without_proving_or_repeating_it(self):
        plan = self.derived()
        approval = self.sim.confirm(self.lease, plan, self.read(True, 4))
        ticket = self.sim.simulate(self.lease, approval)
        self.sim.forget()
        verdict = self.sim.verify(self.lease, ticket, self.read(False, 4))
        self.assertEqual((verdict.status, verdict.proven_steps), ("unknown", 0))
        self.assertIs(self.sim.verify(self.lease, ticket, None), verdict)
        self.assertIsNone(self.sim.current_plan(self.lease))
        self.assertRaises(ValueError, self.sim.preview, self.lease, dict(power=False))
        self.assertRaises(ValueError, self.sim.simulate, self.lease, approval)
        self.assertEqual(self.sim.status["simulated_attempts"], 3)

    def test_forget_after_progress_preserves_receipt_and_stops_suffix(self):
        plan = self.derived()
        approval = self.sim.confirm(self.lease, plan, self.read(True, 4))
        ticket = self.sim.simulate(self.lease, approval)
        receipt = self.sim.verify(self.lease, ticket, self.read(False, 4))
        current = self.sim.current_plan(self.lease)
        self.sim.forget()
        self.assertEqual(self.sim.status["phase"], "partial")
        self.assertEqual(receipt.proven_steps, 1)
        self.assertIs(self.sim.verify(self.lease, ticket, None), receipt)
        self.assertRaises(ValueError, self.sim.confirm, self.lease, current, self.read(False, 4))
        self.assertRaises(ValueError, self.sim.learn, self.lease)
        self.assertEqual(self.sim.status["simulated_attempts"], 3)

    def test_forget_does_not_cancel_independent_manual_confirmation(self):
        self.finish()
        plan = self.sim.preview(self.lease, dict(power=False, level=8))
        approval = self.sim.confirm(self.lease, plan, self.read(True, 4))
        self.sim.forget()
        ticket = self.sim.simulate(self.lease, approval)
        self.assertEqual(self.sim.verify(self.lease, ticket, self.read(False, 4)).status, "progress")

    def test_parameterized_preview_and_reauthorization(self):
        skill = self.finish()
        self.assertEqual(asdict(skill), dict(version=1, target_revision=31,
                         parameters=(("power", 1, "bool"), ("level", 2, "int[0,100]"))))
        params = dict(level=50, power=False)
        self.assertRaises(ValueError, self.sim.reuse, self.lease, skill, params)
        self.sim.revoke(self.lease)
        lease = self.sim.grant(17, ALL, ttl=5, simulate=True)
        for bad in ({"power": True}, dict(params, mute=False), dict(params, level=True)):
            self.assertRaises(ValueError, self.sim.reuse, lease, skill, bad)
        self.assertRaises(ValueError, self.sim.reuse, lease, replace(skill), params)
        plan = self.sim.reuse(lease, skill, params)
        self.assertEqual(plan.steps, (("power", False), ("level", 50)))
        self.assertEqual(self.sim.status["phase"], "preview")
        self.assertEqual(self.sim.status["simulated_attempts"], 2)

    def test_template_invalidations(self):
        skill = self.finish()
        first, second, third = PANEL.controls
        for panel, owner, region in (
            (PANEL, 18, ALL), (PANEL, 17, LEFT), (replace(PANEL, revision=32), 17, ALL),
            (replace(PANEL, controls=(replace(first, version=2), second, third)), 17, ALL),
            (replace(PANEL, controls=(replace(first, kind="mute"), second)), 17, ALL),
            (replace(PANEL, controls=(replace(first, sensitive=True), second)), 17, ALL),
        ):
            self.sim.disconnect()
            self.sim.connect(panel)
            lease = self.sim.grant(owner, region, ttl=2, simulate=True)
            self.assertRaises(ValueError, self.sim.reuse, lease, skill, dict(power=True, level=4))
        self.sim.disconnect()
        self.sim.connect(PANEL)
        self.sim.forget()
        lease = self.sim.grant(17, ALL, ttl=2, simulate=True)
        self.assertRaises(ValueError, self.sim.reuse, lease, skill, dict(power=True, level=4))


if __name__ == "__main__":
    unittest.main()
