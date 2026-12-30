"""Cross-plan and cross-grant checks on synthetic control readings."""
from dataclasses import replace
import gc
from itertools import permutations, product
import unittest
from weakref import ref

from .api import Simulator
from .test_device import ALL
from .test_invariants import PANEL


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator(11)
        self.sim.connect(PANEL)
        self.lease = self.sim.grant(17, ALL, ttl=10, simulate=True)

    def observe(self, readings):
        return self.sim.sample(self.lease, PANEL, ALL, readings)

    def step(self, plan, readings):
        approval = self.sim.confirm(self.lease, plan, self.observe(readings))
        ticket = self.sim.simulate(self.lease, approval)
        kind, target = plan.steps[plan.done]
        readings[kind] = target
        verdict = self.sim.verify(self.lease, ticket, self.observe(readings))
        self.assertEqual(verdict.proven_steps, plan.done + 1)
        return ticket, verdict

    def test_renewal_requires_every_proven_step_and_no_missing_readings(self):
        initial = dict(power=True, level=3, mute=True)
        targets = dict(power=False, level=0, mute=False)
        changes = [(None, False), *product(targets, (False, True))]
        phases = ("preview", "paused", "confirmed")
        cases = product(permutations(targets), (1, 2), phases, changes)
        for order, done, phase, (change, missing) in cases:
            with self.subTest(order=order, done=done, phase=phase, change=change, missing=missing):
                self.setUp()
                readings = initial.copy()
                plan = self.sim.preview(self.lease, {key: targets[key] for key in order})
                for _ in range(done):
                    self.step(plan, readings)
                    plan = self.sim.current_plan(self.lease)
                if phase == "paused":
                    self.sim.pause(self.lease, plan)
                elif phase == "confirmed":
                    self.sim.confirm(self.lease, plan, self.observe(readings))
                self.sim.advance(2)
                if change is not None:
                    alternate = initial if change in order[:done] else targets
                    readings[change] = None if missing else alternate[change]
                self.observe(readings)
                self.sim.advance()
                expected = "paused" if phase == "paused" else "preview"
                if missing or change in order[:done]:
                    expected = "unknown"
                self.assertEqual(self.sim.status["phase"], expected)
                self.assertEqual(self.sim.status["simulated_attempts"], done)

    def test_only_live_original_tickets_replay_until_lease_expiry(self):
        readings = dict(power=False, level=3, mute=False)
        discarded = []
        for index in range(65):
            plan = self.sim.preview(self.lease, dict(power=not readings["power"]))
            ticket, verdict = self.step(plan, readings)
            if index == 0:
                first, receipt = ticket, verdict
            else:
                discarded.append(ref(ticket))
        del ticket
        gc.collect()
        self.assertTrue(all(handle() is None for handle in discarded))
        self.sim.advance(9)
        self.assertEqual(self.sim.status["retained_frames"], 0)
        self.assertRaises(ValueError, self.sim.verify, self.lease, replace(first), None)
        self.assertIs(self.sim.verify(self.lease, first, None), receipt)
        self.sim.advance()
        fresh = self.sim.grant(17, ALL, ttl=10, simulate=True)
        self.assertRaises(ValueError, self.sim.verify, fresh, first, None)

    def test_successful_reuse_keeps_original_window_and_requires_another_grant(self):
        readings = dict(power=False, level=3, mute=False)
        self.step(self.sim.preview(self.lease, dict(power=True)), readings)
        skill = self.sim.learn(self.lease)
        self.sim.revoke(self.lease)
        self.lease = self.sim.grant(17, ALL, ttl=10, simulate=True)
        plan = self.sim.reuse(self.lease, skill, dict(power=False))
        self.step(plan, readings)
        self.assertRaises(ValueError, self.sim.reuse, self.lease, skill, dict(power=True))
        self.sim.disconnect()
        self.sim.connect(replace(PANEL, window=0))
        foreign = self.sim.grant(17, ALL, ttl=10, simulate=True)
        self.assertRaises(ValueError, self.sim.reuse, foreign, skill, dict(power=True))
        self.assertEqual(self.sim.status["phase"], "idle")
