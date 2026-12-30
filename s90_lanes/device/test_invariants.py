"""Safety checks throughout an observed, serialized simulation."""
from dataclasses import replace
import gc
import unittest
from weakref import ref

from .api import Control, Panel, Simulator
from .test_device import ALL, LEFT, MID, RIGHT


PANEL = Panel(10, 31, ALL, (Control("power", 1, LEFT), Control("level", 2, MID),
                            Control("mute", 1, RIGHT)))


class Invariants(unittest.TestCase):
    def setUp(self):
        self.sim = Simulator(11)
        self.sim.connect(PANEL)
        self.lease = self.sim.grant(17, ALL, ttl=30, simulate=True)

    def read(self, power=True, level=2, mute=False):
        return self.sim.sample(self.lease, PANEL, ALL, dict(power=power, level=level, mute=mute))

    def start(self):
        plan = self.sim.preview(self.lease, dict(power=True, level=4))
        return self.sim.simulate(self.lease, self.sim.confirm(self.lease, plan, self.read(False)))

    def progress(self):
        ticket = self.start()
        verdict = self.sim.verify(self.lease, ticket, self.read())
        self.assertEqual(verdict.status, "progress")
        return self.sim.current_plan(self.lease), ticket, verdict

    def finish(self):
        plan, first, progress = self.progress()
        approval = self.sim.confirm(self.lease, plan, self.read())
        last = self.sim.simulate(self.lease, approval)
        complete = self.sim.verify(self.lease, last, self.read(level=4))
        self.assertEqual(complete.status, "complete")
        return (first, progress), (last, complete)

    def test_transient_narrow_drift_cannot_be_erased_by_final_frame(self):
        ticket = self.start()
        self.read(mute=None)
        mismatch = self.sim.sample(self.lease, PANEL, RIGHT, dict(mute=True))
        for _ in range(50):
            self.read()
        self.assertLessEqual(self.sim.status["retained_frames"], 2)
        result = self.sim.verify(self.lease, ticket, self.read())
        self.assertEqual((result.status, result.proven_steps), ("partial", 0))
        self.assertEqual(dict(result.checks), dict(power=True, level=True, mute=False))
        self.assertEqual([(i.kind, i.held, i.reference, i.observed) for i in result.issues],
                         [("mute", False, ticket.approval.before_sequence, mismatch.sequence)])
        self.assertIs(self.sim.verify(self.lease, ticket, None), result)
        self.assertRaises(ValueError, self.sim.learn, self.lease)

    def test_explicit_gap_is_unknown_even_if_restored(self):
        ticket = self.start()
        gap = self.sim.sample(self.lease, PANEL, MID, {})
        self.read(level=None)
        result = self.sim.verify(self.lease, ticket, self.read())
        self.assertEqual(result.status, "unknown")
        self.assertIsNone(dict(result.checks)["level"])
        self.assertEqual(result.issues[0].observed, gap.sequence)

    def test_narrow_target_and_out_of_scope_samples_have_no_veto(self):
        ticket = self.start()
        self.sim.sample(self.lease, PANEL, LEFT, {})
        self.sim.sample(self.lease, PANEL, MID, dict(level=2))
        self.assertRaises(ValueError, self.sim.sample, self.lease, replace(PANEL), RIGHT, dict(mute=True))
        self.assertRaises(ValueError, self.sim.sample, self.lease, PANEL, MID, dict(mute=True))
        result = self.sim.verify(self.lease, ticket, self.read())
        self.assertEqual(result.status, "progress")
        self.assertFalse(result.issues)

    def test_gap_between_steps_blocks_new_confirmation_and_preserves_prior_receipt(self):
        for value, phase in [(True, "partial"), (None, "unknown")]:
            with self.subTest(value=value):
                self.setUp()
                plan, ticket, receipt = self.progress()
                changed = self.sim.sample(self.lease, PANEL, RIGHT, dict(mute=value))
                self.assertRaises(ValueError, self.sim.confirm, self.lease, plan, self.read())
                self.assertEqual(self.sim.status["phase"], phase)
                self.assertEqual(self.sim.status["simulated_attempts"], 1)
                self.assertIs(self.sim.verify(self.lease, ticket, None), receipt)
                issue, = self.sim.invariant_issues(self.lease)
                self.assertEqual((issue.kind, issue.reference, issue.observed),
                                 ("mute", receipt.observed_sequence, changed.sequence))
                self.sim.revoke(self.lease)
                self.assertRaises(ValueError, self.sim.invariant_issues, self.lease)
                new = self.sim.grant(18, ALL, ttl=10)
                self.assertFalse(self.sim.invariant_issues(new))

    def test_confirmed_or_paused_prefix_cannot_hide_drift(self):
        for paused in (True, False):
            with self.subTest(paused=paused):
                self.setUp()
                plan, _, _ = self.progress()
                approval = self.sim.confirm(self.lease, plan, self.read())
                if paused:
                    self.sim.pause(self.lease, plan)
                self.read(mute=True)
                self.read()
                self.assertEqual(self.sim.status["phase"], "partial")
                self.assertRaises(ValueError, self.sim.simulate, self.lease, approval)
                self.assertRaises(ValueError, self.sim.revise, self.lease, plan, dict(power=True, level=6))

    def test_prefix_observation_retention_expires_without_carrying_raw_values(self):
        plan, _, _ = self.progress()
        self.sim.pause(self.lease, plan)
        self.sim.advance(2)
        self.sim.sample(self.lease, PANEL, MID, dict(level=2))
        self.sim.advance(1)
        self.assertEqual(self.sim.status["phase"], "unknown")
        self.assertEqual(self.sim.status["retained_frames"], 1)
        self.assertRaises(ValueError, self.sim.revise, self.lease, plan, dict(power=True, level=6))
        self.sim.advance(2)
        self.assertEqual(self.sim.status["retained_frames"], 0)

    def test_clean_resampling_refreshes_only_with_new_full_evidence(self):
        plan, _, _ = self.progress()
        self.sim.pause(self.lease, plan)
        for _ in range(4):
            self.sim.advance(2)
            self.read()
            self.assertEqual(self.sim.status["retained_frames"], 1)
        updated = self.sim.revise(self.lease, plan, dict(power=True, level=6))
        ticket = self.sim.simulate(self.lease, self.sim.confirm(self.lease, updated, self.read()))
        self.sim.sample(self.lease, PANEL, MID, dict(level=5))
        verdict = self.sim.verify(self.lease, ticket, self.read(level=6))
        self.assertEqual((verdict.status, verdict.proven_steps), ("complete", 2))
        self.assertEqual(self.sim.learn(self.lease).target_revision, PANEL.revision)

    def test_observed_drift_survives_timeout_and_prevents_late_success(self):
        ticket = self.start()
        self.read(level=9)
        self.sim.advance(3)
        self.assertEqual(self.sim.status["retained_frames"], 0)
        result = self.sim.verify(self.lease, ticket, self.read())
        self.assertEqual(result.status, "unknown")
        self.assertEqual(dict(result.checks), dict(power=None, level=False, mute=None))
        self.assertEqual(len(result.issues), 1)

    def test_incomplete_or_contradictory_full_frames_do_not_renew_prefix(self):
        for phase in ("preview", "paused", "confirmed"):
            for change in (dict(power=None), dict(power=False), dict(level=None)):
                with self.subTest(phase=phase, change=change):
                    self.setUp()
                    plan, ticket, receipt = self.progress()
                    if phase == "paused":
                        self.sim.pause(self.lease, plan)
                    elif phase == "confirmed":
                        self.sim.confirm(self.lease, plan, self.read())
                    self.sim.advance(2)
                    self.read(**change)
                    self.sim.advance(1)
                    self.assertEqual(self.sim.status["phase"], "unknown")
                    self.assertEqual(self.sim.status["retained_frames"], 1)
                    self.assertIs(self.sim.verify(self.lease, ticket, None), receipt)
                    self.assertRaises(ValueError, self.sim.confirm, self.lease, plan, self.read())
                    self.assertEqual(self.sim.status["simulated_attempts"], 1)

    def test_clean_evidence_before_expiry_can_reestablish_prefix(self):
        plan, _, _ = self.progress()
        self.sim.advance()
        self.read(power=None)
        self.sim.advance()
        restored = self.read(level=3)
        self.sim.advance()
        approval = self.sim.confirm(self.lease, plan, restored)
        ticket = self.sim.simulate(self.lease, approval)
        drift = self.sim.sample(self.lease, PANEL, LEFT, dict(power=False))
        result = self.sim.verify(self.lease, ticket, self.read(level=4))
        self.assertEqual((result.status, result.proven_steps), ("partial", 1))
        issue, = result.issues
        self.assertEqual((issue.kind, issue.reference, issue.observed),
                         ("power", restored.sequence, drift.sequence))

    def test_prior_receipts_survive_next_plan_but_not_revocation(self):
        receipts = self.finish()
        plan = self.sim.preview(self.lease, dict(power=False))
        approval = self.sim.confirm(self.lease, plan, self.read(level=4))
        pending = self.sim.simulate(self.lease, approval)
        after = self.read(False, level=4)
        prior_status = self.sim.status
        for ticket, receipt in receipts:
            with self.subTest(status=receipt.status):
                self.assertRaises(ValueError, self.sim.verify, self.lease, replace(ticket), after)
                self.assertIs(self.sim.verify(self.lease, ticket, after), receipt)
                self.assertEqual(self.sim.status, prior_status)
        self.assertEqual(self.sim.verify(self.lease, pending, after).status, "complete")
        self.sim.revoke(self.lease)
        new = self.sim.grant(17, ALL, ttl=10, simulate=True)
        for ticket, _ in receipts:
            self.assertRaises(ValueError, self.sim.verify, new, ticket, None)

    def test_receipt_cache_does_not_pin_discarded_tickets(self):
        _, ticket, receipt = self.progress()
        reference = ref(ticket)
        del ticket
        gc.collect()
        self.assertIsNone(reference())
        self.assertEqual(receipt.status, "progress")

    def test_skill_rejects_other_window_even_with_matching_versions(self):
        self.finish()
        skill = self.sim.learn(self.lease)
        params = dict(power=False, level=5)
        self.sim.disconnect()
        self.sim.connect(replace(PANEL, window=12))
        other = self.sim.grant(17, ALL, ttl=10, simulate=True)
        self.assertRaises(ValueError, self.sim.reuse, other, skill, params)
        self.assertIsNone(self.sim.current_plan(other))
        self.sim.disconnect()
        self.sim.connect(replace(PANEL))
        fresh = self.sim.grant(17, ALL, ttl=10, simulate=True)
        self.assertEqual(self.sim.reuse(fresh, skill, params).window, PANEL.window)
        self.assertEqual(self.sim.status["phase"], "preview")
        self.assertEqual(self.sim.status["simulated_attempts"], 2)


if __name__ == "__main__":
    unittest.main()
