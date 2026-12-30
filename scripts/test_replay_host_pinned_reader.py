"""Distinguish loss of the catalog set from loss of the independent host record."""
from unittest import TestCase
from unittest.mock import patch


class HostReplayTests(TestCase):
    def test_only_independent_pin_closes_joint_rollback(self):
        from scripts import replay_host_pinned_reader as r
        forward = r.lifecycle(True, False)
        self.assertEqual(forward, r.lifecycle(True, True))
        self.assertEqual([p["steps"] for p in forward],
                         [[2, 0, 2], [0, 0, 0], [0, 0, 0], [2, 2, 2]])
        self.assertEqual([p["restart"] for p in forward], [False, False, True, True])

    def test_error_after_first_call_is_not_a_denial(self):
        from scripts import replay_host_pinned_reader as r

        def broken(self, owner, plan, **kwargs):
            r.base.local._call(plan.steps[0], dict(text=r.base.parent.TEXT))
            raise ValueError("partial")

        with patch.object(r.HostPinnedReader, "execute", broken):
            with self.assertRaisesRegex(ValueError, "dispatch mismatch"):
                r.scenario("revoke", 7, False, False)

    def test_no_result_cannot_stand_in_for_explicit_denial(self):
        from scripts import replay_host_pinned_reader as r
        with self.assertRaisesRegex(ValueError, "dispatch mismatch"):
            r.count_dispatch(lambda: None, False)

    def test_actual_locks_and_new_process_restore(self):
        from scripts import replay_host_pinned_reader as r
        case = r.contention(True)
        self.assertEqual(case["busy"], [[True]*3]*2)
        self.assertTrue(case["approval_cleared"])
        self.assertEqual(case["restart"], [True, False, True])

    def test_pin_is_measured_as_reader_input(self):
        from scripts import replay_host_pinned_reader as r
        from scripts.paired_projection import verify_samples
        observed, costs = r.profile(11, True, True)
        verify_samples(costs, r.counts(True))
        self.assertEqual(observed["storage"]["reader"], observed["storage"]["anchor"]+[64])
        self.assertTrue(all(sum(x.values()) == 8 for x in observed["providers"].values()))
