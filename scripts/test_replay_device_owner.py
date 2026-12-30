from copy import deepcopy
from unittest import TestCase

from scripts import replay_device_owner as replay


class ReplayOwnership(TestCase):
    def test_pending_cannot_be_completed_even_when_access_is_denied(self):
        rows = replay.panel(True)
        rows['both']['fork/settle/stop/journal']['receipt'] = ['complete', True, 1]
        with self.assertRaisesRegex(ValueError, 'interruption result'):
            replay.validate(rows, True)

    def test_reserved_number_cannot_hide_behind_identical_refusals(self):
        rows = replay.panel(True, reverse=True)
        rows['both']['deepcopy/attempt/expiry/journal']['receipt'] = ['unknown', False, None]
        with self.assertRaisesRegex(ValueError, 'interruption result'):
            replay.validate(rows, True)

    def test_distinct_ablations_and_trace_completeness(self):
        rows = replay.panel(True)
        self.assertEqual(rows, replay.panel(True, reverse=True))
        self.assertEqual([sum(r['accepted'] for r in rows[arm].values()) for arm in replay.ARMS],
                         [3, 1, 2, 0])
        for mode in ('missing arm', 'missing cut', 'wrong type', 'same counts'):
            broken = deepcopy(rows)
            observed = broken['process_guard']
            if mode == 'missing arm':
                del broken['copy_guard']
            elif mode == 'missing cut':
                del observed['copy/read/transfer/memory']
            elif mode == 'wrong type':
                observed['copy/read/transfer/memory']['accepted'] = 1
            else:
                observed['copy/read/transfer/memory']['accepted'] = False
                observed['fork/settle/stop/journal']['accepted'] = True
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                replay.validate(broken, True)

    def test_deepcopy_without_window_continuity_still_refuses_original_panel(self):
        with replay.guard_selection('prior'):
            twin = deepcopy(replay.prepare(None, 'read'))
            sim, lease, approval, panel = twin
            self.assertIsNot(panel, replay.PANEL)
            with self.assertRaisesRegex(ValueError, 'unapproved source'):
                sim.sample(lease, replay.PANEL, replay.ALL, {})
            replay.exercise(twin, 'read')

    def test_same_process_success_and_retry_do_not_depend_on_arm(self):
        self.assertEqual(len(set(replay.keys(False))), 108)
        proof, costs = replay.measure(11, True, True)
        replay.paired.verify_samples(costs, replay.counts(True))
        self.assertEqual(set(proof), set(replay.ARMS))
        self.assertEqual(replay.ordinary(), ('complete', 1, True, {
            'state': 'ready', 'phase': 'idle', 'simulated_attempts': 1, 'retained_frames': 0}))
