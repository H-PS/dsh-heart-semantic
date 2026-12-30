"""Recovery must match the intended version, including after a real process exit."""
from unittest import TestCase
from unittest.mock import patch


class WriterReplayTests(TestCase):
    def test_calibration_distinguishes_interrupted_and_lost_confirmation(self):
        from scripts import replay_host_catalog_writer as r
        rows = r.lifecycle(True, False)
        self.assertEqual([x["steps"] for x in rows],
                         [[2, 0, 2], [0, 0, 0], [0, 0, 0], [2, 2, 2]])
        self.assertEqual([x["recovery"] for x in rows],
                         ["replay", "blocked", "confirm", "unchanged"])
        self.assertEqual([x["exit"] for x in rows], [[83, 83]]*3 + [[0, 0]])

    def test_four_exit_points_do_not_conflate_old_state_with_new_authority(self):
        from scripts import replay_host_catalog_writer as r
        rows = [r.interrupt(i) for i in range(4)]
        self.assertEqual([x["code"] for x in rows], [81, 82, 83, 84])
        self.assertEqual([x["changed"] for x in rows], [False, False, True, True])
        self.assertEqual([x["steps"] for x in rows], [2, 0, 0, 0])
        self.assertEqual([x["recovery"] for x in rows], ["initial", "replay", "confirm", "current"])

    def test_recovery_cannot_succeed_by_returning_without_publication(self):
        from scripts import replay_host_catalog_writer as r
        with patch.object(r.HostCatalogWriter, "finish", return_value=None):
            with self.assertRaisesRegex(ValueError, "confirmation mismatch"):
                r.scenario("upgrade", 0, False, False)

    def test_measured_pairs_follow_the_same_lifecycle(self):
        from scripts import replay_host_catalog_writer as r
        from scripts.paired_projection import verify_samples
        changes, costs = r.profile(11, True, True)
        verify_samples(costs, r.counts(True))
        self.assertEqual(changes, {arm: {"install": 2, "uninstall": 2} for arm in r.ARMS})

    def test_synchronization_does_not_release_the_three_locks(self):
        from scripts import replay_host_catalog_writer as r
        result = r.lock_scope()
        self.assertEqual(result, [[True]*3, [True]*3, [False]*3])

    def test_mixed_stores_require_an_explicit_rejection(self):
        from scripts import replay_host_catalog_writer as r
        with patch.object(r.HostCatalogWriter, "revoke", return_value=False):
            with self.assertRaisesRegex(ValueError, "mixed state accepted"):
                r.scenario("revoke", 3, True, False)

    def test_mixed_stores_cannot_change_even_on_rejection(self):
        from scripts import replay_host_catalog_writer as r

        def broken(writer, owner):
            writer._change._paths[1].write_bytes(b"unavailable")
            raise ValueError("rejected after writing")

        with patch.object(r.HostCatalogWriter, "finish", broken):
            with self.assertRaisesRegex(ValueError, "modified mixed state"):
                r.scenario("revoke", 3, True, False)

    def test_second_writer_must_complete_publication_before_next_transition(self):
        from scripts import replay_host_catalog_writer as r
        self.assertEqual(r.overlap(), dict(pending_blocked=True, completed=True,
                                           advanced=True, late_blocked=True))
