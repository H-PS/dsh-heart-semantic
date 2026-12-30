"""Crash probes for observation writes, with fresh progress as a negative control."""
from unittest import TestCase
from unittest.mock import patch

from scripts import replay_review_progress as replay


class ReviewProgressTests(TestCase):
    def test_real_update_rolls_back_only_before_commit(self):
        for boundary, accepted in (("before", True), ("after", False)):
            with self.subTest(boundary=boundary):
                row = replay.trial("both", boundary, 11)
                self.assertEqual(row["changed"], 1)
                self.assertEqual(row["pinned"]["old_allowed"], accepted)
                self.assertTrue(row["fresh"]["old_allowed"])
                for arm in ("pinned", "fresh"):
                    self.assertEqual(row[arm]["revisions"], [1, 1, 2, 2])
                    self.assertTrue(row[arm]["wrong_session_rejected"])
                    self.assertTrue(row[arm]["unapproved_rejected"])

    def test_peer_and_time_cannot_substitute_for_each_other(self):
        for change in ("peer", "clock"):
            with self.subTest(change=change):
                row = replay.trial(change, "after", 23)
                self.assertFalse(row["pinned"]["old_allowed"])
                self.assertTrue(row["fresh"]["old_allowed"])
                self.assertEqual(row["changed"], 1)

    def test_unchanged_publication_has_no_write(self):
        row = replay.trial("neither", "after", 47)
        self.assertEqual(row["changed"], 0)
        self.assertTrue(row["pinned"]["old_allowed"])

    def test_replacing_committed_progress_must_fail(self):
        with patch.object(replay, "_pinned", replay._fresh):
            with self.assertRaisesRegex(ValueError, "old cut"):
                replay.trial("peer", "after", 11)
