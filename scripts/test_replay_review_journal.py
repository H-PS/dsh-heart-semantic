"""Keep the development panel paired and sensitive to wrong recovery points."""
from unittest import TestCase
from unittest.mock import patch

from scripts import replay_review_journal as replay


class ReplayTests(TestCase):
    def test_restart_differs_from_rebuilding_the_private_reader(self):
        for case in ("approved", "published", "manual", "withdrawn"):
            with self.subTest(case=case):
                trial = replay.compare(("left", "right"), "left", case)
                self.assertEqual(trial["journal"]["edition"], trial["steady"]["edition"])
                self.assertEqual(trial["fresh"]["edition"] == trial["steady"]["edition"],
                                 case == "approved")

    def test_replayed_edition_must_match_content_and_not_just_revision(self):
        trial = replay.compare(("left", "right"), "right", "published")
        trial["journal"]["edition"] = trial["fresh"]["edition"]
        with self.assertRaisesRegex(ValueError, "edition mismatch"):
            replay.validate(trial)

    def test_no_restore_without_reviewer_or_after_expiry(self):
        for case in ("rejected", "expired", "peer"):
            trial = replay.compare(("left", "right"), "right", case)
            self.assertEqual(trial["journal"]["revision"],
                             {"rejected": 1, "expired": 3, "peer": 2}[case])
            self.assertTrue(trial["journal"]["blocked"])
            self.assertEqual(trial["journal"]["pending"], 0)

    def test_no_fresh_reader_substitution(self):
        with patch.object(replay, "_reopen", lambda root, data, state: replay._fresh(root, data)):
            with self.assertRaisesRegex(ValueError, "edition mismatch"):
                replay.compare(("left", "right"), "left", "manual")

    def test_same_inputs_do_not_depend_on_order(self):
        names = ("left", "right")
        forward = replay.compare(names, "left", "withdrawn")
        backward = replay.compare(names, "left", "withdrawn", reverse=True)
        self.assertEqual(forward, backward)
        self.assertNotEqual(forward["input"], replay.compare(names, "right", "withdrawn")["input"])

    def test_exit_ledger_and_recovered_edition_are_separate(self):
        for point, writes, revision in (("before", 2, 1), ("after", 3, 2)):
            replay.check_exit("publish", point, writes, revision, False)
            with self.assertRaises(ValueError):
                replay.check_exit("publish", point, writes, 3-revision, False)
            with self.assertRaises(ValueError):
                replay.check_exit("publish", point, writes, revision, True)
        # A pre-commit exit on withdrawal loses the edition write, but the
        # separately pinned input forces re-retirement on the next read.
        replay.check_exit("withdraw", "before", 3, 3, False)
        with self.assertRaises(ValueError):
            replay.check_exit("withdraw", "before", 4, 3, False)
