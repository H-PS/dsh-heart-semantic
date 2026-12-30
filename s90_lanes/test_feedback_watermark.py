"""Host keeps the progress file independent of the disposable log replica."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.feedback_group_cases import counts, localize, logs, member, undo
from scripts.replay_feedback102 import message
from s90_integrated.schema import ContractError
from s90_lanes.test_feedback_group import group, read, separate


def append(rows, name, event):
    return {**rows, name: rows[name] + [event]}


class WatermarkTests(TestCase):
    def setUp(self):
        from s90_lanes.feedback_watermark import provision
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "progress.db"
        self.binding = dict(group="room", members=[member("right"), member("left")])
        self.creation = provision(self.path, **self.binding)

    def reopen(self, **changes):
        from s90_lanes.feedback_watermark import PinnedFeedbackGroup
        return PinnedFeedbackGroup(self.path, self.creation, **dict(self.binding, **changes))

    def test_stale_peer_and_same_length_replacement_deny_even_the_live_reader(self):
        original = logs(True)
        newer = append(original, "left", undo("left", original["left"]))
        replacement = localize("left", [message(len(newer["left"]), "other")])[0]
        changed = append(original, "left", replacement)
        self.assertTrue(read(group(), changed)["feedback"])
        early = self.reopen()
        self.assertEqual(read(early, original), separate(original, "left"))
        self.assertFalse(read(self.reopen(), newer)["feedback"])
        for stale in original, changed:
            with self.assertRaises(ContractError):
                read(early, stale, "right")
        for who in "left", "right":
            self.assertEqual(read(self.reopen(), newer, who), separate(newer, who))

    def test_expiry_is_group_wide_and_survives_reopen(self):
        original = logs()
        self.assertTrue(read(self.reopen(), original, now=449)["feedback"])
        self.assertFalse(read(self.reopen(), original, "right", 450)["feedback"])
        with self.assertRaises(ContractError):
            read(self.reopen(), original, now=449)
        self.assertFalse(read(self.reopen(), original, now=450)["feedback"])

    def test_incomplete_right_cannot_cost_the_already_seen_left_undo(self):
        original = logs()
        left = append(original, "left", undo("left", original["left"]))
        both = append(left, "right", undo("right", original["right"]))
        read(self.reopen(), original)
        with self.assertRaises(ContractError):
            self.reopen().project(left, through=counts(both), now_utc=30, audience="left")
        with self.assertRaises(ContractError):
            read(self.reopen(), left)
        changed = {**both, "left": original["left"] + localize("left", [message(8, "other")])}
        with self.assertRaises(ContractError):
            read(self.reopen(), changed)
        self.assertFalse(read(self.reopen(), both, "right")["feedback"])

    def test_unknown_reader_and_unrelated_roster_must_not_advance(self):
        original = logs()
        for bad in ("stranger", False):
            with self.assertRaises(ContractError):
                read(self.reopen(), original, bad, 450)
        for options in (dict(group="other"),
                        dict(members=[member("left"), dict(member("right"), stream="other")])):
            with self.assertRaises(ContractError):
                read(self.reopen(**options), original, now=450)
        self.assertTrue(read(self.reopen(), original)["feedback"])

    def test_omitted_peer_rows_cannot_erase_seen_control(self):
        original = logs()
        read(self.reopen(), original)
        newer = append(original, "left", undo("left", original["left"]))
        with self.assertRaises(ContractError):
            self.reopen().project({"left": newer["left"]}, through=counts(newer),
                                  audience="right", now_utc=30)
        with self.assertRaises(ContractError):
            read(self.reopen(), original)
        self.assertFalse(read(self.reopen(), newer)["feedback"])

    def test_missing_or_invalid_peer_count_must_not_erase_seen_control(self):
        original = logs()
        read(self.reopen(), original)
        newer = append(original, "left", undo("left", original["left"]))
        for mark in ({"left": 8}, {"left": 8, "right": True}):
            with self.subTest(mark=mark):
                with self.assertRaises(ContractError):
                    self.reopen().project(newer, through=mark, audience="right", now_utc=30)
                with self.assertRaises(ContractError):
                    read(self.reopen(), original)
        self.assertFalse(read(self.reopen(), newer)["feedback"])

    def test_omitted_empty_peer_is_never_treated_as_a_complete_cut(self):
        with self.assertRaises(ContractError):
            self.reopen().project({"right": []}, through={"right": 0, "left": 0},
                                  audience="right", now_utc=10)
        self.assertEqual(read(self.reopen(), {"left": [], "right": []})["through"], 0)

    def test_overflow_cannot_restore_previously_active_claim(self):
        original = logs()
        original["left"].extend(localize("left", [message(i, f"item-{i}") for i in range(8, 257)]))
        self.assertTrue(read(self.reopen(), original, now=300)["feedback"])
        too_many = append(original, "left", dict(undo("left", original["left"]), claim=7))
        with self.assertRaises(ContractError):
            read(self.reopen(), too_many, now=300)
        with self.assertRaises(ContractError):
            read(self.reopen(), original, now=300)

    def test_rewritten_prefix_with_unseen_undo_cannot_be_replaced_by_other_tail(self):
        original = logs()
        read(self.reopen(), original)
        altered = logs()
        altered["left"][4]["evidence"] = "other"
        altered["left"].append(undo("left", altered["left"]))
        self.assertFalse(read(group(), altered)["feedback"])
        with self.assertRaises(ContractError):
            read(self.reopen(), altered)
        restored = append(original, "left", localize("left", [message(8, "other")])[0])
        self.assertTrue(read(group(), restored)["feedback"])
        with self.assertRaises(ContractError):
            read(self.reopen(), restored)

    def test_unencodable_tail_does_not_roll_back_an_observed_peer_control(self):
        original = logs()
        newer = append(original, "left", undo("left", original["left"]))
        # A scalar-shaped row outside the Python JSON integer limit.
        invalid = dict(undo("right", newer["right"]), claim=10**5000)
        with self.assertRaises(ContractError):
            read(self.reopen(), append(newer, "right", invalid))
        with self.assertRaises(ContractError):
            read(self.reopen(), original)

    def test_non_scalar_unicode_cannot_be_reinterpreted_on_retry(self):
        original = logs()
        read(self.reopen(), original)
        # A surrogate pair and its single Unicode scalar have the same
        # ASCII JSON escapes. Reject the invalid input at observation.
        def more(text):
            return append(original, "right", localize("right", [message(8, "extra", text=text)])[0])
        with self.assertRaises(ContractError):
            read(self.reopen(), more("\ud83c\udf88"))
        with self.assertRaises(ContractError):
            read(self.reopen(), more("🎈"))

    def test_replay_in_flight_loses_to_later_undo(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from unittest.mock import patch
        from s90_lanes.feedback_group import FeedbackGroup

        original = logs()
        newer = append(original, "left", undo("left", original["left"]))
        paused, resume = Event(), Event()
        project = FeedbackGroup.project

        def wait_after_replay(live, rows, **kwargs):
            view = project(live, rows, **kwargs)
            if rows == original:
                paused.set()
                self.assertTrue(resume.wait(10))
            return view

        with patch.object(FeedbackGroup, "project", wait_after_replay), ThreadPoolExecutor(1) as pool:
            older = pool.submit(read, self.reopen(), original)
            try:
                self.assertTrue(paused.wait(10))
                self.assertFalse(read(self.reopen(), newer)["feedback"])
            finally:
                resume.set()
            with self.assertRaisesRegex(ContractError, "superseded"):
                older.result(timeout=10)

    def test_interruption_after_progress_cannot_revive_or_leak_messages(self):
        from unittest.mock import patch
        from s90_lanes.feedback_group import FeedbackGroup
        original = logs(True)
        newer = append(original, "left", undo("left", original["left"]))
        with patch.object(FeedbackGroup, "project", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                read(self.reopen(), newer)
        with self.assertRaises(ContractError):
            read(self.reopen(), original)
        for name in ("left", "right"):
            self.assertEqual(read(self.reopen(), newer, name), separate(newer, name))
        data = self.path.read_bytes()
        for marker in ("right", "left", "effects-", "小花", "小草", "assistant", "delivery-"):
            self.assertNotIn(marker.encode(), data)

    def test_duplicate_stage_even_with_new_evidence_cannot_be_counted(self):
        rows = logs()
        invalid = append(rows, "left", dict(rows["left"][4], seq=8, at_utc=8, previous=5,
                                            evidence="new-display"))
        with self.assertRaisesRegex(ContractError, "repeated"):
            read(self.reopen(), invalid)
        with self.assertRaises(ContractError):
            read(self.reopen(), rows)

    def test_cross_audience_proof_rejected_after_restart(self):
        rows = logs(True)
        rows["left"][6]["proof_evidence"] = rows["right"][9]["evidence"]
        for who in ("left", "right"):
            with self.assertRaisesRegex(ContractError, "ownership"):
                read(self.reopen(), rows, who)

    def test_duplicate_receipt_evidence_is_rejected_before_stage_check(self):
        rows = logs()
        invalid = append(rows, "left", dict(rows["left"][4], seq=8, at_utc=8, previous=5))
        with self.assertRaisesRegex(ContractError, "receipt evidence reused"):
            read(self.reopen(), invalid)
        with self.assertRaises(ContractError):
            read(self.reopen(), rows)

    def test_missing_substituted_or_corrupt_progress_never_auto_provisions(self):
        import sqlite3
        from contextlib import closing
        from s90_lanes.feedback_watermark import PinnedFeedbackGroup, provision
        rows = logs()
        read(self.reopen(), rows)
        with self.assertRaises(FileExistsError):
            provision(self.path, **self.binding)
        with self.assertRaises(ContractError):
            read(PinnedFeedbackGroup(self.path, "other", **self.binding), rows)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE progress SET checksum='corrupt'")
            db.commit()
        with self.assertRaises(ContractError):
            read(self.reopen(), rows)
        self.path.unlink()
        with self.assertRaises(ContractError):
            read(self.reopen(), rows)
        self.assertFalse(self.path.exists())
        provision(self.path, **self.binding)
        with self.assertRaises(ContractError):
            read(self.reopen(), rows)

    def test_earlier_time_delivery_can_still_include_a_new_undo(self):
        rows = logs()
        read(self.reopen(), rows, now=31)
        newer = append(rows, "right", undo("right", rows["right"]))
        with self.assertRaises(ContractError):
            read(self.reopen(), newer, now=30)
        with self.assertRaises(ContractError):
            read(self.reopen(), rows, now=31)
        self.assertFalse(read(self.reopen(), newer, "right", now=31)["feedback"])
