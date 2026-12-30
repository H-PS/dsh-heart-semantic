"""Sensitivity of the paired review experiment to stale and missing results."""
from unittest import TestCase

from scripts import replay_resident_review as replay


class ResidentReplayTests(TestCase):
    def trial(self, case="published", reverse=False):
        timer = replay.paired.Timings()
        result = replay.compare(("left", "right"), "left", case, timer, 1, reverse)
        replay.paired.verify_samples(timer.report(), dict.fromkeys(replay.ARMS, 1))
        return result

    def test_rotated_restarts_agree_with_control(self):
        for case in ("approved", "withdrawn"):
            with self.subTest(case=case):
                row = self.trial(case)
                self.assertEqual(row, self.trial(case, True))
                self.assertEqual(row["fresh"]["revision"], 1)
                self.assertEqual(row["resident"]["pending"], int(case == "approved"))
                self.assertEqual(row["resident"]["revision"], 1 if case == "approved" else 3)

    def test_same_final_edition_cannot_hide_intermediate_drift(self):
        row = self.trial("manual")
        row["traces"]["resident"][1][0] = row["traces"]["resident"][-1][0]
        with self.assertRaisesRegex(ValueError, "intermediate review drift"):
            replay.validate(row)

    def test_missing_approval_in_both_traces_is_not_a_match(self):
        row = self.trial()
        for trace in row["traces"].values():
            trace.pop(1)
        with self.assertRaisesRegex(ValueError, "trace shape"):
            replay.validate(row)

    def test_shared_manual_retirement_cannot_pass_as_a_withdrawal(self):
        row = self.trial("withdrawn")
        for arm in replay.READERS:
            row[arm]["reason"] = "manual"
        with self.assertRaisesRegex(ValueError, "wrong control"):
            replay.validate(row)

    def test_warm_and_discarded_samples_share_exact_depth(self):
        timer = replay.paired.Timings()
        trace = replay.depth(timer, (3, 5), 2, True)
        self.assertEqual([trace[k][1] for k in ("3", "5")], [3, 5])
        self.assertEqual(trace["3"][0], trace["5"][0])
        replay.paired.verify_samples(timer.report(), {f"{a}-{n}": 2
                                     for a in (*replay.READERS, "discard") for n in (3, 5)})
