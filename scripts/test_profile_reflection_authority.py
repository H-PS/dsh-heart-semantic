"""Cost attribution must cover the actual R75 reader and both transactions."""
import unittest
from unittest.mock import patch

from scripts import profile_reflection_authority as profile
from scripts import paired_projection as paired


class ProfileTests(unittest.TestCase):
    def test_elapsed_conserves_both_clocks_and_rejects_missing_progress(self):
        marks = [(name, 3*i, 5*i) for i, name in enumerate(profile.MARKS)]
        parts = profile.partition(marks)
        self.assertEqual(list(parts), ["other", "initial", "validation", "encode_verify", "final"])
        self.assertEqual(parts["initial"], (3, 5))
        self.assertEqual(parts["final"], (3, 5))
        self.assertEqual(parts["encode_verify"], (3, 5))
        self.assertEqual(tuple(map(sum, zip(*parts.values()))), marks[-1][1:])
        for i in range(len(marks)):
            with self.subTest(i=i), self.assertRaises(ValueError):
                profile.partition(marks[:i] + marks[i+1:])
        for bad in ((3, 11), (8, 5), (0, 0)):
            with self.assertRaises(ValueError):
                profile.partition([*marks[:2], (marks[2][0], *bad), *marks[3:]])

    def test_short_replay_matches_pinned_packets_in_both_orders(self):
        left, costs = profile.measure(11, True, False)
        right, reverse = profile.measure(47, True, True)
        self.assertEqual(left, right)
        self.assertEqual((left["current"], left["stale"]), (8, 10))
        for actual in costs, reverse:
            paired.verify_samples(actual, profile.samples(True))
            self.assertEqual(len(actual), 7)
            self.assertEqual({len(x["cpu_ms"]) for x in actual.values()}, {8})
        self.assertEqual(sum(profile.samples(False).values()), 7*72*4)

    def test_reference_drift_cannot_be_hidden_by_equal_readers(self):
        with patch.object(profile.base, "_read", return_value={"changed": True}):
            with self.assertRaisesRegex(ValueError, "packet drift"):
                profile.measure(11, True, False)

    def test_missing_last_transaction_is_detected_on_real_reader(self):
        original = profile.TracedReader._progress
        count = 0

        def bypass(host):
            nonlocal count
            count += 1
            if count == 2:
                return profile.storage.LineageAuthority._progress(host)
            return original(host)

        with patch.object(profile.TracedReader, "_progress", bypass):
            with self.assertRaisesRegex(ValueError, "trace order"):
                profile.measure(23, True, False)
