"""Independent budget accounting, ties and failure examples for WINDOW85."""
from collections import Counter
from random import Random
import unittest

from scripts.simulate_window85 import CAP, GRANTS, POLICIES, WIDTH, allocate, generate, observations


def by_sort(policy, rows):
    """Slow oracle over explicit (turn, rank) coordinates."""
    rows = rows[-WIDTH:]
    order = []
    for i, row in enumerate(rows):
        for j, score in enumerate(row):
            if policy in ('old', 'new'):
                key = j, i if policy == 'old' else -i
            else:
                key = policy == 'reserve' and j > 0, -score, i, j
            order.append((key, i))
    result = Counter(i for _, i in sorted(order)[:CAP])
    return [result[i] for i in range(len(rows))]


class WindowTest(unittest.TestCase):
    def test_empty_and_unknown(self):
        for policy in POLICIES:
            self.assertEqual(allocate(policy, []), [])
            self.assertEqual(allocate(policy, [()] * 113), [0] * WIDTH)
        with self.assertRaises(ValueError):
            allocate('unknown', [])

    def test_dense_slide_one_gain_vs_one_loss(self):
        rows = [(1,) * 8] * 51
        for policy, delta in [('old', 1), ('new', -1)]:
            before = allocate(policy, rows[:-1])
            after = allocate(policy, rows)
            self.assertEqual(Counter(after), {3: 8, 4: 42})
            changes = [b - a for a, b in zip(before[1:], after[:-1]) if a != b]
            self.assertEqual(changes, [delta])

    def test_partial_window_can_rewrite_many(self):
        rows = [(1,) * 8] * 25
        before = allocate('old', rows[:-1])
        after = allocate('old', rows)
        self.assertEqual(before, [8] * 24)
        self.assertEqual(after[-1], 7)
        self.assertEqual(sum(a != b for a, b in zip(before, after)), 7)

    def test_absolute_periodicity_is_not_reindex_invariance(self):
        self.assertEqual(Counter(GRANTS), {3: 8, 4: 42})
        for length in range(50, 150):
            quota = allocate('periodic', [(1,) * 8] * length)
            self.assertEqual(sum(quota), CAP)
            self.assertEqual(quota == list(GRANTS), length % 25 == 0)

    def test_rejected_controls_have_observable_failures(self):
        suffix = [(1,) * 8] * WIDTH
        self.assertNotEqual(allocate('credit', [()] * 12 + suffix),
                            allocate('credit', suffix[:12] + suffix))
        uniform = allocate('heap', suffix)
        self.assertEqual(uniform[-1], 0)
        self.assertGreater(allocate('reserve', suffix)[-1], 0)
        self.assertLess(sum(allocate('periodic', suffix[:8])), 64)

    def test_equal_scores_and_random_demands_match_explicit_sort(self):
        rng = Random(85)
        for _ in range(120):
            rows = [tuple(sorted((rng.randrange(-2, 3) for _ in range(rng.randrange(9))), reverse=True))
                    for _ in range(rng.randrange(1, 130))]
            for policy in ('old', 'new', 'heap', 'reserve'):
                actual = allocate(policy, rows)
                self.assertEqual(actual, by_sort(policy, rows))
                self.assertEqual(actual, allocate(policy, rows[-WIDTH:]))
                if policy != 'heap':
                    self.assertEqual(list(map(bool, actual)), list(map(bool, rows[-WIDTH:])))

    def test_markers_are_separate_and_reproducible(self):
        rows, labels = generate('burst', 0)
        self.assertEqual((rows, labels), generate('burst', 0))
        self.assertEqual(list(map(len, labels)), list(map(len, rows)))
        self.assertTrue(all(type(x) is int for row in rows for x in row))
        self.assertTrue(all(type(x) is bool for row in labels for x in row))
        before = rows[:]
        for policy in POLICIES:
            allocate(policy, rows)
        self.assertEqual(rows, before)

    def test_rewrite_and_exposure_counters(self):
        metrics = observations('old', 'dense', 0)
        self.assertEqual(metrics['checks'], 112 - WIDTH)
        self.assertEqual(metrics['tails'], 112)
        self.assertEqual(metrics['starved'] + metrics['replaced'] + metrics['clipped'], 0)
        self.assertEqual(metrics['old'], sum(min(i, 49) for i in range(112)))
        self.assertEqual(metrics['kept'], sum(min(8 * n, CAP) for n in range(1, 113)))
        self.assertTrue(0 < metrics['lost'] <= metrics['past_hits'])

    def test_reserving_false_alarm_turns_can_be_costly(self):
        rows = [(1,)] * 26 + [(2,) * 8] * 24
        self.assertEqual(sum(allocate('heap', rows)[-24:]), 192)
        for policy in ('old', 'new', 'reserve'):
            self.assertEqual(sum(allocate(policy, rows)[-24:]), 166)


if __name__ == '__main__':
    unittest.main()
