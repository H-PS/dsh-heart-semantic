from unittest import TestCase

from scripts import replay_closed_plans as replay


class CoverReplay(TestCase):
    def test_reverse_providers_preserve_full_plans(self):
        for case in replay.cases(False):
            for arm in replay.ARMS:
                with self.subTest(case=case, arm=arm):
                    row = replay.observe(case, arm, replay.fixture(case, arm))
                    reverse = replay.observe(case, arm, replay.fixture(case, arm, True))
                    self.assertEqual(row, reverse)
                    self.assertEqual(row['result'], replay.expected(case))

    def test_step_count_does_not_prove_source(self):
        result = replay.expected('pinned')
        result['links'][0][0] = 0
        with self.assertRaisesRegex(ValueError, 'wrong plan'):
            replay.validate('pinned', result)

    def test_reject_equal_length_permutation_and_wrong_failure_reason(self):
        result = replay.expected('parallel')
        result['steps'].reverse()
        with self.assertRaises(ValueError):
            replay.validate('parallel', result)
        with self.assertRaises(ValueError):
            replay.validate('cycle', replay.expected('ambiguous'))

    def test_search_counts_and_ablation(self):
        proof, costs = replay.measure(11, True, True)
        replay.paired.verify_samples(costs, replay.counts(True))
        for case, n in zip(replay.LONG, (1023, 1023, 1013), strict=True):
            self.assertEqual([proof[case][a]['subsets'] for a in replay.ARMS], [n, n, 0])
        self.assertEqual([proof['direct'][a]['subsets'] for a in replay.ARMS], [1, 0, 0])

    def test_mixed_catalogs_compare_source_edges_and_rejections(self):
        direct = replay.varied_cases(120, False)
        reverse = replay.varied_cases(120, True)
        self.assertEqual(direct, reverse)
        self.assertEqual([sum(row.values()) for row in direct['families']], [40] * 3)
        self.assertEqual(set(direct['families'][0]), {'ok', 'unreachable goals', 'ambiguous dependency'})
