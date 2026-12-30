from unittest import TestCase

from scripts.bound_frame_pack import combine, frontier


class Bound(TestCase):
    def test_both_predicates_gold_no_full_recall_solution(self):
        a, b = (1, 0, 1), (1, 2, 3)
        result = frontier({a: (1, 1, 1, 1), b: (1, 4, 2, 0)}, [(a, b)])
        self.assertEqual(set(result), {(1, 1, 1, 1), (1, 4, 2, 0)})
        bound = combine([result], gold=6, parent_hits=3, parent_history=1)
        self.assertIsNone(bound["no_predicate_loss_f1"])
        self.assertEqual(bound["floor"], dict(predicate=1, role=1, history=0))
        self.assertEqual(bound["best_f1"], .4)

    def test_joint_frontier_not_average_or_sum_of_local_maxima(self):
        a, b = (0, 0, 1), (0, 3, 4)
        one = frontier({a: (1, 1, 1, 0), b: (1, 4, 2, 0)}, [(a, b)])
        two = [(5, 5, 5, 1)]
        self.assertEqual(combine([one], 3, 3, 0)["best_f1"], round(4/7, 8))
        self.assertEqual(combine([one, two], 8, 8, 1)["best_f1"], round(12/14, 8))
        self.assertEqual(combine([], 0, 0, 0)["best_f1"], 0.)

    def test_independent_maximal_sets_exclude_empty_and_unrelated_deletions(self):
        a, b, c, d = [(0, i, i+1) for i in range(4)]
        choices = frontier({a: (0, 1, 0, 0), b: (1, 3, 2, 1), c: (0, 2, 0, 0),
                            d: (0, 5, 0, 0)}, [(a, b), (b, c)])
        self.assertEqual(set(choices), {(0, 8, 2, 1), (1, 8, 0, 0)})
        self.assertEqual(combine([choices], 2, 2, 1)["no_predicate_loss_f1"], .4)

    def test_invalid_endpoint_cannot_drop_conflict(self):
        p, q = (1, 0, 1), (0, 0, 1)
        with self.assertRaises(ValueError):
            frontier({p: (0, 0, 0, 0)}, [(p, q)])

    def test_scoring_checks_case_identity_even_when_every_event_is_identical(self):
        from scripts.audit_frame_pack import signature
        from scripts.bound_frame_pack import recover
        rows = [dict(id=str(i), turns=[{}], gold=dict(events=[])) for i in range(2)]
        out = dict(events=[])
        cases = [dict(id=str(i), parent_sha256=signature(out), input_sha256=signature([{}]), conflicts=[])
                 for i in range(2)]
        self.assertEqual(recover(rows, [out, out], cases)["bounds"]["best_f1"], 0.)
        with self.assertRaisesRegex(ValueError, "identity"):
            recover(rows, [out, out], cases[::-1])

    def test_inconsistent_parent_totals_fail(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            combine([[(0, 1, 1, 0)]], 1, 0, 0)
