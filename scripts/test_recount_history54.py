"""Independent checks of subset optima and the fixed-frame attribution counts."""
from fractions import Fraction
from itertools import product
from unittest import TestCase

from scripts import recount_history54 as audit


class OracleTests(TestCase):
    def test_dynamic_program_matches_exhaustive_micro_metrics(self):
        # A frame can contribute both TP and FP. A recall optimum need not
        # be the F1 optimum or satisfy the precision constraint.
        for pairs in product(((0, 0), (0, 3), (1, 1), (1, 4), (2, 3), (3, 3)), repeat=4):
            gold = 13
            actual = audit.best_subsets(pairs, gold)
            outcomes = {(sum(h*b for (h, _), b in zip(pairs, mask)),
                         sum(n*b for (_, n), b in zip(pairs, mask))) for mask in product((0, 1), repeat=4)}
            best = max(Fraction(2*h, gold+n) for h, n in outcomes)
            self.assertEqual(actual['best_f1']['f1'], round(float(best), 6))
            for name, eligible in [('best_recall', outcomes),
                                   ('best_recall_p80', {(h, n) for h, n in outcomes if 5*h >= 4*n})]:
                hits, negated = max((h, -n) for h, n in eligible)
                self.assertEqual((actual[name]['hit'], actual[name]['predicted']), (hits, -negated))
                if hits == 0:
                    self.assertIsNone(actual[name]['precision'])

    def test_no_mixed_subject_or_overlapping_utf16_units_within_predicate(self):
        p, q = (2, 0, 2), (2, 3, 4)
        who = (p, 'actor', (0, 1, 3))
        feel = (p, 'experiencer', (1, 2, 3))
        obj = (p, 'theme', (0, 2, 4))
        when = (p, 'time', (0, 4, 5))
        other = (q, 'actor', who[2])
        group = {who, feel, obj, when, other}
        self.assertEqual(audit.capacity(group), 4)
        self.assertEqual(audit.capacity(group, [who]), 2)
        self.assertEqual(audit.ceilings(group, {p}, {(p, 'actor', (2, 2, 3))})['keep_local'], 2)
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            audit.capacity([], [who, feel])

    def test_bad_geometry_and_impossible_counts(self):
        for span in ((3, 0, 1), (1, 1, 1), (1, -1, 1)):
            with self.assertRaisesRegex(ValueError, 'invalid edge'):
                audit.cells(((2, 1, 2), 'theme', span))
        for pairs, gold in (([(1, 0)], 3), ([(2, 2)], 1), ([], 0), ([(-1, 0)], 2)):
            with self.assertRaises(ValueError):
                audit.best_subsets(pairs, gold)

    def test_no_duplicate_edge_hidden_by_set_comparison(self):
        row = dict(id='a', turns=[], gold=dict(events=[]), domain='daily')
        edge = dict(predicate=[1, 1, 2], role='theme', span=[0, 0, 1])
        out = dict(events=[], triples=[], argument_candidates=[edge, edge])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            audit.aggregate([row], [dict(choices={})], {'a': out})
