"""Synthetic scorer controls. No model predictions or evaluation data."""
from unittest import TestCase

from scripts import recheck_guard36 as review


class Recheck(TestCase):
    def test_anchors(self):
        rows = review.cases()
        self.assertEqual((len(rows), len({row['name'] for row in rows})), (12, 12))
        self.assertEqual(sum(len(r['turns']) for r in rows), 103)
        self.assertEqual([len(r['turns']) for r in rows[-2:]], [20, 50])
        self.assertEqual(sum(len(r['targets']) for r in rows), 30)
        self.assertEqual(review.span([dict(text='🍎我跑了')], 0, '跑'), [0, 3, 4])
        with self.assertRaises(ValueError):
            review.span([dict(text='跑跑')], 0, '跑')

    def test_missed_risk_stays_in_denominator(self):
        item = review.case('x', '我甲我', '我看了月亮。|好。|其实没看。',
                           [(2, '看', [('theme', 0, '月亮')], 'negated')], [2])
        out = dict(candidates=[], events=[], argument_candidates=[], triples=[], consumer_views={'life': {'events': []}})
        record = review.measure(item, out)
        counts = record['counts']
        self.assertEqual((counts['negated'], counts['negated_detected'], counts['history_hits']), (1, 0, 0))
        claim = dict(predicate=[2, 3, 4], memory_eligible=True, arguments=[dict(role='theme', span=[0, 3, 5])])
        out['events'].append(claim)
        out['consumer_views']['life']['events'].append(claim)
        counts = review.measure(item, out)['counts']
        self.assertEqual((counts['risk_eligible'], counts['forbidden_life'], counts['history_hits']), (1, 1, 1))

    def test_stress_geometry(self):
        edge, bulk = review.stress()
        self.assertEqual([len(t['text']) for t in edge], [255, 256, 257])
        self.assertEqual(len({t['text'] for t in bulk}), 20)
        self.assertTrue(all(len(t['text']) == 256 for t in bulk))
