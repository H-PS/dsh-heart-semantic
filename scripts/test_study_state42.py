"""Check the grouped null loss and the score sent to interval decoding."""
from importlib.util import find_spec
from itertools import permutations
from math import exp
from unittest import TestCase, skipUnless

from scripts import study_state42 as study
from s90_integrated.schema import validate_span
from s90_lanes.argument import subject


class SubjectMargins(TestCase):
    def test_against_quadratic_definition_including_null_and_ties(self):
        model = {'bias': -.5, 'feature': 1.}
        for scores in ([], [-1.], [0.], [1.], [-2., -1., -1.], [1., 1., -1.], [2., 1., 0.]):
            for order in permutations(scores):
                options = [(None, {'feature': x + .5}) for x in order]
                actual = subject._scores(model, options, True)
                for i, score in enumerate(order):
                    rival = max((0.,) + order[:i] + order[i+1:])
                    self.assertAlmostEqual(actual[i], 1 / (1 + exp(rival - score)))
                self.assertLessEqual(sum(x > .5 for x in actual), 1)
                if order.count(max(order, default=0)) > 1:
                    self.assertFalse(any(x > .5 for x in actual))

    def test_annotations_use_original_unicode_offsets(self):
        rows = [*study.supplement(), *study.modifiers()]
        self.assertEqual(len(rows), 134)
        self.assertEqual(len({r['turns'][0]['text'] for r in rows}), len(rows))
        for row in rows:
            event, = row['gold']['events']
            pred = validate_span(event['predicate'], row['turns'])
            self.assertLessEqual(set(event['roles']), {'experiencer'})
            for span in event['roles'].values():
                self.assertLessEqual(validate_span(span, row['turns'])[2], pred[1])


@skipUnless(find_spec('sklearn') and find_spec('scipy'), 'offline fit stack required')
class ConditionalLogit(TestCase):
    def test_reject_unidentifiable_or_ambiguous_training(self):
        for rows in ([], [[]], [[({}, 1), ({}, 1)]], [[({}, 0)]], [[({}, 2)]], [[({'bias': 3}, 1)]]):
            with self.assertRaises(ValueError):
                study.choice(rows)

    def test_stationarity_of_grouped_null_objective(self):
        examples = [[({'x': 1}, 1), ({'x': -1}, 0)], [({'x': 0}, 0)]]
        weights, stats = study.choice(examples)
        self.assertEqual((stats['groups'], stats['vectors'], stats['nulls']), (2, 5, 1))
        self.assertGreater(weights['x'], 0)
        # Independent gradient of the two log partitions, with the zero-logit null.
        a, b, c = [exp(weights['bias'] + v * weights['x']) for v in (1, -1, 0)]
        self.assertAlmostEqual((a-b)/(1+a+b) - 1 + weights['x']/.35, 0., delta=.00002)
        self.assertAlmostEqual((a+b)/(1+a+b) + c/(1+c) - 1 + weights['bias']/.35, 0., delta=.00002)
