from copy import deepcopy
from math import exp
from unittest import TestCase
from unittest.mock import patch

from scripts import selector_margin45 as study
from scripts.research_segments11 import path_costs, train


class Loss(TestCase):
    def test_penalize_each_added_and_missing_span_including_null(self):
        paths = [(), (3,), (0, 3), (0, 2), (0, 2, 3)]
        self.assertEqual(path_costs(paths, (0, 3), (1, 2)), [4, 2, 0, 3, 1])
        self.assertEqual(path_costs(paths, (), (1, 2)), [0, 1, 2, 2, 3])
        for cost in (-1, True, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                path_costs(paths, (), (cost, 0))

    def test_gradient_matches_weighted_binary_closed_form(self):
        try:
            import sklearn
        except ImportError:
            self.skipTest('optional fitting stack')
        sample = [dict(span=[0, 0, 1])]
        positive = (None, sample, {(0, 0, 1)})
        negative = (None, sample, set())
        training = [positive, positive, negative]
        lattice = [((0,), {(): {}, (0,): {'present': 1.}})]
        with patch('scripts.research_segments11.lattice', return_value=lattice):
            self.assertEqual(train(training), train(training, margin=(0, 0)))
            for fp, fn in ((1., 1.), (1., 2.), (2., 1.)):
                model = train(training, domains=[0, 0, 1], margin=(fp, fn))
                w = model['weights']['present']
                derivative = w + 1.5 / (1 + exp(-w - fp)) - 1.5 / (1 + exp(w - fn))
                self.assertAlmostEqual(derivative, 0, places=4)


class Subset(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='A', text='🍵刚到家了，去买菜')]
        self.rows = [dict(span=[0, a, b], kind='explicit', score=.82, evidence=['orig'])
                     for a, b in [(2, 3), (3, 4), (3, 5), (7, 8)]]
        self.rows[2].update(score=.4, evidence=[study.ALT])
        self.model = dict(weights={}, prior=True, structure=True)

    def test_only_remove_in_supported_nonempty_subset(self):
        before = deepcopy(self.rows)
        for winner in ([], [0, 1], [2], [0], [1]):
            with patch.object(study.segments, 'decide', return_value=dict.fromkeys(winner, .95)) as decide:
                result = study.prune(self.turns, self.rows, self.rows, self.model)
            self.assertEqual(decide.call_count, 1)
            self.assertEqual(self.rows, before)
            for i, (new, old) in enumerate(zip(result, before, strict=True)):
                if winner in ([0], [1]) and i in {0, 1} - set(winner):
                    self.assertEqual(new['span'], old['span'])
                    self.assertEqual(new['score'], .45)
                    self.assertIn(study.ALT, new['evidence'])
                    self.assertIn('rank:subset', new['evidence'])
                else:
                    self.assertEqual(new, old)

    def test_singletons_never_traverse_alternative_paths(self):
        self.rows[0]['evidence'].append(study.ALT)
        with patch.object(study.segments, '_paths', side_effect=AssertionError):
            self.assertEqual(study.prune(self.turns, self.rows, self.rows, self.model), self.rows)


class PathProbe(TestCase):
    def test_oracle_keeps_prior_hits_even_when_dropping_would_gain_more(self):
        from scripts.selection45_probe import oracle

        options = [{1, 4}, {2, 3}, {1}, set()]
        self.assertEqual(oracle(options, {1, 2, 3}, {1}), {1})
        self.assertEqual(oracle(options, {1, 2, 3}, set()), {2, 3})
        self.assertEqual(oracle(options, set(), set()), set())

    def test_reject_non_development_splits_before_io(self):
        from scripts import selection45_probe as probe

        with patch.object(probe, 'read_rows', side_effect=AssertionError):
            for split in ('CAL', 'holdout', 'unknown'):
                with self.assertRaises(ValueError):
                    probe.measure(split)

    def test_menu_cannot_skip_part_of_the_pool_or_count_a_clause_twice(self):
        from scripts import selection45_probe as probe

        head = dict(prior=True, structure=True, weights={})
        complete = ((0,), {(): {}, (0,): {}})
        for broken in ([], [complete, complete], [((0,), {(0,): {}})]):
            with patch.object(probe.segments, 'lattice', return_value=broken):
                with self.assertRaises(ValueError):
                    list(probe.menus([], [{}], head))
        with patch.object(probe.segments, 'lattice', return_value=[complete]):
            self.assertEqual(list(probe.menus([], [{}], head)), [({0}, [set(), {0}])])
