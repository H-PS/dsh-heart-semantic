"""Regression and contradiction tests on in-memory copies of the WINDOW83 evidence."""
from copy import deepcopy
import json
from unittest import TestCase

from scripts import recount_window83 as review


class ArchiveTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(review.ARCHIVE.read_bytes())

    def test_recount_not_a_pass(self):
        original = deepcopy(self.record)
        result = review.verify(self.record)
        self.assertEqual(self.record, original)
        self.assertTrue(result['consistent'])
        self.assertFalse(result['pass_all'])
        self.assertEqual(len(result['gates']), 13)
        self.assertEqual(set(result['failed']), {'valid', 'feasible', 'late_wall'})
        self.assertLess(result['wall_ratios']['112/C'], .80)
        self.assertGreater(result['wall_ratios']['112/T'], 1.25)
        self.assertEqual(result['silent_loss'], [0, 853])
        self.assertAlmostEqual(result['pooled_pp'], -3000 / 4711)
        self.assertAlmostEqual(result['by_load_pp']['mixed'], -2000 / 733)
        for name, hits, feasible, last, outside in [('W', 2156, 1321, 29, 0), ('C', 1942, 1274, 24, 830),
                                                    ('T', 2186, 1345, 27, 0)]:
            group = result['arms'][name]
            fields = ('sections', 'probes', 'hits', 'ceiling', 'feasible_sections', 'feasible_probes',
                      'feasible_hits', 'tail_last', 'outside')
            self.assertEqual([group['totals'][key] for key in fields],
                             [32, 4711, hits, 3652, 24, 2141, feasible, last, outside])
            self.assertEqual(group['drift']['edges'], 96)
        window = result['arms']['W']
        self.assertEqual(window['hard_failures'], {'prefix_sensitive': 6})
        self.assertEqual(window['totals']['tail_any'], 30)
        self.assertEqual(window['drift']['previous_hits'], 6379)
        self.assertEqual(window['drift']['active'], 3055)

    def test_reject_changed_evidence(self):
        for path, value, reason in [
            ('manifest/samples/ferry/load', 'mixed', 'manifest'),
            ('arms/W/observations/kiln/20/quality/sections', True, 'W/kiln/20'),
            ('arms/W/observations/kiln/50/quality/feasible_sections', 0, 'feasibility'),
            ('arms/W/observations/bakery/50/quality/feasible_probes', 356, 'feasibility'),
            ('arms/W/observations/ferry/50/quality/age_0_hits', 0, 'partition'),
            ('arms/W/observations/archive/112/quality/tail_last', 1, 'tail'),
            ('arms/W/observations/ferry/112/quality/candidates', 193, 'candidates'),
            ('arms/W/observations/bicycle/51/drift/lost', 1, 'drift'),
            ('arms/W/observations/garden/52/drift/previous_hits', 100, 'slide'),
            ('arms/C/observations/garden/18/geometry_sha256', 'a' * 64, 'same input'),
            ('arms/W/checks/prefix_span_delta', 0, 'prefix delta'),
            ('arms/W/hard_failures', {}, 'prefix delta'),
            ('arms/W/checks/clipped_different', 9, 'clipped delta'),
            ('arms/T/checks/calls', 337, 'calls'),
            ('arms/W/timing/112/n', 23, 'timing'),
            ('arms/T/timing/51/wall_ms/p95', float('nan'), 'timing'),
            ('arms/C/timing/20/cpu_ms/p50', 1000, 'timing'),
            ('arms/W/peak_rss_kib', 0, 'RSS'),
            ('arms/W/totals/duplicates', False, 'totals'),
            ('arms/T/by_load/mixed/hits', 575, 'by_load'),
            ('arms/C/by_size/112/outside', 0, 'by_size'),
            ('arms/W/drift/active', 3056, 'drift'),
            ('arms/W/by_edge/52/previous_hits', 0, 'by_edge'),
            ('gates/late_wall', True, 'gates'),
            ('gates/loss', 1, 'gates'),
            ('pass_all', True, 'pass_all'),
        ]:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                changed = deepcopy(self.record)
                *parents, field = path.split('/')
                target = changed
                for parent in parents:
                    target = target[parent]
                target[field] = value
                review.verify(changed)

    def test_missing_non_scored_predecessor(self):
        changed = deepcopy(self.record)
        del changed['arms']['T']['observations']['stage']['111']
        with self.assertRaisesRegex(ValueError, 'lengths'):
            review.verify(changed)

    def test_impossible_old_hit_gain_even_with_matching_sums(self):
        changed = deepcopy(self.record)
        window = changed['arms']['W']
        for row in (window['observations']['archive']['20']['drift'], window['drift'], window['by_edge']['20']):
            row['previous_hits'] -= 1
        with self.assertRaisesRegex(ValueError, 'overlap'):
            review.verify(changed)

    def test_same_geometry_cannot_rewrite_old_turns(self):
        changed = deepcopy(self.record)
        rows = changed['arms']['T']['observations']['archive']
        rows['52']['geometry_sha256'] = rows['51']['geometry_sha256']
        with self.assertRaisesRegex(ValueError, 'unchanged geometry'):
            review.verify(changed)

    def test_distinguish_clipping_from_prefix_failure(self):
        changed = deepcopy(self.record)
        window = changed['arms']['W']
        window['hard_failures'].clear()
        window['checks']['prefix_span_delta'] = 0
        changed['gates']['valid'] = True
        self.assertEqual(review.verify(changed)['failed'], ['feasible', 'late_wall'])


class GateTest(TestCase):
    def setUp(self):
        self.window = dict(hard_failures={}, peak_rss_kib=125, p95={'20': 12.5, '50': 25, '112': 100},
                           totals=dict(hits=80, probes=100, feasible_hits=45, feasible_probes=50,
                                       tail_last=9, sections=10, tail_starved=0),
                           by_load={'first': dict(hits=35, probes=50), 'second': dict(hits=45, probes=50)},
                           drift=dict(rewritten=5, active=100, lost=10, previous_hits=200),
                           by_edge={'19': dict(lost=1, previous_hits=10), '52': dict(lost=0, previous_hits=90)})
        self.full = dict(hard_failures={}, peak_rss_kib=100, p95={'20': 10, '50': 20, '112': 125})
        self.trimmed = dict(hard_failures={}, p95={'112': 80}, totals=dict(hits=82, probes=100),
                            by_load={'first': dict(hits=75, probes=100), 'second': dict(hits=45, probes=50)},
                            drift=dict(rewritten=3, active=100))
        self.arms = dict(W=self.window, C=self.full, T=self.trimmed)

    def test_capacity_is_not_a_hard_192_probe_cutoff(self):
        self.assertEqual(review.capacity(213), (192, 1))
        self.assertEqual(review.capacity(214), (192, 0))

    def test_inclusive_limits_and_pooled_silent_denominator(self):
        result = review.decide(self.arms)
        self.assertTrue(result['pass_all'])
        self.assertEqual(result['silent_loss'], [1, 100])
        self.assertEqual(result['by_load_pp']['first'], -5)
        self.window['by_edge']['52']['previous_hits'] -= 1
        self.assertEqual(review.decide(self.arms)['failed'], ['silent_loss'])

    def test_each_wall_constraint_is_necessary(self):
        for arm, size, gate in [('C', '20', 'early_wall'), ('C', '50', 'early_wall'),
                                ('C', '112', 'late_wall'), ('T', '112', 'late_wall')]:
            with self.subTest(arm=arm, size=size):
                arms = deepcopy(self.arms)
                arms[arm]['p95'][size] -= .0001
                self.assertEqual(review.decide(arms)['failed'], [gate])

    def test_relative_and_absolute_limits_are_distinct(self):
        self.trimmed['drift']['rewritten'] = 2
        self.trimmed['by_load']['first']['hits'] += 1
        self.window['totals']['tail_last'] = 8
        self.assertEqual(set(review.decide(self.arms)['failed']), {'last', 'per_load', 'relative_rewrite'})

    def test_no_vacuous_loss_pass(self):
        self.window['drift']['previous_hits'] = 0
        with self.assertRaisesRegex(ValueError, 'empty denominator'):
            review.decide(self.arms)
