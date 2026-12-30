"""Check the independent packing proof against exhaustive tiny frames."""
from itertools import combinations
from math import fsum
from random import Random
import unittest

from scripts import probe_slots17 as audit


class PackingTests(unittest.TestCase):
    def test_subject_slot_and_half_open_turn_boundaries(self):
        actor = dict(role='actor', span=[0, 0, 2])
        self.assertTrue(audit.conflicts(actor, dict(role='experiencer', span=[1, 0, 2])))
        self.assertTrue(audit.conflicts(actor, dict(role='theme', span=[0, 1, 3])))
        self.assertFalse(audit.conflicts(actor, dict(role='theme', span=[0, 2, 3])))
        self.assertFalse(audit.conflicts(actor, dict(role='theme', span=[1, 0, 2])))

    def test_random_exact_objective_and_zero_gain_null(self):
        random = Random(18)
        for count in range(9):
            options = []
            for index in range(count):
                start = random.randrange(4)
                options.append(dict(role=random.choice(['actor', 'experiencer', 'theme', 'time']),
                                    span=[index // 5, start, start + random.randrange(1, 4)],
                                    confidence=random.random()))
            for objective in (audit.margin, audit.logit):
                _, actual = audit.solve(options, objective)
                expected = max(fsum(map(objective, subset)) for size in range(count + 1)
                               for subset in combinations(options, size)
                               if not any(audit.conflicts(*pair) for pair in combinations(subset, 2)))
                self.assertAlmostEqual(actual, expected)
