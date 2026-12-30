"""Exhaustive short-chain oracle for the forced-predicate experiment."""
from itertools import product
import json
from pathlib import Path
from unittest import TestCase

import numpy as np

from scripts import study_guard31 as study


class ForcedPathTests(TestCase):
    def test_exact_match_at_start_middle_end_and_whole_chain(self):
        tags = ['O', 'BP', 'IP', 'Btheme', 'Itheme']
        rng = np.random.default_rng(31)
        emissions = rng.normal(size=(4, len(tags)))
        transitions = rng.normal(size=(len(tags), len(tags)))
        pristine = emissions.copy()
        paths = []
        for indices in product(range(len(tags)), repeat=len(emissions)):
            labels = [tags[index] for index in indices]
            if any(label.startswith('I') and (not index or labels[index - 1][1:] != label[1:])
                   for index, label in enumerate(labels)):
                continue
            score = sum(emissions[index, state] for index, state in enumerate(indices))
            score += sum(transitions[prev, curr] for prev, curr in zip(indices, indices[1:]))
            paths.append((score, labels))
        self.assertAlmostEqual(study.best_score(emissions, tags, transitions), max(paths)[0])
        for left in range(4):
            for right in range(left+1, 5):
                expected = max(score for score, labels in paths
                               if labels[left:right] == ['BP'] + ['IP'] * (right-left-1)
                               and labels[right:right+1] != ['IP'])
                observed = study.best_score(emissions, tags, transitions, (left, right))
                self.assertAlmostEqual(observed, expected)
        np.testing.assert_array_equal(pristine, emissions)
        for malformed in [(-1, 1), (2, 2), (1, 5)]:
            with self.assertRaises(ValueError):
                study.best_score(emissions, tags, transitions, malformed)

    def test_reference_and_typed_replicate_both_partitions(self):
        base = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3'
        earlier, fresh = [json.loads((base / name).read_bytes())
                          for name in ('BIO29-cuts.json', 'GUARD31.json')]
        self.assertEqual(earlier['isolation'], fresh['isolation'])
        for split in ('oof', 'dev'):
            self.assertEqual(set(fresh[split]), set(study.ARMS))
            for arm in ('reference', 'typed'):
                for key, value in earlier[split][arm].items():
                    if not key.startswith('cpu_'):
                        self.assertEqual(value, fresh[split][arm][key], (arm, key))
