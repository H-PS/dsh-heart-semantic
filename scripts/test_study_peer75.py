"""Recount saved behavioral probes without decoding any messages."""
import copy
import json
from pathlib import Path
import unittest

from scripts import study_peer75 as study


ROOT = Path(__file__).resolve().parents[1] / 'reports' / 's90-final' / 'v3'


def load(name):
    return json.loads((ROOT / f'BRANCH75-{name}.json').read_text())


class Probes(unittest.TestCase):
    def test_case_counts_and_widths(self):
        self.assertEqual(len(list(study.probes())), 38)
        cases = list(study.forks())
        self.assertEqual(len({name for name, _, _ in cases}), 24)
        for name, records, goal in cases:
            self.assertEqual(len(records) - 1, int(name.split('-')[-1]))
            if goal:
                text = next(row['text'] for row in records if row.get('id') == goal[2])
                self.assertEqual(text.encode('utf-16-le')[goal[4]*2:goal[5]*2].decode('utf-16-le'), '我')

    def test_geometric_and_context_failures(self):
        data = load('before')['probes']
        snapshot = data['observations']['_branch'][0]['snapshot']
        _, records, target = next(study.probes())
        self.assertEqual(study.observed(records, snapshot), {target})
        for key, values in (('changes', [{'after': [0, 1, 3]}, {'after': [False, 2, 3]},
                                        {'after': [1, 0, 1]}, {'witnesses': [[2, 0, 1]]},
                                        {'memory_eligible': True}, {'predicate': [0, 2, 3]}]),
                            ('sources', [{'seq': 0}, {'version': True}, {'id': 'other'}])):
            for row in values:
                with self.subTest(row=row), self.assertRaises(ValueError):
                    wrong = copy.deepcopy(snapshot)
                    wrong[key][0].update(row)
                    study.observed(records, wrong)

    def check_record(self, name):
        result = load(name)
        for suite in (study.probes, study.forks):
            data = list(suite())
            record = result[suite.__name__]
            self.assertEqual(study.digest(data), record['inputs'])
            self.assertEqual(set(record['observations']), {'_branch', 'all_turns', 'adjacent', 'path'})
            expected = study.summarize(data, record['observations'])
            self.assertEqual(expected, {k: record[k] for k in expected})

    def test_before(self):
        self.check_record('before')
        result = load('before')
        self.assertEqual(result['probes']['differences']['_branch'], [])
        self.assertEqual(result['forks']['differences']['_branch'],
                         [f'{mode}-{width}' for width in (6, 20, 50)
                          for mode in ('sibling', 'descendant')])

    def test_rejects_moved_or_missing_measurements(self):
        data = list(study.forks())
        records = load('before')['forks']['observations']
        for samples in (records['path'][1:], records['path'][:-1], records['path'][::-1]):
            with self.assertRaises(ValueError):
                study.summarize(data, {'path': samples})
        records['path'][0]['calls'] += 1
        with self.assertRaisesRegex(ValueError, 'decode count'):
            study.summarize(data, records)

    def test_after_independent_forks_preserve_controls(self):
        self.check_record('after')
        old, new = load('before'), load('after')
        for suite, hits in (('probes', 16), ('forks', 9)):
            self.assertEqual(new[suite]['inputs'], old[suite]['inputs'])
            self.assertEqual(new[suite]['differences']['_branch'], [])
            self.assertEqual(new[suite]['totals']['_branch']['hit'], hits)
            for arm in ('adjacent', 'path', 'all_turns'):
                self.assertEqual(new[suite]['totals'][arm], old[suite]['totals'][arm])
