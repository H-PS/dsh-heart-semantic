"""Cross-check the archived paired projections without running inference."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from scripts import verify_blind55 as v


class SecondCount(TestCase):
    def setUp(self):
        self.report = v.read(v.ORIGINAL, v.GUARD)
        self.rows = list(v.protocol.cases())

    def test_published_replay_does_not_use_frozen_scorer(self):
        with patch.object(v.protocol, 'score', side_effect=AssertionError):
            result = v.verify()
        self.assertTrue(all(item['gained'] == item['lost'] == 0 for item in result.values()))

    def test_guard_binding_and_candidate_recount(self):
        arm = deepcopy(self.report['arms']['guard'])
        self.report['arms']['candidate'] = arm
        self.report.update(candidate='synthetic', calls=2*len(self.rows))
        self.assertEqual(v.verify(self.report, 'synthetic'), v.verify())
        for field, value in [('calls', len(self.rows)), ('candidate', 'unknown'), ('generated', False)]:
            with self.subTest(field), self.assertRaises(ValueError):
                v.verify({**self.report, field: value}, 'synthetic')
        arm['metrics']['positive']['predicted'] += 1
        with self.assertRaisesRegex(ValueError, 'metric recount'):
            v.verify(self.report, 'synthetic')
        self.report['arms']['guard']['signature'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'guard signature'):
            v.verify(self.report, 'synthetic')

    def test_per_role_capacity_unicode_and_type(self):
        row = self.rows[0]
        p = list(row['predicate'])
        sources = [[0, 0, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 6]]
        pairs = [[p, a] for a in sources]
        valid = dict(candidates=[p], events=[p], eligible=[], pool=pairs[:4], emitted=pairs[:1])
        v.edge_sets(row, valid)
        for invalid in [dict(pool=pairs), dict(emitted=pairs[:2]), dict(pool=pairs[:1]*2),
                        dict(pool=[[p, [False, 0, 2]]]), dict(pool=[[p, [0, 1, 2]]]),
                        dict(pool=[[p, p]]), dict(events=[]), dict(pool=pairs[:4][::-1])]:
            with self.subTest(invalid), self.assertRaises(ValueError):
                v.edge_sets(row, valid | invalid)

    def test_family_gains_do_not_cancel_equal_losses(self):
        def collect(reversed_pair):
            observed = []
            for i, row in enumerate(self.rows[:4]):
                p, s = row['predicate'], row['source']
                choice = row['positive'] and (i//2 == int(reversed_pair))
                observed.append(dict(candidates=[p], events=[p], eligible=[],
                                     pool=[[p, s]], emitted=[[p, s]] if choice else []))
            # Compare both independent counts on two synthetic prediction tables.
            data = json.loads(json.dumps(observed))
            with patch.object(v.protocol, 'cases', return_value=iter(self.rows[:4])):
                metrics = v.protocol.recount(data)
            return v.tally(self.rows[:4], dict(metrics=metrics, observations=data))

        changed = v.difference(collect(False), collect(True))
        self.assertEqual(changed['both_exact'], dict(before=1, after=1, gained=1, lost=1))
        self.assertEqual(changed['hit'], changed['both_exact'])
        self.assertEqual(changed['negative_exact']['lost'], 0)
