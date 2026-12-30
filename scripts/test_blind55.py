"""Offline validation of the frozen paired probe, without invoking the engine."""
from copy import deepcopy
from unittest import TestCase

from scripts import blind55 as b


class FrozenProbe(TestCase):
    def test_freeze_and_pair_balance(self):
        self.assertEqual(b.sha256(b.PIN.read_bytes()).hexdigest(),
                         '295f6ca85d10425204d7f841743263a04d94cd8f64b00e296bad1489e173ddad')
        self.assertEqual(b.json.loads(b.PIN.read_bytes()), b.manifest())
        rows = list(b.cases())
        self.assertEqual(len(rows), 48)
        self.assertEqual(b.Counter(r['length'] for r in rows), {'short': 16, 20: 16, 50: 16})
        self.assertEqual(len({r['family'] for r in rows}), 24)
        for pos, neg in zip(rows[::2], rows[1::2], strict=True):
            self.assertTrue(pos['positive'] and not neg['positive'])
            self.assertEqual(pos['family'], neg['family'])
            self.assertEqual(pos['source'], neg['source'])
            self.assertEqual(pos['turns'][:-1], neg['turns'][:-1])
            self.assertNotEqual(pos['turns'][-1], neg['turns'][-1])
            self.assertLess(pos['source'][0], pos['predicate'][0])
            for row in pos, neg:
                if row['length'] != 'short':
                    self.assertEqual(len(row['turns']), row['length'])
                self.assertTrue(b.surface(row['turns'], row['source']))
                if row['predicate']:
                    self.assertTrue(b.surface(row['turns'], row['predicate']))

    def test_stage_accounting_and_negative_errors(self):
        pos, neg = list(b.cases())[:2]
        p, s = pos['predicate'], pos['source']
        self.assertEqual(b.surface(pos['turns'], s), '布袋')
        q = neg['predicate']
        obs = dict(candidates=[], events=[], eligible=[], pool=[], emitted=[])

        def check(stage):
            stats = b.score(pos, obs)
            self.assertEqual(stats['positive_'+stage], 1)
            self.assertEqual(sum(v for k, v in stats.items() if k.startswith('positive_')), 1)
            return stats

        check('no_predicate')
        obs['candidates'].append(p)
        check('not_selected')
        obs['events'].append(p)
        check('no_argument')
        obs['pool'].append((p, s))
        self.assertEqual(check('wrong_choice')['reachable'], 1)
        obs['emitted'].append((p, s))
        self.assertEqual(check('hit')['exact'], 1)
        wrong = dict(candidates=[q], events=[q], eligible=[q], pool=[(q,s)], emitted=[(q,s)])
        for key in ('negative_alarm', 'wrong', 'wrong_source', 'wrong_eligible'):
            self.assertEqual(b.score(neg, wrong)[key], 1)
        p2 = (p[0], 0, 1)
        mixed = dict(candidates=[p,p2], events=[p,p2], eligible=[p2], pool=[(p,s),(p2,s)],
                     emitted=[(p,s),(p2,s)])
        stats = b.score(pos, mixed)
        self.assertEqual((stats['hit'], stats['exact'], stats['wrong_predicate']), (1, 0, 1))

    def test_projection_corruption(self):
        row = next(b.cases())
        p, s = row['predicate'], row['source']
        valid = dict(candidates=[p], events=[p], eligible=[], pool=[(p,s)], emitted=[(p,s)])
        for field, value in [('events', []), ('pool', []), ('emitted', [(p,s), (p,s)]),
                             ('pool', [(p,s), (p,(0,1,2))]), ('pool', [(p,s), (p,p)])]:
            obs = deepcopy(valid)
            obs[field] = value
            with self.assertRaises(ValueError):
                b.score(row, obs)
        with self.assertRaises(ValueError):
            b.recount([valid])
