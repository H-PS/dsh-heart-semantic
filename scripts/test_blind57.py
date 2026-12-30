"""No inference, no fitting. Verify the protocol or recount the stored projections."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from scripts import blind57 as b


def blank():
    return {name: [] for name in ('candidates', 'events', 'eligible', 'pool', 'emitted',
                                   'pairs', 'derived', 'active', 'facts', 'writable')}


def exact(row):
    p, s = row['predicate'], row['source']
    link = [(p, s)]
    obs = dict(blank(), candidates=[p], events=[p], facts=[dict(predicate=p, negated=False,
                                                               quoted=False, factuality='asserted')])
    if row['theme']:
        obs['pairs'] = [(s, row['theme'])]
    if row['positive']:
        obs.update(pool=link, emitted=link)
        if obs['pairs']:
            obs.update(derived=link, active=link)
    return obs


class LocationStudy(TestCase):
    def test_frozen_populations(self):
        manifest = b.manifest()
        self.assertEqual(manifest, json.loads(b.PIN.read_bytes()))
        rows = list(b.data.cases())
        self.assertEqual(len(rows), 48)
        self.assertEqual(b.Counter(r['length'] for r in rows), {'short': 16, '20': 16, '50': 16})
        self.assertEqual(len({r['family'] for r in rows}), 24)
        self.assertEqual(sum(bool(r['theme']) for r in rows), 42)
        self.assertEqual(manifest['checks']['repeated_reply_rows'], 0)
        self.assertEqual(b.Counter(r['group'] for r in rows), dict.fromkeys(
            ('local', 'origin', 'denial', 'repair', 'peer', 'gap', 'zero', 'quote'), 6))
        for yes, no in zip(rows[::2], rows[1::2], strict=True):
            self.assertTrue(yes['positive'] and not no['positive'])
            for key in ('source', 'theme', 'family', 'group', 'length'):
                self.assertEqual(yes[key], no[key])
            self.assertEqual(yes['turns'][:-1], no['turns'][:-1])
            self.assertNotEqual(yes['turns'][-1], no['turns'][-1])
            self.assertEqual(yes['turns'][-1]['speaker'], no['turns'][-1]['speaker'])
            for row in (yes, no):
                self.assertTrue(b.surface(row['turns'], row['predicate']))
                self.assertTrue(b.surface(row['turns'], row['source']))

    def test_prevent_gold_and_trace_bypass(self):
        row = next(b.data.cases())
        with self.assertRaisesRegex(ValueError, 'fields'):
            b.infer([dict(row, id=0)], None, True)
        turns = row['turns']
        with patch.object(b.old, 'run', return_value=({0: {}}, {})):
            with self.assertRaisesRegex(ValueError, 'bypassed'):
                b.infer([dict(id=0, turns=turns)], None, False)

    def test_counts_with_nontrivial_masks(self):
        rows = list(b.data.cases())
        truth = [exact(row) for row in rows]
        empty = [blank() for row in rows]
        counts = b.recount(truth, empty)
        for key, value in dict(exact_pair=42, exposed_emitted=21, hit=24,
                               new_hit=24, pair_exact=24, risk_rows=12, risk_correct=0).items():
            self.assertEqual(counts['all'][key], value)
        self.assertEqual(counts['positive']['gold'], 24)
        self.assertEqual(counts['negative']['negative_alarm'], 0)
        self.assertEqual(b.recount(empty, truth)['all']['lost_hit'], 24)
        false = deepcopy(truth)
        q, s = rows[1]['predicate'], rows[1]['source']
        false[1].update(eligible=[q], pool=[(q, s)], emitted=[(q, s)], writable=['a'*64])
        counts = b.recount(false, truth)['all']
        for key in ('wrong_eligible', 'new_wrong', 'negative_alarm', 'writable_added'):
            self.assertEqual(counts[key], 1)
        self.assertEqual(counts['pair_exact'], 23)
        with self.assertRaises(ValueError):
            b.recount(empty[1:], truth)

    def test_denial_quote_and_bad_trace(self):
        for group in ('quote', 'denial'):
            row = next(r for r in b.data.cases() if r['group'] == group)
            obs = exact(row)
            if group == 'quote':
                obs['facts'][0].update(quoted=True, factuality='unknown')
            else:
                obs['facts'][0].update(negated=True, factuality='not_asserted')
            self.assertEqual(b.measure(row, obs)['risk_correct'], 1)
            for key in ('pairs', 'derived', 'facts', 'pool'):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    b.measure(row, dict(obs, **{key: []}))
            self.assertEqual(b.measure(row, dict(obs, eligible=obs['events'], writable=['b'*64]))
                             ['risk_correct'], 0)


if __name__ == '__main__':
    print(json.dumps(b.verify(json.loads(b.RESULT.read_bytes())), indent=2, sort_keys=True))
