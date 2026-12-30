from copy import deepcopy
from unittest import TestCase

from scripts import audit_window83 as audit


class WindowAudit(TestCase):
    def test_protocol(self):
        data = audit.corpus()
        self.assertEqual(audit.manifest(data)['sha256'], audit.FIXTURE)
        self.assertEqual(len(data), 8)
        for lines in data.values():
            self.assertEqual(len({item.text for item in lines}), 112)
            self.assertEqual([lines[i - 1].mode for i in [19, 52, 65, 66]],
                             ['silent', 'silent', 'ellipsis', 'subject_out'])
            for size in audit.MAIN:
                self.assertTrue(lines[size - 1].targets)
                probes = audit.probes(lines, size)
                self.assertEqual(audit.geometry([dict(span=k) for k in probes], lines).keys(), probes)

    def test_exact_units(self):
        lines = [audit.line(0, '🔦[看]！', 'explicit')]
        self.assertEqual(lines[0].targets, ((0, 2, 3),))
        for span in ([True, 2, 3], [0, 2, 3.0], [0, 1, 3], [0, 0, 1], [0, -1, 2], [0, 1, 1],
                     [-1, 1, 2], [1, 2, 3], [0, 0, 5], [0, 2]):
            with self.subTest(span=span), self.assertRaises(ValueError):
                audit.geometry([dict(span=span)], lines)
        obs = audit.geometry([dict(span=[0, 2, 3])] * 2 + [dict(span=[0, 0, 4])], lines)
        quality = audit.section(lines, 1, obs)
        self.assertEqual((quality['hits'], quality['after_astral_hits'], quality['duplicates']), (1, 1, 1))
        self.assertEqual(audit.section(lines, 1, {(0, 0, 4): ['a']})['hits'], 0)

    def test_excludes_new_and_expired(self):
        lines = [audit.line(t, '[去]吧', 'explicit') for t in range(51)]
        previous = {(t, 0, 1): ['old'] for t in (0, 1, 2, 3)}
        current = {(t, 0, 1): ['new'] for t in (1, 3, 4, 50)}
        current[3, 0, 2] = ['long']
        result = audit.edge(lines, 51, previous, current)
        self.assertEqual(result, dict(edges=1, active=4, rewritten=3, vanished=1, silent_both_positive=45,
                                      added=2, removed=1, common=2, attributes_changed=2, previous_hits=3, lost=1))

    def test_strict_failures_and_projection(self):
        lines = [audit.line(t, '[去]吧', 'explicit') for t in range(51)]
        saved = deepcopy(lines)

        def mutate(rows):
            rows[0]['speaker'] = 'changed'
            return [], {}

        def bad(rows):
            raise ValueError()

        for predictor, error in ((mutate, 'mutated'), (bad, 'exception:ValueError'),
                                 (lambda rows: ([dict(span=[50, 0, 4])], {}), 'illegal'),
                                 (lambda rows: ([dict(span=[0, 0, 1])] * 193, {}), 'capacity'),
                                 (lambda rows: ([dict(span=[0, 0, 1])], {}), 'outside')):
            self.assertEqual(audit.query('W', predictor, lines)[2][error], 1)
        self.assertEqual(lines, saved)
        for arm, index in (('C', 0), ('T', 1)):
            snapshot, _, errors = audit.query(arm, lambda rows: [dict(span=[0, 0, 1])], lines)
            self.assertFalse(errors)
            self.assertEqual(set(snapshot), {(index, 0, 1)})
            self.assertEqual(audit.section(lines, 51, snapshot)['outside'], int(arm == 'C'))

    def test_size_ceiling_and_last(self):
        lines = [audit.line(t, '[去][看][蓝][天][吧]', 'explicit') for t in range(50)]
        obs = {(49, 0, 1): ['seen']}
        result = audit.section(lines, 50, obs)
        self.assertEqual((result['probes'], result['ceiling'], result['feasible_sections']), (250, 192, 0))
        self.assertEqual((result['tail_starved'], result['tail_any'], result['tail_last']), (0, 1, 0))
        self.assertEqual(audit.percentiles(range(1_000_000, 21_000_000, 1_000_000)),
                         dict(p50=10, p95=19, p99=20))

    def test_archived_counts(self):
        from collections import Counter, defaultdict
        import json

        path = audit.ROOT / 'reports/s90-final/v3/WINDOW83-AUDIT.json'
        obj = json.loads(path.read_bytes())
        self.assertEqual(audit.digest(obj['manifest']), audit.digest(audit.manifest(audit.corpus())))
        self.assertEqual(set(obj['arms']), set(audit.ARMS))
        self.assertEqual(audit.gates(obj['arms']), obj['gates'])
        self.assertEqual(all(obj['gates'].values()), obj['pass_all'])
        buckets = (('age_0', 'age_1_19', 'age_20_49'), ('after_astral', 'plain_prefix'),
                   ('subject_out', 'other_explicit'))
        for name, group in obj['arms'].items():
            by_size, by_load, by_step = (defaultdict(Counter) for _ in range(3))
            pool, drift = Counter(), Counter()
            self.assertEqual(set(group['observations']), set(audit.STORIES))
            for sample, sections in group['observations'].items():
                info = obj['manifest']['samples'][sample]
                self.assertEqual(sorted(map(int, sections)), audit.LENGTHS)
                for length, record in sections.items():
                    size = int(length)
                    if size in audit.MAIN:
                        snapshot = record['quality']
                        self.assertEqual(snapshot['probes'], info['probes'][audit.MAIN.index(size)])
                        self.assertEqual(snapshot['ceiling'], min(192, snapshot['probes']))
                        self.assertLessEqual(snapshot['hits'], min(snapshot['unique_retained'], snapshot['probes']))
                        self.assertLessEqual(snapshot['tail_starved'] + snapshot['tail_any'], 1)
                        self.assertLessEqual(snapshot['tail_last'], snapshot['tail_any'])
                        self.assertLessEqual(snapshot['unique_retained'] + snapshot['outside'], snapshot['candidates'])
                        for suffix in ('_hits', '_probes'):
                            for parts in buckets:
                                self.assertEqual(sum(snapshot.get(key + suffix, 0) for key in parts),
                                                 snapshot[suffix[1:]])
                        pool.update(snapshot)
                        by_size[length].update(snapshot)
                        by_load[info['load']].update(snapshot)
                    if size in audit.EDGES:
                        change = record['drift']
                        self.assertLessEqual(change['active'], min(49, size - 1))
                        self.assertLessEqual(change['vanished'], change['rewritten'])
                        self.assertLessEqual(change['rewritten'], change['active'])
                        self.assertLessEqual(change['lost'], min(change['removed'], change['previous_hits']))
                        self.assertLessEqual(change['attributes_changed'], change['common'])
                        drift.update(change)
                        by_step[length].update(change)
            self.assertEqual(pool, group['totals'])
            self.assertEqual(drift, group['drift'])
            self.assertEqual(by_size, group['by_size'])
            self.assertEqual(by_load, group['by_load'])
            self.assertEqual(by_step, group['by_edge'])
            self.assertEqual(sum(t['n'] for t in group['timing'].values()), 96)
            self.assertEqual(group['checks']['calls'], 337 if name == 'W' else 321)
