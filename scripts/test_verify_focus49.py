"""Recount the independent publication matrix from observed version references."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from scripts.verify_focus49 import scenarios

REPORT = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3'
FROZEN = 'f888790ea9fe6a0d743d8aafc8bd62c112639a6d7d1ad3b9a82a8199549f54bc'


class PublicationAudit(TestCase):
    def test_cases(self):
        cases = list(scenarios())
        self.assertEqual(sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(), FROZEN)
        self.assertEqual(len({case[0] for case in cases}), 40)
        for name, prefix, rows, target, should_keep in cases:
            kind, cue, change = name.split('/')
            self.assertEqual(rows[:len(prefix)], prefix)
            self.assertEqual(len(rows) == 51, change == 'evict')
            self.assertEqual(target, 'reply.1' if kind == 'dependent' else 'old.1')
            self.assertEqual(should_keep, kind == 'ambiguous' or cue in {
                'unrelated', 'peer', 'conditional', 'quoted', 'denied'})
            self.assertNotEqual(rows[-3]['speaker'], rows[-1]['speaker'])

    def check_record(self, report):
        self.assertEqual(report['case_sha256'], FROZEN)
        self.assertEqual(report['generated'], 0)
        for name, arm in report['arms'].items():
            self.assertEqual(arm['decoded'], 40 if name == 'cold' else 80)
            self.assertEqual(len(arm['outcomes']), 40)
            misses = Counter()
            for key, _, _, target, keep in scenarios():
                group = key.split('/')[0] + ('_retain' if keep else '_exclude')
                misses[group] += 1
                for field in ('pco', 'pas'):
                    actual = arm['outcomes'][key][field]
                    expected = {'fresh.1', target} if keep else {'fresh.1'}
                    self.assertEqual(actual, sorted(set(actual)))
                    self.assertLessEqual(set(actual), {target, 'fresh.1'})
                    errors = set(actual) ^ expected
                    misses[f'{group}_{field}_errors'] += int(target in errors)
                    misses['lost_fresh_' + field] += int('fresh.1' in errors)
            self.assertEqual(dict(misses), arm['totals'])

    def test_before(self):
        raw = (REPORT / 'FOCUS49-AUDIT-before.json').read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         'b25ee4c38b9ead2d5f6cc1a706e519a6a2d3eae6be78ac4c9bda2fc0c5c21dc1')
        report = json.loads(raw)
        self.check_record(report)
        self.assertEqual(report['arms']['cold']['totals']['control_exclude_pas_errors'], 9)
        self.assertEqual(report['arms']['warm']['totals']['ambiguous_retain_pco_errors'], 4)

    def test_restored_after(self):
        raw = (REPORT / 'FOCUS49-AUDIT-after.json').read_bytes()
        self.assertEqual(sha256(raw).hexdigest(),
                         '993f8b89ecbeef09a3bc1c6a72d00ea086eea7d08e13c880fccdcb996068be28')
        report = json.loads(raw)
        self.check_record(report)
        self.assertEqual(set(report['source_sha256']), {'focus.py', 'focus_checkpoint.py'})
        self.assertEqual(report['source_sha256']['focus.py'], report['focus_sha256'])
        self.assertEqual(set(report['arms']), {'cold', 'warm', 'restored'})
        cold, warm, restored = (report['arms'][key] for key in ('cold', 'warm', 'restored'))
        self.assertEqual(cold['totals']['control_exclude_pas_errors'], 9)
        self.assertEqual(cold['totals']['ambiguous_retain_pco_errors'], 4)
        self.assertGreater(restored['max_checkpoint_bytes'], 0)
        self.assertEqual(restored['outcomes'], warm['outcomes'])
        self.assertFalse(any(v for k, v in restored['totals'].items()
                             if k.endswith('_errors') or k.startswith('lost_fresh_')))
