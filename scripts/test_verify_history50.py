"""Independent assertions on the archived 20/50-turn comparisons."""
from copy import deepcopy
from unittest import TestCase

from scripts import verify_history50 as verify


class HistoryComparison(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.wrapped, cls.after, cls.data = verify.read()
        cls.before = verify.load('AUDIT50-before.json', verify.probe.BEFORE)

    def test_paired_errors_and_history_changes(self):
        for arm, counts in self.data['summary']['arms'].items():
            self.assertEqual((counts['before_correct'], counts['after_correct'], counts['regressed']),
                             (140, 152, 0))
            for old, new in zip(self.before['cases'], self.after['cases'], strict=True):
                earlier, later = old['arms'][arm], new['arms'][arm]
                self.assertEqual(earlier['history_hash'] != later['history_hash'], new['edit'] == 'correction')
                self.assertEqual(set(later['errors']),
                                 {'replacement'} if new['edit'] in ('pause', 'denied') else set())
                if later['errors']:
                    self.assertTrue(later['anchors']['replacement']['selected'])
                    self.assertFalse(later['anchors']['replacement']['eligible'])
                    self.assertEqual(later['anchors']['replacement']['factuality'], 'asserted')
                    edges = later['errors']['replacement']['history']
                    self.assertEqual(len(edges), int(new['edit'] == 'pause'))
                    if edges:
                        turns, _ = verify.stress.scenario(new['length'], new['dense'], new['edit'])
                        self.assertEqual((edges[0][1], verify.slice_utf16(turns, edges[0][2])),
                                         ('recipient', '毛巾'))
        for policy in ('selector', 'transfer'):
            self.assertEqual(verify.probe.recount(self.after, policy), verify.probe.recount(self.before, policy))

    def test_pair_rejects_inconsistent_diagnostics(self):
        for method in (lambda x: x['cases'][0].update(length=50),
                       lambda x: x['timings']['20-True-types'].update(calls=4),
                       lambda x: x['cases'][0]['arms']['vote'].pop('max_slot')):
            bad = deepcopy(self.wrapped)
            method(bad)
            with self.assertRaises(ValueError):
                verify.paired(self.before, self.after, bad)

    def test_balanced_phrase_and_speaker_controls(self):
        for name in ('extra', 'repeated'):
            totals = self.data['summary'][name]
            self.assertEqual((totals['safe_retractions'], totals['false_retractions'], totals['peer_life']),
                             (8, 0, 0))
        for group, totals in self.data['summary']['boundaries'].items():
            self.assertEqual((totals['calls'], totals['peer_life']), (12, 0))
            self.assertEqual((totals['exact'], totals['top']), (12, 12))
            conflict = 12 if 'marked=True' in group else 0
            self.assertEqual((totals['conflicts'], totals['unresolved'], totals['life']),
                             (conflict, conflict, 12 - conflict))

    def test_reject_swapped_inputs_and_impossible_boundaries(self):
        for method in (lambda rows: rows.reverse(), lambda rows: rows.pop(),
                       lambda rows: rows[0]['themes'].append([16, 1, 2]),
                       lambda rows: rows[0]['offers'].append(rows[0]['offers'][0]),
                       lambda rows: rows[0]['offers'][0].__setitem__(1, 1.1)):
            bad = deepcopy(self.data['boundaries'])
            method(bad)
            with self.assertRaises(ValueError):
                verify.check_boundaries(bad)
