"""Validate the round-23 scoring boundary and its archived pre-fix observations."""
import json
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import validate_result
from scripts import audit_consumers23 as audit


class ConsumerAuditTests(TestCase):
    def test_frozen_inputs_rejected_before_any_decode(self):
        with patch.object(audit, 'manifest', return_value={}), patch.object(audit, 'evaluate') as evaluate:
            with self.assertRaisesRegex(ValueError, 'freeze'):
                audit.run()
            evaluate.assert_not_called()

    def test_input_drift_during_replay_cannot_be_published(self):
        original = json.loads(audit.PIN.read_bytes())
        with patch.object(audit, 'manifest', side_effect=[original, {}]), patch.object(audit, 'evaluate'):
            with self.assertRaisesRegex(ValueError, 'during replay'):
                audit.run()

    def test_controls_are_valid_and_rebase_emoji(self):
        for name, _ in audit.CONTROLS:
            with self.subTest(name=name):
                rows, result = audit.probe(name)
                clean = [rows[i] for i in (0, 2, 3)]
                validate_result(result, clean)
                for event in result['events']:
                    turn, start, end = event['predicate']
                    raw = clean[turn]['text'].encode('utf-16-le')
                    self.assertEqual(raw[start * 2:end * 2].decode('utf-16-le'), '喜欢' if turn == 1 else '买')
                    self.assertTrue(all(a['span'][0] <= turn for a in event['arguments']))
                if name == 'emoji':
                    self.assertEqual(result['events'][0]['predicate'], [1, 3, 5])

    def test_reject_ambiguous_or_missing_anchor(self):
        for text in ('小满画画。', '小满写字。'):
            with self.assertRaises(ValueError):
                audit.span(text, '画', 0)

    def test_degraded_stage_is_not_a_pass(self):
        with patch.object(audit.shadow, 'analyze_dialogue', return_value={
            'diagnostics': {'selected': 'candidate', 'errors': {'argument': 'bad'}}
        }):
            with self.assertRaisesRegex(AssertionError, 'fallback'):
                audit.evaluate('clean', 'yes', *audit.probe('clean'))

    def test_baseline_archive_is_bound_to_scorer_and_labels(self):
        # Check the saved experiment. The current engine can evolve independently.
        raw = audit.PIN.with_name('CONSUMERS23-audit.json').read_bytes()
        self.assertEqual(sha256(raw).hexdigest(), '2fdc23b169d1a76134968cac099190a72cfbce0844a32083d2dbe7b1f70a9eb1')
        saved = json.loads(raw)
        self.assertEqual(saved['freeze_sha256'], sha256(audit.PIN.read_bytes()).hexdigest())
        pins = json.loads(audit.PIN.read_bytes())
        script = 'scripts/audit_consumers23.py'
        self.assertEqual(pins[script], sha256((audit.ROOT / script).read_bytes()).hexdigest())
        self.assertEqual(saved['calls'], len(audit.CONTROLS) + len(audit.NATURAL))
        for field, expected in [('controlled', audit.CONTROLS),
                                ('natural', [(k, y) for k, _, y, _ in audit.NATURAL])]:
            observed = [(r['name'], r['label']) for r in saved[field]]
            self.assertEqual(sorted(observed), sorted(expected))
            self.assertEqual(len({n for n, _ in observed}), len(observed))
            for r in saved[field]:
                self.assertEqual(r['life'], len(r['life_predicates']))
                self.assertLessEqual(r['emotion'], r['core'])
                self.assertLessEqual(r['historical_emotion'], r['emotion'])

    def test_baseline_denominators_and_contrasts(self):
        saved = json.loads(audit.PIN.with_name('CONSUMERS23-audit.json').read_bytes())
        for group, expected in [('natural', (9, 1, 0, 5)), ('controlled', (13, 6, 3, 2))]:
            rejected = [r for r in saved[group] if r['label'] == 'no']
            self.assertEqual((len(rejected), sum(bool(r['life']) for r in rejected),
                              sum(r['pas'] for r in rejected),
                              sum(r['unresolved_emotion'] for r in rejected)), expected)
            for r in saved[group]:
                if r['label'] in {'deny', 'absent'}:
                    self.assertFalse(any(r[k] for k in ('core', 'emotion', 'attention', 'life', 'pas')))
