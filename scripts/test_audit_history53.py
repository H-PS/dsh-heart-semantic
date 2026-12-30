"""Check independently labelled probes and accounting, without training the selector."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_history53 as audit


class Audit53Tests(TestCase):
    def test_frozen_pairs_and_utf16(self):
        rows = audit.fixtures()
        self.assertEqual(len(rows[20]), 28)
        for left, right in zip(rows[20], rows[50], strict=True):
            self.assertEqual(left['turns'], right['turns'][-20:])
            for row in (left, right):
                turns = row['turns']
                self.assertEqual(audit.surface(turns, list(row['obj'])), audit.GOODS[row['kind']])
                for key in ('question', 'answer'):
                    self.assertEqual(audit.surface(turns, list(row[key])), '甜')
                self.assertEqual(turns[-3]['speaker'] == 'other', row['cue'] == 'peer')
        self.assertEqual(audit.anchor([dict(text='🍐雪梨。')], 0, '雪梨'), (0, 2, 4))
        with patch.dict(audit.GOODS, double='红梨'), self.assertRaisesRegex(ValueError, 'fixture drift'):
            audit.fixtures()

    def test_old_person_old_object_and_repeated_mention_are_separate(self):
        row = next(r for r in audit.scenarios() if r['cue'] == 'cancel' and r['kind'] == 'nested')
        p, s, q, a = row['order'], row['obj'], row['question'], row['answer']
        self.assertEqual(audit.relation(s, s), 'exact')
        self.assertEqual(audit.relation((s[0], 0, s[1]), s), 'elsewhere')
        self.assertIsNone(audit.relation((s[0]+1, *s[1:]), s))
        args = [dict(predicate=q, role='actor', span=(s[0], 0, 1)),
                dict(predicate=q, role='theme', span=(s[0], s[1]+3, s[2])),
                dict(predicate=a, role='theme', span=(s[0]+1, *s[1:]))]
        out = dict(triples=args, argument_candidates=args, consumer_views=dict(life=dict(events=[])))
        events = {p:dict(factuality='asserted', memory_eligible=True)}
        with patch.object(audit, 'checked', return_value=events):
            counts = audit.inspect(row, out)['counts']
            self.assertEqual((counts['qa_old_object'], counts['qa_old_other'], counts['cancel_turn_theme']),
                             (1, 1, 1))
            self.assertEqual(counts['old_after_invalid'], 2)
            self.assertEqual(counts['confirmed_then_reused'], 0)
            self.assertEqual(counts['partial'], 1)
            self.assertEqual(counts['reference_targets'], 0)
            events[p]['revision_provenance'] = dict(confirmed=True, span=[17, 1, 3],
                                                    target=dict(original=s, mention=[17, 0, 1]))
            with self.assertRaisesRegex(ValueError, 'wrong cancellation mention'):
                audit.inspect(row, out)

    def test_disjoint_history_error_buckets(self):
        p = (2, 0, 1)
        gold = {p:dict(roles=dict(theme=(0, 2, 5), actor=(2, 1, 2)))}
        for edge, label in (
                ((p, 'theme', (0, 2, 5)), 'exact'),
                (((2, 0, 2), 'theme', (0, 2, 5)), 'false_predicate'),
                ((p, 'recipient', (0, 2, 5)), 'extra_role'),
                ((p, 'actor', (0, 1, 2)), 'local_required'),
                ((p, 'theme', (1, 2, 5)), 'wrong_turn'),
                ((p, 'theme', (0, 3, 5)), 'nested'),
                ((p, 'theme', (0, 2, 6)), 'nested'),
                ((p, 'theme', (0, 1, 3)), 'other_boundary')):
            self.assertEqual(audit.classify(edge, gold), label)

    def test_real_revocation_and_corrupted_projection(self):
        rows = [next(r for r in audit.scenarios() if r['cue'] == cue and r['kind'] == 'double')
                for cue in ('plain', 'cancel', 'withdraw', 'change')]
        raw = [dict(id=r['id'], turns=r['turns']) for r in rows]
        study = audit.audit.study.old
        outputs, _ = study.run(raw, study.REFINE)
        summary = audit.summarize(rows, outputs)
        total = summary['groups']['total']
        self.assertEqual((total['rows'], total['expected_restrictions'], total['reference_targets']), (4, 3, 4))
        self.assertEqual(total['confirmed_safe'], 3)
        self.assertEqual(total['qa_history'], sum(len(r['qa']) for r in summary['probes'].values()))
        with self.assertRaisesRegex(ValueError, 'missing predictions'):
            audit.summarize(rows[1:], outputs)
        damaged = json.loads(json.dumps(outputs[rows[0]['id']]))
        damaged['consumer_views']['emotion']['self_reports'] = [dict(predicate=rows[0]['order'])]
        with self.assertRaisesRegex(ValueError, 'consumer drift'):
            audit.checked(rows[0]['turns'], damaged)

    def test_failed_publish_does_not_truncate_prior_result(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'audit.json'
            audit.publish(path, {'completed': True})
            with self.assertRaises(ValueError):
                audit.publish(path, {'bad': float('nan')})
            with patch.object(Path, 'replace', side_effect=OSError), self.assertRaises(OSError):
                audit.publish(path, {'completed': False})
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(json.loads(path.read_bytes()), {'completed': True})
