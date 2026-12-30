"""Independent geometry, guard and regression checks for HISTORY51."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_support51 as audit


class AuditTests(TestCase):
    def test_unicode_anchors_and_pressure(self):
        for name in audit.TAILS:
            small, _, _ = audit.trajectory(20, name)
            long, anchors, answer = audit.trajectory(50, name)
            self.assertEqual(long[-20:], small)
            self.assertEqual({x['speaker'] for x in long} >= {'third'}, name == 'third')
            for label, (p, _) in anchors.items():
                self.assertEqual(audit.surface(long, list(p)), '订' if label == 'revoked' else '买')
            self.assertLess(anchors['original'][0], anchors['replacement'][0])
            if name == 'silence':
                self.assertIsNone(answer)
        with patch.dict(audit.TAILS, emoji=('哪件事？', '🙂弄完了。', 'asserted')):
            turns, _, p = audit.trajectory(20, 'emoji')
            self.assertEqual(p, (19, 2, 3))
            self.assertEqual(audit.surface(turns, list(p)), '弄')

    def test_history_is_not_permission(self):
        p = [1, 0, 1]
        active = dict(events=[dict(predicate=p, status='unknown', memory_eligible=False, unresolved=True,
                                   factuality='asserted', attribution=dict(reason='speaker_assertion',
                                   claim_factuality='asserted', cues={}))],
                      triples=[dict(predicate=p, role='theme', span=[0, 0, 1])], candidates=[],
                      argument_candidates=[], entities=[], consumer_views={'life': {'events': []}})
        guarded = deepcopy(active)
        guarded['events'][0].update(factuality='unknown')
        guarded['events'][0]['attribution'].update(reason=audit.GUARD, claim_factuality='unknown')
        self.assertEqual(audit.guarded_delta(dict(events=[]), active, guarded), [(tuple(p), None)])
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            audit.guarded_delta(active, active, guarded)
        guarded['events'][0]['memory_eligible'] = True
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            audit.guarded_delta(dict(events=[]), active, guarded)

    def test_reference_requires_all_heads_and_movements(self):
        record = audit.load('HISTORY51-support-dev.json', audit.SUPPORT)
        weights = {k: v['sha256'] for k, v in record['weights'].items()}
        totals = {name: Counter() for name in record['arms']}
        for obj, err in (({}, 'head'), (weights, 'count')):
            with self.assertRaisesRegex(ValueError, err):
                audit.verify_reference(record, obj, totals)
        with self.assertRaisesRegex(ValueError, 'arm'):
            audit.verify_reference(record, weights, {})
