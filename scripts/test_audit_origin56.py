"""No engine calls. Replay published counts and test failures before decoding."""
from copy import deepcopy
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_origin56 as a


class OriginReplay(TestCase):
    def test_extra_method_requires_a_matching_pin_before_inference(self):
        with patch.object(a, 'experiment') as run:
            for pin in ['', 'bad', '0'*64]:
                with self.subTest(pin), self.assertRaises(ValueError):
                    a.cli(['--extra-sha256', pin])
            run.assert_not_called()
            a.cli([])
            run.assert_called_once_with({})

    def test_freeze_and_preflight(self):
        self.assertEqual(a.inventory({})['freeze'], a.FREEZE)
        sha = sha256(Path(a.origin.__file__).read_bytes()).hexdigest()
        strategy = partial(a.origin.strategy, arm='reserve')
        record = a.inventory({'copy': (strategy, sha)})['extras']['copy']
        self.assertEqual(record['sha256'], sha)
        self.assertEqual(record['parameters_sha256'], a.digest(dict(arm='reserve')))
        for name, fn, pin in [('guard', strategy, sha), ('copy', strategy, '0'*64),
                              ('copy', partial(strategy, weights={}), sha)]:
            with self.subTest(name), self.assertRaises(ValueError):
                a.inventory({name: (fn, pin)})

    def test_inference_does_not_accept_annotations(self):
        row = dict(id=0, turns=[dict(speaker='A', text='早。')])
        with patch.object(a.old, 'run') as run:
            for case in [dict(row, positive=True), dict(row, id=False),
                         dict(row, turns=[dict(row['turns'][0], role='actor')])]:
                with self.assertRaisesRegex(ValueError, 'inference field'):
                    a.infer([case], None)
            run.assert_not_called()
            def mutate(batch, method):
                batch[0]['turns'][0]['text'] = '晚。'
                return {0: {}}, {}
            run.side_effect = mutate
            with self.assertRaisesRegex(ValueError, 'batch changed'):
                a.infer([row], None)
            self.assertEqual(row['turns'][0]['text'], '早。')
            run.return_value = {1: {}}, {}
            run.side_effect = None
            with self.assertRaisesRegex(ValueError, 'batch changed'):
                a.infer([row], None)

    def test_complete_eligibility_is_separate_from_edge_score(self):
        event = dict(predicate=[0, 1, 2], arguments=[dict(role='actor', span=[0, 0, 1])],
                     source='speaker', source_span=[0, 0, 1], memory_eligible=True)
        def obs(e):
            return a.evidence({0: dict(events=[e], argument_candidates=[], triples=[])})
        for change in [dict(arguments=[]), dict(source_span=None), dict(source='quoted_other')]:
            delta = a.audit.difference(obs(event), obs(dict(event, **change)))
            self.assertEqual(delta['eligible'], dict(before=1, after=1, gained=1, lost=1))
            self.assertEqual(delta['emitted']['gained'], 0)

    def test_independent_recount_and_no_projection_disclosure(self):
        archive = a.audit.read(a.audit.ORIGINAL, a.audit.GUARD)
        guard = archive['arms']['guard']
        out = a.summary(48, guard, guard, 'copy', 1.0)
        self.assertNotIn('observations', out)
        self.assertEqual(out['paired'], a.audit.verify())
        corrupt = deepcopy(guard)
        corrupt['metrics']['all']['hit'] += 1
        with self.assertRaisesRegex(ValueError, 'metric recount'):
            a.summary(48, guard, corrupt, 'copy', 1.0)
