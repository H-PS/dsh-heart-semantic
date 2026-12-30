"""Checks use synthetic frames only. No blind model run, sealed data or other splits."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts import blind42 as b
from scripts.test_audit_perspective41 import empty_result


class BlindScoring(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='user', text='🙂我修了窗帘。')]
        self.ref = dict(predicate=[0, '修'], subject=[0, '我'], role='actor', life=True, emotion=False)
        self.event = dict(predicate=[0, 3, 4], arguments=[dict(role='actor', span=[0, 2, 3])])
        self.result = empty_result()
        self.result['events'].append(self.event)

    def observe(self):
        return b.score(self.turns, self.ref, self.result)

    def test_losses_and_gains(self):
        hit = self.observe()
        self.event['arguments'][0]['role'] = 'experiencer'
        wrong = self.observe()
        self.event['arguments'].clear()
        empty = self.observe()
        self.result['events'].clear()
        missing = self.observe()
        measured = b.paired([(wrong, hit), (missing, hit), (hit, empty), (empty, hit)])
        self.assertEqual(measured['candidate']['target_subject'],
                         dict(tp=1, fp=1, fn=3, precision=.5, recall=.25, f1=.333333))
        self.assertEqual(measured['candidate']['role_only_error'], 1)
        self.assertEqual(measured['state']['target_subject']['tp'], 3)
        self.assertEqual(measured['paired']['exact'], dict(added=3, dropped=1, exploratory_two_sided_sign_p=.625))

    def test_reject_drift(self):
        with TemporaryDirectory() as temp:
            cases = Path(temp) / 'cases.json'
            cases.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'data drift'):
                b.load(cases)

    def test_duplicate_and_unbound(self):
        self.result['events'].append(self.event)
        with self.assertRaisesRegex(ValueError, 'duplicate frame'):
            self.observe()
        self.result['events'].clear()
        self.result['consumer_views']['life']['events'].append(self.event)
        with self.assertRaisesRegex(ValueError, 'unbound consumer'):
            self.observe()

    def test_pinned_intervention_must_run(self):
        model = 'c' * 64
        baseline = b.check(self.result, False, model)
        marker = dict(status='RUN', policy='rank:state-path-v2', rescored=0, model_sha256=model)
        self.result['diagnostics']['state_subjects'] = marker
        self.assertEqual(b.check(self.result, True, model), baseline)
        with self.assertRaisesRegex(ValueError, 'leaked'):
            b.check(self.result, False, model)
        for change in (dict(status='SKIP'), dict(policy='other'), dict(rescored=True),
                       dict(rescored=-1), dict(model_sha256='d' * 64)):
            self.result['diagnostics']['state_subjects'] = dict(marker, **change)
            with self.assertRaisesRegex(ValueError, 'unexpected'):
                b.check(self.result, True, model)
