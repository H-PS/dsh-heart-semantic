"""Unit checks with stand-in frames only. No decoding or reading sealed scenes."""
from unittest import TestCase
from unittest.mock import patch

from scripts import blind43 as b
from scripts.test_audit_perspective41 import empty_result


MODEL = 'a' * 64


def stand_in(*, typed=False):
    frame = empty_result()
    pred = [0, 3, 4]
    subject = dict(role='experiencer', span=[0, 2, 3])
    evidence = [b.STATE_MARKER]
    info = frame['diagnostics']
    info['state_subjects'] = dict(status='RUN', model_sha256=b.STATE, policy=b.STATE_MARKER, rescored=1)
    if typed:
        evidence.append(b.TYPE_MARKER)
        info['subject_types'] = dict(status='RUN', model_sha256=MODEL, policy=b.TYPE_MARKER, rescored=1)
    frame['candidates'].append(dict(predicate=pred))
    frame['argument_candidates'].append(dict(subject, predicate=pred, evidence=evidence))
    frame['events'].append(dict(predicate=pred, arguments=[subject]))
    return frame


class Scorer(TestCase):
    def setUp(self):
        self.row = b.data.parse('E self 🎈[我]{累}了。', 'test')
        self.result = stand_in()

    def observe(self):
        return b.observe(self.row['turns'], self.row, self.result)

    def test_paired_and_buckets(self):
        hit = self.observe()
        self.result['events'][0]['arguments'][0]['role'] = 'actor'
        wrong = self.observe()
        self.result['events'][0]['arguments'].clear()
        empty = self.observe()
        self.result['argument_candidates'].clear()
        missing = self.observe()
        self.result['events'].clear()
        rejected = self.observe()
        self.result['candidates'].clear()
        absent = self.observe()
        points = [wrong, empty, missing, rejected, absent, hit]
        measured = b.paired([(p, hit) for p in points] + [(hit, wrong)])
        self.assertEqual(measured['state']['subject'], dict(tp=2, fp=1, fn=5, precision=.666667,
                                                           recall=.285714, f1=.4))
        self.assertEqual(measured['state']['buckets'],
                         dict(hit=2, wrong_selection=1, empty_selection=1, no_subject_candidate=1,
                              not_selected=1, not_proposed=1))
        self.assertEqual(measured['types']['role_only_error'], 1)
        self.assertEqual(measured['paired']['exact'], dict(added=5, dropped=1, exploratory_two_sided_sign_p=.21875))
        self.assertEqual(b.paired([(hit, hit)])['paired']['exact']['exploratory_two_sided_sign_p'], 1.)
        with self.assertRaises(ValueError):
            b.paired([])

    def test_historical_errors_count_against_local_targets(self):
        self.row = b.data.parse('E self [我]也一样。|现在{累}了。', 'test')
        self.result['events'][0].update(predicate=[1, 2, 3], arguments=[dict(role='experiencer', span=[0, 0, 1])])
        self.result['consumer_views']['life']['events'].extend(self.result['events'])
        hit = self.observe()
        self.result['events'][0]['arguments'][0]['span'] = [0, 1, 2]
        wrong = self.observe()
        self.row = b.data.parse('E self 我也一样。|现[我]{累}了。', 'test')
        local = self.observe()
        report = b.paired([(hit, wrong), (local, local)])
        self.assertEqual(report['state']['history'], dict(tp=1, fp=1, fn=0, precision=.5, recall=1.))
        self.assertEqual(report['types']['history'], dict(tp=0, fp=2, fn=1, precision=0., recall=0.))
        self.assertEqual(report['types']['life_unbound_tp'], 2)
        self.assertEqual(report['types']['wrong_span'], 2)

    def test_consumer_integrity(self):
        event = self.result['events'][0]
        self.result['consumer_views']['life']['events'] = [event, event]
        with self.assertRaisesRegex(ValueError, 'duplicate consumer event'):
            self.observe()
        self.result['consumer_views']['life']['events'] = [dict(event, arguments=event['arguments'] * 2)]
        with self.assertRaisesRegex(ValueError, 'duplicate consumer role'):
            self.observe()
        self.result['consumer_views']['life']['events'] = []
        event['arguments'] *= 2
        with self.assertRaisesRegex(ValueError, 'duplicate subject'):
            self.observe()

    def test_diagnostics_must_match_evidence(self):
        self.assertEqual(b.check(self.result, False, MODEL)[1:], (1, 0))
        self.assertEqual(b.check(stand_in(typed=True), True, MODEL)[1:], (1, 1))
        for mutate in (
            lambda f: f['diagnostics']['subject_types'].update(rescored=True),
            lambda f: f['diagnostics']['subject_types'].update(rescored=0),
            lambda f: f['diagnostics']['subject_types'].update(status='NOT_RUN'),
            lambda f: f['diagnostics']['state_subjects'].update(rescored=0),
            lambda f: f['diagnostics']['subject_types'].update(model_sha256=b.STATE),
            lambda f: f['argument_candidates'][0].update(span=[1, 1, 2]),
            lambda f: f['argument_candidates'][0].update(evidence=[b.TYPE_MARKER]),
            lambda f: f['argument_candidates'][0]['evidence'].append(b.STATE_MARKER),
        ):
            fake = stand_in(typed=True)
            mutate(fake)
            with self.assertRaises(ValueError):
                b.check(fake, True, MODEL)
        self.result['argument_candidates'][0]['evidence'].append(b.TYPE_MARKER)
        with self.assertRaisesRegex(ValueError, 'reference'):
            b.check(self.result, False, MODEL)

    def test_balanced_order_and_vocabulary(self):
        types = []
        def mock_decode(turns, config):
            self.assertEqual(turns, self.row['turns'])
            self.assertTrue(config['state_subjects'])
            types.append(config.get('subject_types', False))
            return stand_in(typed=types[-1])
        report = b.evaluate([self.row] * 2, {'累'}, MODEL, mock_decode)
        self.assertEqual(types, [False, True, True, False])
        self.assertEqual(report['by_vocabulary']['seen'], report['totals'])
        self.assertEqual(report['types_rescored'], 2)
        self.assertEqual(report['timing']['types']['calls'], 2)

    def test_reject_mutation_and_drift(self):
        def mutate(turns, config):
            turns.clear()
            return self.result
        with self.assertRaisesRegex(ValueError, 'mutated inputs'):
            b.evaluate([self.row], set(), MODEL, mutate)
        def drift(turns, config):
            frame = stand_in(typed='subject_types' in config)
            if 'subject_types' in config:
                frame['candidates'].clear()
            return frame
        with self.assertRaisesRegex(ValueError, 'proposal drift'):
            b.evaluate([self.row], set(), MODEL, drift)

    def test_preflight_rejects_missing_revisions_or_models(self):
        with self.assertRaisesRegex(ValueError, 'full engine commit'):
            b.revision_check('HEAD', MODEL)
        with self.assertRaisesRegex(ValueError, 'invalid type model'):
            b.revision_check('1' * 40, b.STATE)
        with patch.object(b.prior, 'digest', return_value='0' * 64), patch.object(b, 'frozen') as load:
            with self.assertRaisesRegex(ValueError, 'model file drift'):
                b.audit('0' * 64, '1' * 40, MODEL)
            load.assert_not_called()
        with patch.object(b.prior, 'digest', side_effect=[b.STATE, MODEL]), \
                patch.object(b.subprocess, 'check_output', side_effect=[b'commit', b'', b'extra.py']):
            with self.assertRaisesRegex(ValueError, 'untracked'):
                b.revision_check('1' * 40, MODEL)
