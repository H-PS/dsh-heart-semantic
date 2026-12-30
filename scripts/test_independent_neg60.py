"""Regression tests for the independent audit. No inference or hidden input access."""
from copy import deepcopy
from unittest import TestCase

from scripts import independent_neg60 as audit


def fixture(row):
    p = row['predicate']
    negative, quote, conditional = row['flags']
    event = dict(predicate=p, flags=row['flags'], cues=row['cues'], frame='f',
                 factuality='not_asserted' if negative or quote or conditional else 'asserted',
                 source='reported' if quote else 'speaker', eligible=False, life=False)
    return dict(events=[event], proposals=[p], turns=audit.digest(row['turns']), writable=[])


class PairedEvaluation(TestCase):
    def test_paired_coverage_and_denominators(self):
        rows = list(audit.cases())
        obs = list(map(fixture, rows))
        before = audit.summarize(rows, obs, obs)
        self.assertEqual(before['all']['pair_exact'], 36)
        self.assertEqual(before['all']['risk'], 48)
        self.assertEqual(before['all']['f1'], 1.)
        self.assertEqual([before[k]['rows'] for k in ('2', '20', '50')], [24]*3)
        self.assertIsNone(before['affirmed']['recall'])
        missed = deepcopy(obs)
        missed[0]['events'] = []
        after = audit.summarize(rows, missed, obs)['all']
        self.assertEqual(after['pair_exact'], 35)
        self.assertEqual(after['tp'], 35)
        self.assertEqual(after['selected'], 71)
        self.assertEqual(after['offered'], 72)
        self.assertEqual(after['losses'], 1)

    def test_wrong_turn_or_utf16_boundary(self):
        row = next(audit.cases())
        obs = fixture(row)
        obs['events'][0]['cues'] = [[1, 1, 2]]
        with self.assertRaises(UnicodeDecodeError):
            audit.score(row, obs)
        for cue in ([0, 1, 2], [1, 0, 9000], [True, 0, 2]):
            obs['events'][0]['cues'] = [cue]
            with self.assertRaises(ValueError):
                audit.score(row, obs)
        obs['events'][0]['cues'] = [[1, 0, 2]]
        stats = audit.score(row, obs)
        self.assertEqual((stats['tp'], stats['exact_cue'], stats['exact']), (1, 0, 0))

    def test_writable_leak_and_double_prediction(self):
        row = next(audit.cases())
        obs = fixture(row)
        obs['events'][0].update(eligible=True, life=True, factuality='asserted')
        with self.assertRaises(ValueError):
            audit.score(row, obs)
        obs['writable'].append('f')
        stats = audit.score(row, obs)
        self.assertEqual((stats['risk_asserted'], stats['risk_eligible'], stats['risk_life'], stats['exact']),
                         (1, 1, 1, 0))
        obs['events'] *= 2
        with self.assertRaises(ValueError):
            audit.score(row, obs)

    def test_arm_drift(self):
        diagnostic = dict(selected='candidate', route_mode='candidate', errors={}, missing_modules=[],
                          input_mutations=[], stages=dict.fromkeys(('predicate','argument','crossturn','joint'), 'RUN'))
        for key in ('history_transfer', 'segment_consensus', 'subject_types', 'state_subjects'):
            diagnostic[key] = dict(status='RUN', policy='postposition')
        out = dict(engine_version=audit.ROUTES['base'][1], diagnostics=diagnostic)
        audit.check_route(out, 'base')
        diagnostic[audit.TREATMENT] = dict(status='RUN')
        with self.assertRaises(ValueError):
            audit.check_route(out, 'base')
        out['engine_version'] = audit.ROUTES['trial'][1]
        audit.check_route(out, 'trial')
        diagnostic['stages']['joint'] = 'NOT_RUN'
        with self.assertRaises(ValueError):
            audit.check_route(out, 'trial')

    def test_archive_recount_and_tamper(self):
        import json
        path = audit.DIR/'results.json'
        if not path.exists():
            self.skipTest('pending frozen comparison')
        archive = json.loads(path.read_bytes())
        result = audit.verify(archive)
        self.assertEqual(result['trial']['pairs'], 36)
        for key in ('exact', 'selected', 'risk_life', 'tp'):
            broken = deepcopy(archive)
            broken['arms']['trial']['metrics']['all'][key] += 1
            with self.assertRaises(ValueError):
                audit.verify(broken)
        archive['arms']['base']['observations'].reverse()
        with self.assertRaises(ValueError):
            audit.verify(archive)
