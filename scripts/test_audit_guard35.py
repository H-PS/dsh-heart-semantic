"""Synthetic boundary and tampering cases for the paired audit."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from scripts import audit_guard35 as audit


class Audit(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = dict(turns=[dict(text='我吃了炒饭。', speaker='user')], gold=dict(events=[]))
        cls.model = sha256(audit.MODEL.read_bytes()).hexdigest()
        cls.results = {arm: audit.decode_dialogue(cls.row['turns'], route=route)
                       for arm, route in audit.ROUTES.items()}
        # The immutable consumer view is outside the tampering tests.
        for result in cls.results.values():
            result.pop('consumer_views')

    def measures(self, results):
        return [audit.observe(self.row, results[arm], arm, self.model) for arm in audit.ROUTES]

    def test_rejects_degradation_and_unverified_guard(self):
        for arm, change in [('reference', {'errors': {'joint': 'degraded'}}),
                            ('forced', {'bio_guard': {'status': 'NOT_RUN'}}),
                            ('forced', {'route': audit.ROUTES['reference']}),
                            ('reference', {'bio_guard': {'status': 'RUN'}})]:
            altered = deepcopy(self.results)
            altered[arm]['diagnostics'].update(change)
            with self.subTest(arm=arm, change=change), self.assertRaises(ValueError):
                self.measures(altered)
        result = deepcopy(self.results)
        result['forced']['diagnostics']['bio_guard']['model_sha256'] = 'other-model'
        with self.assertRaisesRegex(ValueError, 'unverified guard'):
            self.measures(result)

    def test_cut_provenance_and_geometry(self):
        info = self.results['forced']['diagnostics']['bio_guard']
        before, after = self.measures(self.results)
        delta, roles = audit.contrast(before, after, info)
        self.assertEqual(roles, {'theme': 1})
        self.assertEqual(delta['predicate_removed_fp'], 1)
        self.assertEqual(after[0]['negative_ok'], 0)
        with self.assertRaisesRegex(ValueError, 'cut count'):
            audit.contrast(before, after, dict(info, demoted=0))
        with self.assertRaisesRegex(ValueError, 'promotion'):
            audit.contrast(after, before, info)
        after[1].popitem()
        with self.assertRaisesRegex(ValueError, 'geometry'):
            audit.contrast(before, after, info)

    def test_duplicate_and_mismatched_triples(self):
        result = deepcopy(self.results)
        out = result['forced']
        out['triples'].append(out['triples'][0])
        with self.assertRaisesRegex(ValueError, 'duplicate triple'):
            self.measures(result)
        out['triples'].clear()
        with self.assertRaisesRegex(ValueError, 'inconsistent role'):
            self.measures(result)

    def test_lost_gold_predicate_cannot_hide_in_net_totals(self):
        gold = {(1, 0, 1), (1, 2, 3)}
        x, y = sorted(gold)
        needed = {(p, 'actor', (0, 0, 1)) for p in gold}
        base = (None, {x: [], y: []}, gold, {x}, needed, {(x, 'actor', (0, 0, 1))}, needed)
        now = (None, {x: ['policy:time', audit.ALT], y: []}, gold, {y}, needed,
               {(y, 'actor', (0, 0, 1))}, needed)
        delta, _ = audit.contrast(base, now, dict(policy='policy', demoted=1))
        for k in ['predicate_lost_tp', 'predicate_gained_tp', 'role_lost_tp', 'role_gained_tp', 'demoted_gold']:
            self.assertEqual(delta[k], 1)

    def test_family_swap_includes_zero_hit_families_that_change_micro_denominator(self):
        def counts(hit, predictions):
            return dict(role_hit=hit, role_predicted=predictions, role_gold=2)
        shared = counts(1, 2)
        families = {'a': dict(reference=shared, forced=shared)}
        self.assertEqual(audit.sensitivity(families)['two_sided_fraction'], 1)
        families.update(b=dict(reference=counts(0, 3), forced=counts(0, 1)),
                        c=dict(reference=counts(1, 3), forced=counts(1, 2)))
        result = audit.sensitivity(families)
        self.assertEqual((result['active_families'], result['assignments'], result['extreme']), (2, 4, 2))
        self.assertAlmostEqual(result['observed_delta'], 4/11 - 4/14, places=5)
