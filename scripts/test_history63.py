"""Check train/dev-only null decisions and the accounting of occupied slots."""
from collections import Counter, defaultdict
from copy import deepcopy
from unittest import TestCase

from scripts import diagnose_history63 as diag, history63 as h


class SlotDecision(TestCase):
    def setUp(self):
        self.p = (1, 1, 2)
        self.turns = [dict(speaker='甲', text='🌿桌子和柜子'), dict(speaker='乙', text='我搬了')]
        self.row = dict(turns=self.turns, family='move',
                        gold=dict(events=[dict(predicate=list(self.p), roles=dict(theme=[0, 2, 4]))]))
        predicate = dict(predicate=list(self.p), kind='explicit', confidence=.83, evidence=[])
        move = dict(predicate=list(self.p), role='theme', confidence=.8, evidence=[], span=[0, 5, 7])
        other = dict(move, span=[0, 2, 4], confidence=.4)
        local = dict(move, role='actor', span=[1, 0, 1])
        event = dict(predicate, arguments=[move, local], memory_eligible=False, status='asserted',
                     factuality='asserted', quoted=False, hypothetical=False, negated=False,
                     unresolved=False, source='speaker')
        self.out = dict(events=[event], triples=[move, local], candidates=[predicate],
                        argument_candidates=[move, local, other])
        self.edge, self.rival = map(h.base.key, (move, other))

    def test_diagnostic_slot_bound_does_not_hide_ranking_losses(self):
        c = defaultdict(Counter)
        diag.count(self.row, self.out, c)
        self.assertEqual(c['historical'], dict(gold=1, hits=0, fp=1, missing=0))
        self.assertEqual(c['active_pool']['below_or_at_null'], 1)
        self.assertEqual(c['pruning']['swap_capacity'], 1)
        self.assertEqual(c['pruning']['all_wrong_fp'], 1)

    def test_reject_unusable_losing_options(self):
        for k, v in (('confidence', True), ('confidence', float('nan')), ('span', [0, 1, 2]),
                     ('role', 'invalid'), ('predicate', [1, 2, 3])):
            out = deepcopy(self.out)
            out['argument_candidates'][-1][k] = v
            with self.assertRaises(ValueError):
                diag.count(self.row, out, defaultdict(Counter))
            with self.assertRaises(ValueError):
                h.available(self.turns, out)

    def test_training_weight_per_slot_and_null_tie(self):
        scene = h.available(self.turns, self.out)
        x, y, w, fam = h.training([self.row], [scene], 'slot')
        self.assertEqual((y, sum(w), fam), ([1, 0, 1, 0], 1., ['move'] * 4))
        self.assertEqual(x[0], {k: -v for k, v in x[1].items()})
        models = {k: dict(bias=-1.) for k in h.FEATURES}
        self.assertEqual(h.decisions(scene, models, 'unanimous', {}), {self.edge: None})
        models['shape']['bias'] = 0.
        self.assertEqual(h.decisions(scene, models, 'unanimous', {}), {})
        with self.assertRaisesRegex(ValueError, 'family leak'):
            h.study([[self.row], [self.row]], [])

    def test_projection_conserves_local_and_never_claims_a_fact(self):
        original = deepcopy(self.out)
        scene = h.available(self.turns, self.out)
        edits = h.decisions(scene, {}, 'swap', {self.p: self.rival[2]})
        for replacement in (edits, {self.edge: None}):
            out = h.project(self.out, replacement)
            h.base.check_decisions(self.turns, out)
            self.assertNotIn('consumer_views', out)
            self.assertEqual(out['triples'][-1]['span'], [1, 0, 1])
            e, = out['events']
            self.assertEqual((e['status'], e['unresolved'], e['memory_eligible']), ('unknown', True, False))
        self.assertEqual(self.out, original)
        for bad in (self.edge[2], (0, 1, 4), (1, 0, 1)):
            with self.assertRaises(ValueError):
                h.project(self.out, {self.edge: bad})

    def test_protection_and_repeated_claims(self):
        for k in ('quoted', 'retracted', 'hypothetical', 'cancelled', 'memory_eligible'):
            out = deepcopy(self.out)
            out['events'][0][k] = True
            self.assertFalse(h.available(self.turns, out))
            with self.assertRaises(ValueError):
                h.project(out, {self.edge: None})
        self.out['argument_candidates'][0]['evidence'].append(h.transfer57._LOCATION)
        self.assertFalse(h.available(self.turns, self.out))
