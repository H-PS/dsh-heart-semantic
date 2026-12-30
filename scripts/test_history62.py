"""Boundary tests for the isolated train/dev frame scorer."""
from copy import deepcopy
from unittest import TestCase

from scripts import history62 as h


class FrameProbe(TestCase):
    def setUp(self):
        self.turns = [dict(text='🌧花盆裂了', speaker='A'), dict(text='我去修好吧', speaker='A')]
        self.p = (1, 2, 4)
        self.link = dict(predicate=list(self.p), role='theme', span=[0, 2, 4], confidence=.8)
        local = dict(self.link, role='actor', span=[1, 0, 1])
        predicate = dict(predicate=list(self.p), evidence=[], confidence=.6, kind='explicit')
        self.event = dict(**predicate, arguments=[local, self.link], source='speaker', quoted=False,
                          hypothetical=False, negated=False, status='asserted', factuality='asserted',
                          unresolved=False, memory_eligible=False)
        self.out = dict(candidates=[predicate], argument_candidates=[local, self.link],
                        triples=[local, self.link], events=[self.event])

    def test_prune_keeps_local_and_never_adds_a_claim(self):
        before = deepcopy(self.out)
        scene = h.extract(self.turns, self.out)
        revised = h.project(self.out, scene, {self.p: (.2, .3)}, 'prune')
        self.assertEqual([a['role'] for a in revised['triples']], ['actor'])
        e, = revised['events']
        self.assertEqual((e['status'], e['factuality'], e['memory_eligible']), ('unknown', 'unknown', False))
        self.assertEqual(self.out, before)
        for scores in ((.2, .5), (.6, .3)):
            self.assertEqual(h.project(self.out, scene, {self.p: scores}, 'prune')['events'], [self.event])

    def test_protected_frames_are_immutable(self):
        for k in ('memory_eligible', 'retracted', 'cancelled', 'quoted', 'hypothetical'):
            out = deepcopy(self.out)
            out['events'][0][k] = True
            scene = h.extract(self.turns, out)
            self.assertTrue(scene[self.p]['protected'])
            self.assertEqual(h.project(out, scene, {self.p: (0., 0.)}, 'agree')['events'], out['events'])

    def test_recovered_claims_are_unresolved_and_at_most_one_per_turn(self):
        out = dict(self.out, events=[], triples=[])
        q = (1, 1, 2)
        out['candidates'] = out['candidates'] + [dict(out['candidates'][0], predicate=list(q))]
        out['argument_candidates'] = out['argument_candidates'] + [dict(self.link, predicate=list(q))]
        scene = h.extract(self.turns, out)
        self.assertFalse(any(f['protected'] for f in scene.values()))
        result = h.project(out, scene, {self.p: (.9, .8), q: (.6, .6)}, 'rescue')
        e, = result['events']
        self.assertEqual(tuple(e['predicate']), self.p)
        self.assertTrue(e['unresolved'])
        self.assertFalse(e['memory_eligible'])
        self.assertEqual(e['source'], 'unknown')
        self.assertNotIn('consumer_views', result)

    def test_losing_options_are_checked_before_selection(self):
        for bad in (self.link, dict(self.link, span=[0, 1, 3]), dict(self.link, predicate=[0, 4, 5]),
                    dict(self.link, span=[0, 2, 3], confidence=float('nan')),
                    dict(self.link, span=[0, 2, 3], confidence=True)):
            with self.assertRaises(ValueError):
                h.extract(self.turns, dict(self.out, argument_candidates=self.out['argument_candidates'] + [bad]))
        with self.assertRaises(ValueError):
            h.extract(self.turns, dict(self.out, candidates=self.out['candidates'] * 2))
        with self.assertRaises(ValueError):
            h.extract(self.turns, dict(self.out, argument_candidates=[self.link]))

    def test_votes_must_be_complete_and_finite(self):
        scene = h.extract(self.turns, self.out)
        for v in ({}, {self.p: (True, .6)}, {self.p: (.2, float('nan'))}, {self.p: (1.1, .5)}):
            with self.assertRaises(ValueError):
                h.project(self.out, scene, v, 'base')
