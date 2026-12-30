"""Synthetic contracts for isolated boundary and historical role competition."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from scripts import history69 as m
from scripts.research58 import analyze_dialogue


class BoundaryProbe(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='A', text='🐟风筝呢？'), dict(speaker='B', text='我昨天收起了。')]
        self.p = (1, 3, 5)
        self.q = (1, 3, 4)
        self.subject = self.link('actor', (1, 0, 1))
        self.time = self.link('time', (1, 1, 3))
        self.theme = self.link('theme', (0, 2, 4))
        self.pred = dict(predicate=list(self.p), confidence=.25, kind='explicit',
                         evidence=[m.consensus.ALT, 'fusion:surface'])
        self.pool = [self.subject, self.time, self.theme]
        self.out = dict(candidates=[self.pred], argument_candidates=self.pool, triples=[], events=[],
                        diagnostics=dict(rejected_predicates=[dict(predicate=list(self.p),
                            confidence=.426, reason='below_joint_threshold')]))

    def link(self, role, span):
        return dict(predicate=list(self.p), role=role, span=list(span), confidence=.8,
                    evidence=['rank:role-v3'])

    def incumbent(self, **kwargs):
        pred = dict(self.pred, predicate=list(self.q), confidence=.9, evidence=[])
        arg = dict(self.theme, predicate=list(self.q))
        active = dict(**pred, arguments=[arg], memory_eligible=False, status='unknown',
                      factuality='possible', unresolved=True, source='speaker', negated=False,
                      hypothetical=False, quoted=False)
        active.update(kwargs)
        self.out['events'] = [active]
        self.out['triples'] = [arg]
        self.pool.append(arg)
        self.out['candidates'].append(pred)

    def scene(self):
        return m.describe(self.turns, self.out)

    def disputed(self):
        """Two boundaries select the same historical offset in competing roles."""
        self.incumbent()
        local = dict(self.link('actor', (1, 4, 5)), predicate=list(self.q))
        self.pool.append(local)
        self.out['events'][0]['arguments'].append(local)
        self.out['triples'].append(local)
        # The actor slot in the longer proposal must be free of local evidence.
        self.pool.remove(self.subject)
        self.pool.append(self.link('actor', self.theme['span']))
        self.theme['confidence'] = .7
        self.out['diagnostics']['rejected_predicates'][0]['confidence'] = .406
        return self.scene()

    def test_retention_requires_whole_absorption_and_viable_alternative(self):
        scene = self.disputed()
        original = deepcopy(self.out)
        votes = dict.fromkeys(scene, 0.)
        scores = dict(joint=votes, masked=votes)
        recovered = m.compare(self.out, self.out, scene, scores, 'absorbed')
        only = m.compare(self.out, self.out, scene, scores, 'boundary_only')
        for view, role in [(recovered, 'theme'), (only, 'actor')]:
            m.base.check_decisions(self.turns, view)
            event, = view['events']
            self.assertEqual(tuple(event['predicate']), self.p)
            self.assertTrue(event['unresolved'] and not event['memory_eligible'])
            self.assertIn(dict(role=role, span=[0, 2, 4]), event['arguments'])
        self.assertEqual(self.out, original)
        wide = dict(scene)
        wide[self.q] = replace(scene[self.q], chosen=(('actor', (1, 4, 6)), *scene[self.q].past))
        self.assertFalse(m.retained(wide, self.out, absorbed=True))
        self.assertIn(self.p, m.retained(wide, self.out, absorbed=False))
        self.theme['confidence'] = .5
        self.assertFalse(m.retained(scene, self.out, absorbed=True))

    def test_retention_cannot_overwrite_local_or_revised_slots(self):
        scene = self.disputed()
        competing = dict(scene)
        competing[self.p] = replace(scene[self.p], chosen=scene[self.p].chosen + (('theme', (1, 0, 1)),))
        self.assertFalse(m.retained(competing, self.out, absorbed=True))
        # A prior branch changed the very edge used as the boundary witness.
        prior = deepcopy(self.out)
        del prior['events'][0]['arguments'][0]
        del prior['triples'][0]
        votes = dict.fromkeys(scene, 0.)
        view = m.compare(self.out, prior, scene, dict(joint=votes, masked=votes), 'composed')
        self.assertEqual(view['events'], prior['events'])
        with self.assertRaisesRegex(ValueError, 'stale'):
            m.project(prior, scene, [self.p])

    def test_replacement_rejects_overlapping_arguments_and_shared_slots(self):
        scene = self.scene()
        for span in ((1, 2, 4), (1, 4, 5), (1, 5, 6)):
            item = self.link('experiencer', span)
            self.pool.append(item)
            f = scene[self.p]
            bad = replace(f, chosen=f.chosen + (('experiencer', span),))
            with self.assertRaisesRegex(ValueError, 'conflict'):
                m.project(self.out, {self.p: bad}, [self.p])
            self.pool.remove(item)

    def test_replayed_gate_history_and_readonly_projection(self):
        original = deepcopy(self.out)
        scene = self.scene()
        f = scene[self.p]
        self.assertEqual((f.gate, f.zone, f.alternative), ('both', 'vacant', True))
        self.assertTrue(f.subject and f.adjacent and f.marked)
        self.assertFalse({'seed', 'origin:fusion:surface'} & f.x.keys())
        self.assertEqual(f.past, {('theme', (0, 2, 4))})
        self.assertEqual(m.choose(scene, {self.p: -2.}, 'anchored'), [self.p])
        view = m.project(self.out, scene, [self.p])
        m.base.check_decisions(self.turns, view)
        self.assertNotIn('consumer_views', view)
        e, = view['events']
        self.assertEqual((e['source'], e['status'], e['factuality'], e['memory_eligible'], e['unresolved']),
                         ('unknown', 'unknown', 'unknown', False, True))
        self.assertEqual(self.out, original)

    def test_disagreement_checks_both_winners_not_just_positive_sign(self):
        self.incumbent()
        scene = self.scene()
        scores = {self.p: 3., self.q: 2.}
        self.assertEqual(m.choose(scene, scores, 'agreement', scores), [self.p])
        for other in ({self.p: 1., self.q: 2.}, {self.p: 3., self.q: 3.}):
            self.assertFalse(m.choose(scene, scores, 'agreement', other))
        losing = {self.p: -1., self.q: -2.}
        self.assertEqual(m.choose(scene, losing, 'pair'), [self.p])
        self.assertFalse(m.choose(scene, losing, 'pair_null'))
        self.assertFalse(m.choose(scene, losing, 'masked', losing))

    def test_distinct_equal_challengers_and_ties_abstain(self):
        f = self.scene()[self.p]
        scene = {self.p: f, self.q: replace(f, predicate=self.q)}
        equal = {self.p: 1., self.q: 1.}
        self.assertFalse(m.choose(scene, equal, 'vacant'))
        self.assertFalse(m.choose(scene, equal, 'paired'))
        self.assertFalse(m.choose(scene, equal, 'agreement', {self.p: 1., self.q: 0.}))
        self.assertEqual(m.choose(scene, {self.p: 1., self.q: 2.}, 'paired'), [self.q])
        with self.assertRaisesRegex(ValueError, 'replacement'):
            m.project(self.out, scene, [self.p, self.q])

    def test_switch_and_protected_incumbents_never_displaced(self):
        self.turns[0]['text'] += '换个话题。'
        self.assertTrue(self.scene()[self.p].protected)
        self.turns[0]['text'] = '🐟风筝呢？'
        self.incumbent()
        before = self.scene()
        e, = self.out['events']
        for key in ('memory_eligible', 'quoted', 'hypothetical', 'negated', 'unresolved', 'cancelled'):
            old = e.copy()
            e[key] = key != 'unresolved'
            self.assertTrue(self.scene()[self.p].protected, key)
            with self.assertRaisesRegex(ValueError, 'protected'):
                m.project(self.out, before, [self.p])
            e.clear()
            e.update(old)

    def test_trace_and_pool_corruption(self):
        trace = self.out['diagnostics']['rejected_predicates']
        item = trace.pop()
        with self.assertRaisesRegex(ValueError, 'trace'):
            self.scene()
        trace.append(dict(item, confidence=.44))
        with self.assertRaisesRegex(ValueError, 'replay'):
            self.scene()
        trace[0] = item
        self.theme['span'] = [0, 1, 4]
        with self.assertRaises(ValueError):
            self.scene()

    def test_stale_or_unoffered_role_and_missing_margin(self):
        scene = self.scene()
        for scores in ({}, {self.p: float('nan')}, {self.p: True}):
            with self.assertRaises(ValueError):
                m.choose(scene, scores, 'paired')
            with self.assertRaises(ValueError):
                m.choose(scene, {self.p: 1.}, 'agreement', scores)
        with self.assertRaises(ValueError):
            m.choose(scene, {self.p: .5}, 'unknown')
        with self.assertRaisesRegex(ValueError, 'replacement'):
            m.project(self.out, {self.p: replace(scene[self.p], past=frozenset())}, [self.p])
        self.pool.remove(self.theme)
        with self.assertRaisesRegex(ValueError, 'unoffered'):
            m.project(self.out, scene, [self.p])

    def test_no_data_dependent_weights_or_link_features_in_mask(self):
        self.incumbent()
        scene = self.scene()
        train = [dict(gold=dict(events=[dict(predicate=list(self.p))]))]
        full, report = m.fit(train, [scene])
        masked, _ = m.fit(train, [scene], mask_links=True)
        self.assertEqual(report['pairs'], {'positive_null': 1, 'overlapping': 1, 'null_negative': 1})
        self.assertIn('before_theme', full)
        self.assertFalse(any(k.startswith(('before_', 'local_')) or k in ('adjacent', 'gapless_marked')
                             for k in masked))
        self.assertGreater(m.margins(scene, full)[self.p], m.margins(scene, full)[self.q])
        with self.assertRaisesRegex(ValueError, 'only train/dev'):
            m.study([], 'other', {})


class PlaceProbe(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='A', text='🐠杯子里怎么有白糖？'),
                      dict(speaker='B', text='厨师加的，我没放。')]
        self.out = analyze_dialogue(self.turns, m.BASE.copy())
        self.out.pop('consumer_views')
        self.scene = m.describe(self.turns, self.out)
        self.p = (1, 2, 3)
        self.q = (1, 7, 8)
        self.place = (0, 2, 4)

    def aligned(self, arm='aligned', prior=None):
        return m.align_places(self.out, prior or self.out, self.scene, [self.p], arm)

    def test_stale_source_or_peer_cannot_license_original_location(self):
        self.assertIn(self.p, self.aligned())
        for i in (0, 1):
            for k in ('cancelled', 'retracted', 'quoted', 'hypothetical', 'negated'):
                prior = deepcopy(self.out)
                prior['events'][i][k] = not prior['events'][i].get(k)
                self.assertFalse(self.aligned(prior=prior), (i, k))
            prior = deepcopy(self.out)
            prior['events'].pop(i)
            self.assertFalse(self.aligned(prior=prior))
            prior = deepcopy(self.out)
            prior['events'][i]['arguments'].pop()
            self.assertFalse(self.aligned(prior=prior))
        for pred in (self.p, self.q):
            prior = deepcopy(self.out)
            place = next(a for a in prior['argument_candidates']
                         if m.base.key(a) == (pred, 'location', self.place))
            place['evidence'] = []
            self.assertFalse(self.aligned(prior=prior))

    def test_negated_peer_only_supports_a_hypothesis_never_a_claim(self):
        self.assertFalse(self.aligned('positive_peer'))
        self.assertIn(self.p, self.aligned('place_only'))
        before = deepcopy(self.out)
        votes = dict.fromkeys(self.scene, 0.)
        view = m.compare(self.out, self.out, self.scene, dict(joint=votes, masked=votes), 'aligned')
        m.base.check_decisions(self.turns, view)
        self.assertEqual(self.out, before)
        event = next(e for e in view['events'] if tuple(e['predicate']) == self.p)
        self.assertEqual(m.history65.roles(event)['location'], self.place)
        self.assertEqual(m.base.surface(self.turns, self.place), '杯子')
        self.assertEqual((event['source'], event['status'], event['factuality'],
                          event['memory_eligible'], event['unresolved']),
                         ('unknown', 'unknown', 'unknown', False, True))
        self.assertNotIn('negated', event)
        self.assertIn(self.out['events'][1], view['events'])
        self.assertEqual(view['argument_candidates'], before['argument_candidates'])

    def test_missing_markers_off_origin_and_disputed_locations_abstain(self):
        proof = next(a for a in self.out['argument_candidates']
                     if m.base.key(a) == (self.q, 'location', self.place))
        saved = deepcopy(proof)
        proof['confidence'] = .5
        self.assertFalse(self.aligned())
        proof.update(saved)
        proof['evidence'] = []
        self.assertFalse(self.aligned())
        proof.update(saved)
        proposal = next(a for a in self.out['argument_candidates']
                        if m.base.key(a) == (self.p, 'location', self.place))
        self.out['argument_candidates'].append(dict(proposal, span=[0, 3, 4]))
        self.assertFalse(self.aligned())
        self.out['argument_candidates'].pop()
        proposal['span'] = [0, 3, 4]
        self.assertFalse(self.aligned('place_only'))
        proposal['span'] = list(self.place)
        self.out['events'][0]['negated'] = True
        self.assertFalse(self.aligned('place_only'))
        with self.assertRaisesRegex(ValueError, 'alignment'):
            self.aligned('invalid')
