"""Causal and authority boundaries of the optional peer projection."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import api, peer73 as peer

PAIR = frozenset(('甲', '乙'))


def turns(*phrases):
    return [dict(speaker='甲乙'[i % 2], text=s) for i, s in enumerate(phrases)]


def run(rows, **kw):
    return peer.analyze(rows, dyad=PAIR, **kw)['diagnostics']['changes']


class Peer(TestCase):
    def setUp(self):
        self.rows = turns('四组的周报你看过吗？', '扫了一眼。', '请把五万改成八万。')
        self.base = api.analyze_dialogue(self.rows, dict(peer._CONFIG))
        self.base.pop("consumer_views")  # Frozen snapshots reject deepcopy. Live analyze still receives them.

    def test_prefixes_and_ablations_use_original_evidence(self):
        full = run(self.rows)
        self.assertEqual([d['reason'] for d in full], ['topic', 'answer', 'addressee'])
        for n in (1, 2, 3):
            self.assertEqual(run(self.rows[:n]), full[:n])
        for d in full:
            view = peer.project(self.rows, self.base, dyad=PAIR, features=frozenset([d['reason']]))
            self.assertEqual(view['diagnostics']['changes'], [d])
            self.assertTrue(all(s[0] <= d['predicate'][0] for s in d['witnesses']))

    def test_binding_stops_at_outsider_does_not_reactivate(self):
        self.assertFalse(peer.analyze(self.rows)['diagnostics']['changes'])
        for pair in (frozenset(('甲', '丙')), frozenset(('乙', '丙'))):
            self.assertFalse(any(x['reason'] == 'addressee'
                                 for x in peer.project(self.rows, self.base, dyad=pair)['diagnostics']['changes']))
        extra = [dict(speaker='丙', text='嗯。')]
        after = self.rows + extra + self.rows
        self.assertEqual(run(after), run(self.rows))
        for n in (20, 50):
            self.assertFalse(run(extra + [dict(speaker='甲', text='嗯。')]*(n-4) + self.rows))
            self.assertEqual(run(self.rows + [dict(speaker='甲', text='嗯。')]*(n-4) + extra), run(self.rows))

    def test_rebinding_same_geometry_and_utf16(self):
        rows = turns('🪁四组的周报你看过吗？', '扫了一眼。', '请把五万改成八万。')
        expected = run(rows)
        self.assertEqual(expected[-1]['after'], (0, 7, 8))
        renamed = [dict(t, speaker={'甲': 'x', '乙': 'y'}[t['speaker']]) for t in rows]
        self.assertFalse(run(renamed))
        self.assertEqual(peer.analyze(renamed, dyad=frozenset(('x','y')))['diagnostics']['changes'], expected)

    def test_faults_cannot_trigger_repairs(self):
        for pair in (['甲','乙'], frozenset(('甲',)), frozenset(('甲',' '))):
            with self.assertRaises(ContractError):
                peer.project(self.rows, self.base, dyad=pair)
        for mutator in (lambda x: x['diagnostics']['errors'].update(joint='fault'),
                        lambda x: x['argument_candidates'].append(x['argument_candidates'][0]),
                        lambda x: x['argument_candidates'][0].update(confidence=float('nan')),
                        lambda x: x['triples'].pop(), lambda x: x['events'].append(x['events'][0])):
            base = deepcopy(self.base)
            mutator(base)
            with self.assertRaises(ContractError):
                peer.project(self.rows, base, dyad=PAIR)
        with self.assertRaises(ContractError):
            peer.project(self.rows, self.base, dyad=PAIR, features=frozenset(('fake',)))

    def test_no_state_promotion_or_reference_alias(self):
        before = deepcopy(self.base)
        with patch.object(api, 'analyze_dialogue', wraps=api.analyze_dialogue) as infer:
            live = peer.analyze(self.rows, dyad=PAIR)
            infer.assert_called_once()
        view = peer.project(self.rows, self.base, dyad=PAIR)
        self.assertEqual(live, view)
        self.assertNotIn('consumer_views', view)
        pool = {peer._edge(x): x for x in view['argument_candidates']}
        for i, e in enumerate(view['events']):
            self.assertEqual((e['unresolved'], e['status'], e['memory_eligible']), (True, 'unknown', False))
            self.assertEqual(e['provenance']['mode'], 'shadow')
            for k in ('source','source_span','factuality','quoted','negated','hypothetical'):
                self.assertEqual(e.get(k), before['events'][i].get(k))
        for a in view['triples']:
            support = pool[peer._edge(a)]
            self.assertGreater(support['confidence'], 0)
            self.assertTrue(support['evidence'])
        view['events'][0]['arguments'][0]['span'][0] = 99
        view['candidates'].clear()
        view['argument_candidates'][0]['evidence'].clear()
        self.assertEqual(self.base, before)

    def test_protected_sources_and_slots(self):
        for marker in ('cancelled', 'retracted', 'revision_provenance', 'quoted', 'hypothetical', 'negated'):
            for i in (0, 1):
                base = deepcopy(self.base)
                base['events'][i][marker] = True
                self.assertFalse(any(x['reason'] == 'addressee' for x in
                    peer.project(self.rows, base, dyad=PAIR)['diagnostics']['changes']))
        for e in self.base['events']:
            e['memory_eligible'] = True
        self.assertFalse(peer.project(self.rows, self.base, dyad=PAIR)['diagnostics']['changes'])

    def test_actor_support_and_full_pool_protection(self):
        self.assertEqual(run(turns('我洗了毛毯。', '晒了吗？'))[0]['after'], (0,0,1))
        self.assertEqual(run(turns('你拿了箱子？', '拿了。', '请放下。'))[0]['after'], (0,0,1))
        for suffix in ('换个话题。', '她说的。', '我来吧。'):
            self.assertFalse(run(turns('我洗了毛毯。', '晒了吗？'+suffix)))
        for a in self.base['argument_candidates']:
            if a['predicate'][0] == 2 and a['role'] == 'actor':
                a['evidence'].append(peer.transfer57._SLOT)
        result = peer.project(self.rows, self.base, dyad=PAIR)
        self.assertEqual(len(result['diagnostics']['changes']), 2)

    def test_stem_and_property_require_independent_witness(self):
        rows = turns('🌧袖口破了个口子。', '拿针线补一下呗。', '我补不好。')
        self.assertEqual(run(rows)[0]['after'], (0,2,4))
        rows = turns('楼长团了两箱苹果，分了我一箱。', '甜吗？', '特别甜。')
        x, = run(rows)
        self.assertEqual((x['reason'], x['after']), ('property', None))
        rows[1]['text'] = '嗯。'
        self.assertFalse(run(rows))
