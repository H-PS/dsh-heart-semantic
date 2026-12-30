"""Synthetic controls for the inherited target/source/antecedent comparison."""
from copy import deepcopy
from unittest import TestCase

from scripts import history51_support as h
from scripts.test_history48_probe import argument, candidate, context


class HeadTests(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='user', text='买红茶。'), dict(speaker='user', text='喝了吗？')]
        self.data = self.turns, [dict(candidate(i), kind='explicit') for i in range(2)], [], context(2)
        self.base = [argument(0), argument(0, 'actor', end=2)]
        self.options = list(h.prior.proposals(self.data, self.base))

    def test_one_source_record_not_one_per_span(self):
        original = deepcopy((self.data, self.base, self.options))
        self.assertEqual(len(self.options), 2)
        targets, sources = h.signals(self.data, self.base, self.options)
        self.assertEqual(len(targets), 2)
        self.assertEqual(list(sources), [((1, 0, 1), 0)])
        self.assertNotIn('turn:distance', targets[1, 0, 1])
        self.assertEqual(h.supervised(targets, sources, [])['source'], [])
        event = dict(predicate=[1, 0, 1], roles={'theme': [0, 1, 2]})
        # The turn is right even if the annotated boundary was unavailable.
        self.assertEqual(h.supervised(targets, sources, [event])['source'][0][1], 1)
        event['roles'] = {}
        self.assertEqual(h.supervised(targets, sources, [event])['source'][0][1], 0)
        self.assertEqual((self.data, self.base, self.options), original)

    def test_reject_nonhistorical_input(self):
        self.options[0][1]['span'][0] = 1
        with self.assertRaisesRegex(ValueError, 'window'):
            h.signals(self.data, self.base, self.options)

    def test_source_veto_does_not_silently_pick_runner_up(self):
        slot, item, vec = self.options[0]
        other = dict(item, span=[0, 1, 2])
        offers = [(slot, dict(item, span=[1, 1, 2]), dict(vec, top=1)), (slot, other, vec)]
        p = slot[0]
        scores = {p: .9, (p, 0): 1., (p, 1): .5}
        for mode in ('both', 'source', 'target'):
            result, = h.additions(offers, {'bias': 0, 'top': 9}, scores, mode)
            self.assertEqual(result['span'], [1, 1, 2])
            self.assertEqual(result['confidence'] > .5, mode == 'target')
            self.assertEqual('support:veto' in result['evidence'], mode != 'target')
        with self.assertRaises(ValueError):
            list(h.additions([], {}, {}, 'unknown'))


class GuardTests(TestCase):
    def test_conditional_weakening_and_reset(self):
        turns = [dict(speaker='user', text=text) for text in ('买红茶。', '喝红茶。')]
        p = [1, 0, 1]
        weak = dict(predicate=p, confidence=.53)
        item = dict(argument(1), evidence=['rank:role-v3', h.prior.MARK])
        original = h.link.select_links
        with h.guarded(True):
            h.link.select_links(weak, [item])
            result = h.joint._factuality(turns, p, context(2))
            self.assertEqual(result['factuality'], 'unknown')
            self.assertTrue(result['unresolved'])
            self.assertFalse(result['memory_eligible'])
            turns[1]['text'] = '喝吗？'
            self.assertEqual(h.joint._factuality(turns, p, context(2))['reason'], 'question')
            turns[1]['text'] = '喝红茶。'
            h.link.select_links(dict(weak, confidence=.9), [item])
            self.assertEqual(h.joint._factuality(turns, p, context(2))['factuality'], 'asserted')
        self.assertIs(original, h.link.select_links)

    def test_paired_detects_new_permissions_on_shared_predicate(self):
        row = dict(id='x', gold=dict(events=[]))
        out = dict(events=[dict(predicate=[0, 0, 1], factuality='asserted', memory_eligible=False)],
                   triples=[])
        changed = deepcopy(out)
        changed['events'][0]['memory_eligible'] = True
        with self.assertRaisesRegex(ValueError, 'eligibility'):
            h.paired([row], {'x': changed}, {'x': out})
