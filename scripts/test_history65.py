"""Projection controls for synthetic dyads. No private data or live actions."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase

from scripts import history65 as m


DYAD = frozenset(('甲', '乙'))


def event(predicate, **slots):
    args = [dict(predicate=list(predicate), role=role, span=list(span), confidence=.8, evidence=[])
            for role, span in slots.items()]
    return dict(predicate=list(predicate), arguments=args, memory_eligible=False, status='possible',
                factuality='possible', source='speaker', hypothetical=False, quoted=False,
                negated=False, unresolved=False)


def frames(*items):
    args = [a for e in items for a in e['arguments']]
    return dict(events=list(items), triples=args, argument_candidates=args[:],
                candidates=[dict(predicate=e['predicate'], confidence=.8, evidence=[]) for e in items])


class Projection(TestCase):
    def setUp(self):
        self.turns = [dict(speaker='甲', text='🍃我洗了毛毯。'), dict(speaker='乙', text='晒了吗？')]
        self.p = (1, 0, 1)
        self.out = frames(event((0, 3, 4), actor=(0, 2, 3), theme=(0, 5, 7)),
                          event(self.p, theme=(0, 5, 7)))
        self.edge = self.p, 'actor', (0, 2, 3)

    def options(self):
        return m.proposals(self.turns, self.out, dyad=DYAD)

    def test_dyad_required_and_no_cross_group_recovery(self):
        for dyad in (None, frozenset(('甲', '丙'))):
            self.assertFalse(m.proposals(self.turns, self.out, dyad=dyad))
        for dyad in (frozenset(('甲', ' ')), ['甲', '乙'], frozenset(('甲',))):
            with self.assertRaises(ValueError):
                m.proposals(self.turns, self.out, dyad=dyad)
        self.turns.append(dict(speaker='丙', text='嗯'))
        self.assertFalse(self.options())
        self.turns[1]['speaker'] = self.turns[2]['speaker'] = '甲'
        self.assertFalse(self.options())

    def test_support_and_question_form_are_different_controls(self):
        self.turns[1]['text'] = '干吗？'
        self.assertEqual(m.decide(self.options(), 'supported'), {self.edge})
        self.assertFalse(m.decide(self.options(), 'aspect'))
        self.turns[1]['text'] = '晒了？收了。'
        self.assertEqual(m.decide(self.options(), 'aspect'), {self.edge})
        self.turns[1]['text'] = '晒了。收了？'
        self.assertFalse(m.decide(self.options(), 'directed'))

    def test_new_actor_retains_utf16_and_no_authority(self):
        original = deepcopy(self.out)
        offers = self.options()
        chosen = m.decide(offers, 'fusion')
        self.assertEqual(chosen, {self.edge})
        self.assertEqual(m.base.surface(self.turns, self.edge[2]), '我')
        view = m.project(self.out, offers, chosen)
        m.base.check_decisions(self.turns, view)
        self.assertNotIn('consumer_views', view)
        e = view['events'][-1]
        self.assertEqual((e['unresolved'], e['status'], e['factuality'], e['memory_eligible']),
                         (True, 'unknown', 'possible', False))
        self.assertEqual(self.out, original)
        self.assertFalse(m.decide(offers, 'base'))
        self.assertFalse(m.decide(offers, 'swap'))

    def test_no_unsafe_source_target_or_topic_switch(self):
        for i in (0, 1):
            for k in ('quoted', 'hypothetical', 'retracted', 'cancelled'):
                e = self.out['events'][i]
                e[k] = True
                self.assertFalse(self.options())
                e[k] = False
        for text in ('晒了吗？我来帮忙。', '晒了吗？他说的。', '晒了吗？换个话题。', '晒了吗？“看吧”'):
            self.turns[1]['text'] = text
            self.assertFalse(self.options(), text)
        self.turns[1]['text'] = '晒了吗？'
        self.out['events'][-1]['memory_eligible'] = True
        self.assertFalse(self.options())

    def test_repeated_you_requires_prior_adoption_and_original_actor(self):
        self.turns = [dict(speaker='甲', text='你拿了箱子？'), dict(speaker='乙', text='拿了。'),
                      dict(speaker='甲', text='请放下。')]
        first = event((0, 1, 2), actor=(0, 0, 1))
        middle = event((1, 0, 1), actor=(0, 0, 1))
        last = event((2, 1, 3))
        self.out = frames(first, middle, last)
        self.assertEqual(m.decide(self.options(), 'fusion'), {((2, 1, 3), 'actor', (0, 0, 1))})
        for miss in (first, middle):
            self.out = frames(*(e for e in (first, middle, last) if e is not miss))
            self.assertFalse(self.options())
            self.out = frames(first, middle, last)
            miss['negated'] = True
            self.assertFalse(self.options())
            miss['negated'] = False

    def test_ties_and_overlapping_subject_and_object_go_to_null(self):
        good, = self.options()
        other = replace(good, edge=(self.p, 'actor', (0, 4, 5)))
        self.assertFalse(m.decide((good, other), 'fusion'))
        self.assertFalse(m.decide((good, replace(good, edge=(self.p, 'theme', self.edge[2]))), 'fusion'))
        with self.assertRaises(ValueError):
            m.decide((replace(good, edge=(self.p, 'actor', self.p)),), 'fusion')
        with self.assertRaises(ValueError):
            m.project(self.out, [good], {other.edge})

    def test_full_pool_evicts_weak_unprotected_history_only(self):
        pool = self.out['argument_candidates']
        for span in ((0, 3, 4), (0, 4, 5), (0, 5, 6), (1, 1, 2)):
            pool.append(dict(predicate=list(self.p), span=list(span), role='actor', confidence=.2,
                             evidence=[m.transfer57._SLOT]))
        pool[-1]['evidence'] = []  # local span
        self.assertFalse(self.options())
        pool[-2]['evidence'] = []
        pool[-2]['confidence'] = .5
        self.assertFalse(self.options())
        pool[-2]['confidence'] = .4
        option, = self.options()
        self.assertFalse(m.decide([option], 'supported'))
        self.assertEqual(m.decide([option], 'reserve'), {self.edge})
        view = m.project(self.out, [option], {self.edge})
        self.assertNotIn(pool[-2], view['argument_candidates'])
        self.assertEqual(len(view['argument_candidates']), len(pool))
        with self.assertRaisesRegex(ValueError, 'eviction'):
            m.project(self.out, [replace(option, displaced=m.base.key(pool[-1]))], {self.edge})
        pool.append(dict(pool[-1], span=[0, 2, 3]))
        with self.assertRaisesRegex(ValueError, 'oversize'):
            self.options()

    def test_no_fill_inside_another_argument(self):
        self.out = frames(*self.out['events'], event((1, 2, 3), theme=(1, 0, 2)))
        self.assertTrue(m.decide(self.options(), 'combined'))
        self.assertFalse(m.decide(self.options(), 'guarded'))

    def test_pivot_preserves_addressee(self):
        self.turns[1]['text'] = '让搬。'
        self.out = frames(self.out['events'][0], event((1, 0, 1), recipient=(1, 1, 2)), event((1, 1, 2)))
        offers = m.proposals(self.turns, self.out)
        self.assertEqual(m.decide(offers, 'pivot'), {((1, 1, 2), 'theme', (0, 5, 7))})

    def test_50_turns_no_distant_witness_and_bounded_siblings(self):
        self.turns.extend(dict(speaker='甲' if i % 2 == 0 else '乙', text='晒了吗？') for i in range(2, 50))
        self.out = frames(*self.out['events'], event((49, 0, 1), theme=(0, 5, 7)))
        with self.assertRaisesRegex(ValueError, 'invalid argument'):
            self.options()
        self.out = frames(*self.out['events'][:2], event((49, 0, 1)))
        self.assertEqual(m.decide(self.options(), 'fusion'), {self.edge})
        self.turns[1]['text'] += '好' * m.MAX_EVENTS
        self.out = frames(*self.out['events'], *(event((1, i, i+1)) for i in range(4, 4+m.MAX_EVENTS)))
        self.assertFalse(self.options())
