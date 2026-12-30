"""Localizer study controls. No secret examples, training, or label-based inference."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import research_origin55 as study
from scripts.test_history48_probe import context


def edge(p, role, s, score=.91):
    return dict(predicate=list(p), role=role, span=list(s), confidence=score, evidence=['rank:role-v3'])


def example(head='🧺', target='放', middle='', theme='梨'):
    n = len(head.encode('utf-16-le')) // 2
    text = head + '里' + middle + '有' + theme
    i = n + 1 + len(middle)
    p, q = [0, i, i+1], [1, 0, len(target)]
    turns = [dict(speaker='甲', text=text), dict(speaker='乙', text=target)]
    candidates = [dict(span=s, score=.8, evidence=[]) for s in (p, q)]
    roles = [edge(p, 'actor', (0, 0, n+1)), edge(p, 'theme', (0, i+1, i+2))]
    return turns, candidates, roles


class OriginStudy(TestCase):
    def test_utf16_source_and_ambiguity(self):
        turns, candidates, roles = example()
        self.assertEqual(study.heads(turns, candidates, roles),
                         {0: (((0, 0, 2), (0, 4, 5)), ((0, 3, 4), .91))})
        for head in ('我', '她', '胳膊', '朋友', '昨天', '   ', '他家'):
            self.assertFalse(study.heads(*example(head)))
        self.assertFalse(study.heads(*example(middle='，')))
        turns, candidates, roles = example(theme='黄梨')
        roles.append(edge([0, 3, 4], 'theme', [0, 4, 6]))
        self.assertFalse(study.heads(turns, candidates, roles))

    def test_weakest_source_is_replaced_in_original_ablation(self):
        turns, candidates, roles = example()
        pairs = study.heads(turns, candidates, roles)
        fake = [((.9, 1, .8), 'theme', (0, i, i+1)) for i in range(study.old.PER_TURN)]
        supplied = lambda *args: {0: fake.copy()}
        current = study.reserve(candidates, roles, 'all', pairs=pairs, source_fn=supplied)[0]
        self.assertEqual(current[:-1], fake[:-1])
        self.assertEqual(current[-1][1:], ('location', (0, 0, 2)))
        self.assertNotIn(fake[-1], current)

    def test_guarded_eligibility_includes_roles(self):
        event = dict(predicate=[1, 0, 1], arguments=[], source='speaker', status='asserted',
                     factuality='asserted', unresolved=False, memory_eligible=True)
        out = dict(events=[event], argument_candidates=[], triples=[])
        change = deepcopy(out)
        change['events'][0]['arguments'].append(dict(role='location', span=[0, 0, 2]))
        with self.assertRaisesRegex(ValueError, 'changed memory'):
            study.recount([dict(id='a', gold=dict(events=[]))], {'a': change}, {'a': out})

    def test_confidence_requires_shared_theme_and_valency(self):
        def location(target='放', match=True, arm='valency', ctx=None):
            turns, candidates, roles = example(target=target)
            if match:
                roles.append(edge([1, 0, 1], 'theme', [0, 4, 5]))
            with patch.object(study.old, 'REFINE', return_value=roles):
                items = study.strategy(turns, candidates, [], ctx or context(2), arm=arm,
                                       weights={'bias': -1})
            return [i['confidence'] for i in items if study.SOURCE in i['evidence']]

        self.assertEqual(location(), [.91])
        self.assertEqual(location(arm='reserve'), [0.])
        self.assertEqual(location(target='买'), [0.])
        self.assertEqual(location(match=False), [0.])
        self.assertEqual(location(ctx=dict(context(2), segments=[0, 1])), [])
        self.assertEqual(location(ctx=dict(context(2), revisions=[dict(predicate=[0, 3, 4])])), [])
