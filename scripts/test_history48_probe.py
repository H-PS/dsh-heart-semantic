"""Test the study's transfer and safety constraints independently of the dev labels."""
from unittest import TestCase
from unittest.mock import patch

from scripts import history48_probe as study


def candidate(i, active=True):
    return dict(span=[i, 0, 1], score=.8, evidence=[] if active else ['fusion:alternative'])


def argument(i, role='theme', *, start=1, end=3, origin=0, score=.8):
    return dict(predicate=[i, 0, 1], role=role, span=[origin, start, end], confidence=score, evidence=[])


def context(n):
    return dict(events=[], revisions=[], segments=[0] * n)


class Transfer(TestCase):
    def test_source_selection_and_budget(self):
        candidates = [candidate(0, False), candidate(1)]
        original = argument(0)
        historical = argument(1, 'actor', end=2)
        self.assertEqual(study.sources(candidates, [original, historical], 'active'), {})
        self.assertEqual(study.sources(candidates, [original, historical], 'all'),
                         {0: [((.8, 0, .8), 'theme', (0, 1, 3))]})
        many = [argument(0, start=i, end=i+1, score=i / 10) for i in range(10)]
        values = study.sources(candidates, many, 'all')[0]
        self.assertEqual(len(values), 8)
        self.assertEqual(values[-1][0][0], .2)
        with self.assertRaises(ValueError):
            study.sources(candidates, many, 'other')

    def test_no_revisions_quotes_cross_person_first_person_or_relay(self):
        candidates = [candidate(i) for i in range(6)]
        turns = [dict(text='喝红茶。', speaker='A')] * 6

        def proposed(rows=turns, ctx=None, base=None):
            return [study.key(item) for item, _, _ in study.propose(
                rows, candidates, [], ctx or context(6), base or [argument(0)], 'all')]

        self.assertEqual([p[0] for p, _, _ in proposed()], [1, 2, 3, 4])
        self.assertEqual(proposed(base=[argument(1)]), [])
        self.assertEqual(proposed(ctx=dict(context(6), revisions=[candidate(0) | dict(predicate=[0, 0, 1])])), [])
        self.assertEqual(proposed(ctx=dict(context(6), segments=[0, 1, 1, 1, 1, 1])), [])
        self.assertEqual(proposed([dict(text='喝红茶。听说。', speaker='A'), *turns[1:]]), [])
        self.assertEqual(proposed([dict(text='问我。', speaker='B'), *turns[1:]],
                                  base=[argument(0, 'actor', end=2)]), [])

    def test_transfer_does_not_replace_existing_slots(self):
        turns = [dict(text='喝红茶。', speaker='A'), dict(text='买咖啡。', speaker='A')]
        candidates = [candidate(0), candidate(1)]
        base = [argument(0), argument(1, origin=1)]
        args = (turns, candidates, [], context(2))
        with patch.object(study, 'REFINE', return_value=base):
            out = study.extend(*args, mode='all', weights=None, budget=1)
            self.assertEqual(out[:-1], base)
            self.assertEqual(out[-1]['confidence'], .4)
            self.assertIn(study.MARKER, out[-1]['evidence'])
            self.assertEqual(study.key(out[-1]), study.key(argument(1)))
            for budget in (0, True, 5):
                with self.assertRaises(ValueError):
                    study.extend(*args, mode='all', weights=None, budget=budget)
        full = base + [argument(1, origin=1, start=i, end=i+1) for i in (1, 2, 3)]
        with patch.object(study, 'REFINE', return_value=full):
            self.assertEqual(study.extend(*args, mode='all', weights=None, budget=1), full)

    def test_public_route_is_actually_enabled(self):
        rows = [dict(id='a', turns=[dict(speaker='A', text='我订了咖啡。')])]
        result, _ = study.run(rows, study.REFINE)
        self.assertEqual(result['a']['diagnostics']['segment_consensus']['status'], 'RUN')
        original = study.analyze_dialogue(rows[0]['turns'], study.audit.CONFIG)
        with patch.object(study, 'analyze_dialogue', return_value=original):
            with self.assertRaisesRegex(ValueError, 'route'):
                study.run(rows, study.REFINE)
