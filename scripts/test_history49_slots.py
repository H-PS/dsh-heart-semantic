"""Synthetic invariants for the NULL transfer head and end-to-end score audit."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import history49_slots as study
from scripts.test_history48_probe import argument, candidate, context


class NullHead(TestCase):
    def test_explicit_null_and_ties_are_not_accepted(self):
        self.assertEqual(study.posterior({'bias': 0}, []), [])
        self.assertEqual(study.posterior({'bias': 0}, [{}]), [.5])
        self.assertEqual(study.posterior({'bias': 1000}, [{}, {}]), [.5, .5])
        self.assertEqual(study.posterior({'bias': -1000}, [{}]), [0.])
        self.assertEqual(study.posterior({'bias': 0, 'x': 1000}, [{'x': 1}, {}]), [1., 0.])

    def test_common_subject_competition_and_prior(self):
        args = [argument(0, r) for r in ('actor', 'experiencer', 'theme')]
        self.assertEqual(study.slot(args[0]), study.slot(args[1]))
        self.assertNotEqual(study.slot(args[0]), study.slot(args[2]))
        base = [*args, argument(1, 'actor', origin=1, score=.9)]
        rows = [dict(text='问小余。', speaker='A'), dict(text='买红茶。', speaker='B')]
        data = rows, [candidate(0), candidate(1)], [], context(2)
        original = deepcopy(base)
        with patch.object(study.old, 'REFINE', return_value=base):
            options = list(study.proposals(data, base))
            self.assertEqual(len(options), 3)
            self.assertEqual([v['local_rival'] for k, _, v in options if k == study.slot(base[-1])],
                             [.9, .9])
            output = study.extend(*data, weights={'bias': 1000})
        self.assertEqual(base, original)
        self.assertEqual(output[:len(base)], base)
        self.assertEqual(len(output), len(base) + 2)
        self.assertEqual(sorted(i['confidence'] for i in output[len(base):]), [.5, 1.])

    def test_unsafe_and_multinode_proposals_never_override_veto(self):
        rows = [dict(text='问我。', speaker='A'), dict(text='买红茶。', speaker='B')]
        base = [argument(0, 'actor', end=2), argument(1, 'theme', end=2)]
        with patch.object(study.old, 'REFINE', return_value=base):
            for ctx in (context(2), dict(context(2), segments=[0, 1])):
                output = study.extend(rows, [candidate(0), candidate(1)], [], ctx, weights={'bias': 1000})
                self.assertEqual(output, base)

    def test_labels_never_reach_features_or_select_a_dev_candidate(self):
        turns = [dict(text='买红茶。', speaker='A'), dict(text='喝了吗？', speaker='B')]
        data = turns, [candidate(0), candidate(1)], [], context(2)
        row = dict(turns=turns, gold=dict(events=[]))
        with patch.object(study.old, 'scene', return_value=data), \
                patch.object(study.old, 'REFINE', return_value=[argument(0)]):
            negative = study.fit_rows([row])
            row['gold']['events'].append(dict(predicate=[1, 0, 1], roles=dict(theme=[0, 1, 3])))
            positive = study.fit_rows([row])
        self.assertEqual(negative['gold'], [])
        self.assertEqual(positive['gold'], positive['active'])
        self.assertEqual(negative['all'][0][:-1], positive['all'][0][:-1])
        self.assertEqual((negative['all'][0][2], positive['all'][0][2]), (0, 1))
