"""Selection experiments must preserve the frozen evidence geometry."""
import unittest
from unittest.mock import patch

from scripts import history53_reselect as study
from scripts.test_history48_probe import argument, candidate


def describe(item, group, selected):
    return {}, {'rank': item['confidence']}


class ReselectTests(unittest.TestCase):
    def test_training_data_and_reference_are_checked_before_fitting(self):
        with patch.object(study.prior, 'fit_rows', side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, 'training data'):
                study.train([])
            with patch.object(study, 'SHA', 'wrong'), self.assertRaisesRegex(ValueError, 'reference'):
                study.train([])

    def test_null_tie_and_disagreement_keep_a_conservative_vote(self):
        first = argument(1, score=.7)
        other = argument(1, score=.9, start=3, end=4)
        group = [(x, describe(x, [], [])) for x in (first, other)]
        self.assertIsNone(study.vote({'bias': 1}, group, 1))
        self.assertIsNone(study.vote({'bias': 0}, group[:1], 1))
        models = {'conditional': {'rank': 2, 'bias': 2}, 'all': {'rank': -2, 'bias': 2}}
        self.assertIs(study.choose('agree', models, group, first), first)
        self.assertIs(study.choose('fill', models, group, first), first)
        self.assertEqual(study.choose('keep', models, group, first)['span'], other['span'])
        with self.assertRaises(ValueError):
            study.run([], models, 'unregistered')

    def test_overlapping_winners_and_shared_subject_slot(self):
        models = {'conditional': {'bias': 1}}
        options = [argument(1, 'theme'), argument(1, 'actor', start=2)]
        self.assertEqual(study.revise([], options, describe, 'fill', models), [])
        expressed = argument(1, 'experiencer', origin=1)
        self.assertEqual(study.revise([expressed], [options[1], expressed], describe, 'fill', models),
                         [expressed])
        self.assertEqual(study.revise([options[0]], options, describe, 'fill', models), [options[0]])

    def test_utf16_overlap_horizon_and_feature_isolation(self):
        turns = [dict(speaker='unseen-1', text='买🫖杯。'), dict(speaker='unseen-2', text='收了吗？')]
        candidates = [dict(candidate(i), kind='explicit') for i in range(2)]
        short, long = argument(1), argument(1, end=4)
        features = study.index(turns, candidates, [short, long, argument(0)])
        _, vector = features(short, [short, long], [])
        self.assertEqual((vector['width'], vector['shorter'], vector['same'], vector['mention']), (1, 1, 0, .8))
        self.assertNotIn('unseen', str(vector))
        self.assertNotIn('🫖', str(vector))
        with self.assertRaisesRegex(ValueError, 'window'):
            features(argument(0, origin=1), [], [])
