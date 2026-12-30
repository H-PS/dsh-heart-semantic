"""The SELECT46 voting rule must preserve the original predicate lattice."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.predicate import api, consensus as c


def item(start, end, active=True):
    return dict(span=[0, start, end], score=.84, kind='explicit',
                evidence=['seed'] if active else ['seed', c.ALT])


def vote(text, pool, first, second):
    turns = [dict(text=text, speaker='a')]
    return c.vote(turns, pool, deepcopy(pool), [dict(weights=w) for w in (first, second)])


class SegmentVoting(TestCase):
    def test_keep_empty_clause_and_single_abstention(self):
        pool = [item(0, 1), item(1, 2), item(3, 4, False)]
        drop = {'count': 1., 'first_char:跑': -3.}
        for pair in [(drop, {}), ({}, drop), (drop, {'count': 1.})]:
            self.assertEqual(vote('走跑，去', pool, *pair), pool)

    def test_true_subset_requires_both_positive_paths_and_keeps_their_union(self):
        pool = [item(i, i + 1) for i in range(3)]
        original = deepcopy(pool)
        result = vote('吃喝坐', pool, {'first_char:吃': 1.}, {'first_char:喝': 1.})
        self.assertEqual(pool, original)
        self.assertEqual(result[:2], original[:2])
        self.assertEqual(result[2], dict(pool[2], evidence=['seed', c.ALT, c.DROP], score=.45))
        self.assertEqual(c.diagnostics(result)['demoted'], 1)

    def test_mixed_script_crossing_and_supplementary_plane(self):
        # 'A买' lies outside both Han lattices. It must block '买' but not '𠀀'.
        pool = [item(2, 4), item(3, 4, False), item(4, 5), item(5, 7, False)]
        result = vote('🍵A买走𠀀', pool, {'count': 1.}, {'count': 2.})
        self.assertEqual(result[:3], pool[:3])
        self.assertEqual(result[-1], dict(pool[-1], score=.731059, evidence=['seed', c.ADD]))
        self.assertEqual(c.diagnostics(result)['promoted'], 1)

    def test_infeasible_or_misaligned_input_is_an_error(self):
        rows = [dict(speaker='a', text='吃喝')]
        pool = [item(0, 1), item(0, 2)]
        for other in (pool, pool[:-1], pool[::-1], [dict(pool[0], kind='state'), pool[1]]):
            with self.subTest(other=other), self.assertRaises(ValueError):
                c.vote(rows, pool, other, c.load_models())
        with self.assertRaises(ValueError):
            vote('好' * 9, [item(i, i + 1) for i in range(9)], {}, {})

    def test_diagnostics_reject_invalid_or_duplicate_markers(self):
        for tags, score in (([c.ADD, c.ADD], .6), ([c.DROP], .3), ([c.ALT, c.ADD], .6),
                            ([c.ALT, c.DROP], .5), ([c.ADD], .3), ([c.POLICY + ':other'], .8)):
            with self.subTest(tags=tags), self.assertRaises(ValueError):
                c.diagnostics([dict(evidence=tags, score=score)])

    def test_cache_is_immutable_and_detects_warm_model_replacement(self):
        api.reset_models()
        target, aux = c.load_models()
        self.assertIs(aux, c.load_models()[1])
        with self.assertRaises(TypeError):
            target['weights']['count'] = 100.
        with TemporaryDirectory() as work:
            copy = Path(work) / 'model.json'
            copy.write_bytes(c.AUXILIARY.read_bytes())
            with patch.object(c, 'AUXILIARY', copy):
                self.assertIs(aux, c.load_models()[1])
                copy.write_bytes(b'{}')
                with self.assertRaisesRegex(ValueError, 'unexpected segment artifact'):
                    c.load_models()
                copy.unlink()
                with self.assertRaises(FileNotFoundError):
                    c.load_models()
        api.reset_models()
        self.assertIsNot(aux, c.load_models()[1])
