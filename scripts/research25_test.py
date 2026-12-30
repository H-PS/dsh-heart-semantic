"""Verify the isolated sequence study independently of its dev results."""
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from scripts import research25 as r


class SequenceStudyTests(unittest.TestCase):
    tags = ['O', 'BP', 'IP', 'BA', 'IA']

    def paths(self, scores, trans):
        paths = {}
        for p in product(range(len(self.tags)), repeat=len(scores)):
            # Independent BIO check by tag number.
            if any(k in (2, 4) and (i == 0 or p[i-1] not in (k-1, k))
                   for i, k in enumerate(p)):
                continue
            paths[p] = (sum(scores[i, k] for i, k in enumerate(p))
                        + sum(trans[i, j] for i, j in zip(p, p[1:])))
        return paths

    def test_path_margin_exhaustive(self):
        rng = np.random.default_rng(243)
        for length in range(1, 6):
            scores = rng.normal(size=(length, 5))
            trans = rng.normal(size=(5, 5))
            paths = self.paths(scores, trans)
            expected = max(paths, key=paths.get)
            tags, margins = r.path(scores, self.tags, trans)
            self.assertEqual(tags, [self.tags[i] for i in expected])
            for i, gap in enumerate(margins):
                alternative = max(value for p, value in paths.items() if p[i] != expected[i])
                self.assertAlmostEqual(gap, paths[expected] - alternative, places=10)

    def test_partition_and_gradient_across_ragged_turns(self):
        rng = np.random.default_rng(340)
        matrix = csr_matrix(rng.normal(size=(8, 2)))
        y = np.array([1, 2, 0, 3, 3, 4, 1, 0])
        groups = [np.array([0, 4, 7]), np.array([1, 5]), np.array([2, 6]), np.array([3])]
        fn = r.objective(matrix, groups, self.tags, y)
        theta = rng.normal(size=35)
        loss, grad = fn(theta)
        scores = matrix @ theta[:10].reshape(2, 5)
        expected = theta @ theta / 2
        for start, end in [(0, 4), (4, 7), (7, 8)]:
            paths = self.paths(scores[start:end], theta[10:].reshape(5, 5))
            expected += np.logaddexp.reduce(list(paths.values())) - paths[tuple(y[start:end])]
        self.assertAlmostEqual(loss, expected, places=10)
        for i, delta in enumerate(np.eye(len(theta)) * 1e-5):
            numeric = (fn(theta + delta)[0] - fn(theta - delta)[0]) / 2e-5
            self.assertAlmostEqual(grad[i], numeric, places=6)

    def test_invalid_chain_and_surrogate(self):
        with self.assertRaises(ValueError):
            r.objective(csr_matrix([[1]]), [np.array([0])], self.tags, np.array([2]))
        record = dict(turns=[dict(text='🌊'), dict(text='🍵我喝茶')],
                      gold=dict(events=[dict(predicate=[1, 3, 4],
                                             roles=dict(actor=[1, 2, 3], theme=[0, 0, 2]))]))
        self.assertEqual(r.annotate(record, 'typed'), [['O'], ['O', 'Bactor', 'BP', 'O']])
        record['gold']['events'][0]['roles']['actor'] = [1, 1, 3]
        with self.assertRaises(ValueError):
            r.annotate(record, 'typed')

    def test_invalid_geometry_and_same_prefix_conflict(self):
        row = dict(turns=[dict(text='花茶香'), dict(text='我喝。')])
        def encoded(*events):
            return r.annotate(dict(row, gold=dict(events=events)), 'typed')
        event = dict(predicate=[0, 2, 3], roles=dict(theme=[0, 0, 2]))
        self.assertEqual(encoded(event, event), encoded(event))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            encoded(event, dict(event, roles=dict(theme=[0, 0, 1])))
        for span in ([1, 0, 1], [-1, 0, 1], [0, 0, True], [0, 2, 4]):
            with self.subTest(span=span), self.assertRaises(ValueError):
                encoded(dict(event, roles=dict(theme=span)))

    def test_unreachable_first_tag_cannot_zero_the_partition(self):
        fn = r.objective(csr_matrix([[1.]]), [np.array([0])], self.tags, np.array([0]), penalty=0.)
        theta = np.zeros(30)
        theta[2] = 1000.
        with np.errstate(invalid='raise', divide='raise'):
            loss, grad = fn(theta)
        self.assertAlmostEqual(loss, np.log(3.))
        self.assertTrue(np.isfinite(grad).all())
        self.assertEqual(grad[2], 0.)

    def test_binary_independent_tags_decode_both_classes(self):
        row = dict(turns=[dict(text='好。')],
                   gold=dict(events=[dict(predicate=[0, 0, 1], roles={})]))
        seq = [[{'is_predicate': 1.}, {'is_stop': 1.}]]
        encoder, tags, local, intercept, trans = r.fit([(row, seq)], 'independent')
        scores = encoder.transform(seq[0]) @ local + intercept
        self.assertEqual(scores.shape, (2, 2))
        self.assertEqual(r.path(scores, tags, trans)[0], ['BP', 'O'])

    def test_veto_scoped_to_same_turn_and_original_geometry(self):
        original = [dict(span=list(span), score=.8, evidence=['rank:competition'])
                    for span in [(0, 0, 1), (0, 1, 2), (1, 0, 1)]]
        decoded = [('P', (0, 0, 1), .9), ('actor', (0, 1, 3), .9), ('theme', (1, 0, 1), .9)]
        with (patch.object(r.api, 'predict_candidates', return_value=original),
              patch.object(r.competition, 'compete', return_value=original),
              patch.object(r.segments, 'rerank', return_value=original),
              patch.object(r, 'decode', return_value=decoded)):
            output = r.predict([], model=True, competition_model={}, path_model={}, policy='veto')
        self.assertEqual(r.active(output), {(0, 0, 1), (1, 0, 1)})
        self.assertEqual([x['span'] for x in output], [x['span'] for x in original])
        self.assertEqual(len(r.active(original)), 3)
        self.assertLess(output[1]['score'], .5)


if __name__ == '__main__':
    unittest.main()
