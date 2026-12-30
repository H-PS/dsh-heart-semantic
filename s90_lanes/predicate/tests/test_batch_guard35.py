"""Shared exact predicate scores must reproduce left-to-right Viterbi decisions."""
from itertools import combinations
from random import Random
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.predicate import bio_guard as bio


TAGS = ['O', 'Btheme', 'Itheme', 'BP', 'IP']
ZEROS = [[0] * len(TAGS) for _ in TAGS]


class BatchedScores(TestCase):
    def compare(self, rows, transitions, spans):
        edges = bio.incoming(TAGS, transitions)
        prefix = []
        actual = bio.best_path(rows, TAGS, edges, prefix=prefix)
        self.assertEqual(actual, bio.best_path(rows, TAGS, edges))
        expected = [bio.best_path(rows, TAGS, edges, force=span)[0] for span in spans]
        shared = bio._forced_scores(rows, TAGS, edges, transitions, prefix, spans)
        for a, b in zip(expected, shared, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-6)

    def test_all_short_intervals_and_long_sentence_edges(self):
        rng = Random(35)
        for size in (1, 2, 3, 8, bio.MAX_TURN):
            spans = (list(combinations(range(size + 1), 2)) if size < 100 else
                     [(0, 1), (0, size), (1, size-1), (size-2, size), (size-1, size)])
            for scale in (0, 1, 100000):
                def row():
                    return [rng.uniform(-scale, scale) for _ in TAGS]
                self.compare([row() for _ in range(size)], [row() for _ in TAGS], spans)

    def test_exact_end_rejects_continuations_after_bp_and_ip(self):
        rows = [[0, 0, 0, 100, 0]] + [[0, 0, 0, 0, 100]] * 4
        self.compare(rows, ZEROS, [(0, 1), (0, 2), (0, 5), (2, 4), (4, 5)])

    def conflicts(self, rows, active):
        text = '🍎𠀀甲乙丙'
        model = dict(tags=TAGS, weights={}, transitions=ZEROS, scale=1)
        with patch.object(bio, '_emissions', return_value=rows), \
                patch.object(bio, 'best_path', wraps=bio.best_path) as evaluate:
            result = list(bio.conflicts(text, [], active, model, bio.incoming(TAGS, ZEROS)))
        return result, [call.kwargs['force'] for call in evaluate.call_args_list if 'force' in call.kwargs]

    def test_utf16_demotions_keep_order_and_skip_unit_priors(self):
        rows = [[0, 0, 0, 10, 0]] + [[0, 10, 0, 0, 0]] * 4
        for n in (0, 1, 2, 3):
            queries = [(2, 4), (4, 5), (6, 7)][:n]
            active = {(0, 2): 1., (5, 6): 1., **dict.fromkeys(queries, .7)}
            cuts, forced = self.conflicts(rows, active)
            self.assertEqual(cuts, [(x, y, 'theme') for x, y in queries])
            self.assertEqual(forced, [(1, 2)] if n == 1 else [])

    def test_reverse_roundoff_near_tie_rechecks_original_path(self):
        # Subtracting a unit four times leaves the large initial score unchanged.
        # Adding a suffix of -3 in one step would spuriously demote the first tie.
        rows = [[0., 0., 0., 1e16, 0.]] + [[-4., -1., -4., -1., -4.]] * 4
        cuts, forced = self.conflicts(rows, {(0, 2): .8, (2, 4): .5, (4, 5): .5})
        self.assertEqual(cuts, [])
        self.assertEqual(forced, [(1, 2), (2, 3)])

    def test_fractional_priors_at_both_sentence_boundaries(self):
        # (.1 + .1) + .4 exceeds .1 + (.1 + .4) by one float step.
        tags = ['O', 'Btheme', 'BP', 'IP']
        transitions = [[0] * len(tags) for _ in tags]
        model = dict(tags=tags, weights={}, transitions=transitions, scale=1)
        rows = [[0, .1, .1, 0], [0, 0, .1, 0], [0, .4, .4, 0]]
        active = {(0, 1): .5, (1, 2): .8, (2, 3): .5}
        with patch.object(bio, '_emissions', return_value=rows):
            self.assertEqual(list(bio.conflicts('甲乙丙', [], active, model,
                                                bio.incoming(tags, transitions))), [])
