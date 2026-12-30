"""Train-only numerical audit (--train) and independent short-sequence oracles."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from itertools import combinations
from math import exp, log
from random import Random
import sys
from unittest import TestCase, main

from s90_lanes.predicate import bio_guard as guard

ALT = 'fusion:alternative'
TAGS = ['O', 'Btheme', 'Itheme', 'BP', 'IP']
TEXT = '捡🦪𠀀盐'
# Explicit UTF-16 boundaries, including two supplementary characters in succession.
OFFSETS = [0, 1, 3, 5, 6]


def proposal(left, right, *, turn=0, score=.5, alt=False):
    return dict(span=[turn, left, right], score=score, kind='explicit',
                evidence=['seed', ALT] if alt else ['seed'])


def model_for(emissions, edges=None):
    return dict(tags=TAGS, scale=1, transitions=edges or [[0] * 5 for _ in TAGS],
                weights={'char2:' + c: row for c, row in zip(TEXT, emissions, strict=True)})


def chains(i=0):
    """Enumerate segmentations, without a BIO transition mask or a path decoder."""
    if i == len(TEXT):
        yield (), ()
        return
    for tags, spans in chains(i+1):
        yield (0,) + tags, spans
    for j in range(i+1, len(TEXT)+1):
        for tags, spans in chains(j):
            for begin in (1, 3):
                yield ((begin,) + (begin+1,) * (j-i-1) + tags,
                       ((begin, OFFSETS[i], OFFSETS[j]),) + spans)


def oracle(emissions, transitions):
    """Record global winner and the best path including each exact predicate."""
    forced = {}
    winner = None
    for labels, spans in chains():
        value = sum(row[k] for row, k in zip(emissions, labels, strict=True))
        value += sum(transitions[a][b] for a, b in zip(labels, labels[1:]))
        # First maximum in backtracking order, including exact ties.
        key = value, tuple(-x for x in reversed(labels))
        if winner is None or key > winner[0]:
            winner = key, spans
        for role, left, right in spans:
            if role == 3:
                forced[left, right] = max(value, forced.get((left, right), -float('inf')))
    return winner[0][0], winner[1], forced


class GuardReplay(TestCase):
    def test_segment_enumeration_and_exact_competitor(self):
        rng = Random(32)
        turns = [dict(speaker='a', text=TEXT)]
        outcomes = Counter()
        for _ in range(48):
            def row():
                return [rng.randint(-2, 2) for _ in TAGS]
            emissions, edges = [row() for _ in TEXT], [row() for _ in TAGS]
            total, winner, forced = oracle(emissions, edges)
            model = model_for(emissions, edges)
            for mask in range(8):
                # All eight full-cover tilings of four characters.
                starts = [0] + [x for k, x in enumerate(OFFSETS[1:-1]) if (1 << k) & mask]
                primary = set(zip(starts, starts[1:] + [OFFSETS[-1]]))
                agreed = any(k == 3 and (a, b) in primary for k, a, b in winner)
                ranked = [proposal(x, y, score=rng.choice([.25, .5, .8, .99, 1.]))
                          for x, y in sorted(primary)]
                expected = deepcopy(ranked)
                for item in expected:
                    _, x, y = item['span']
                    if not agreed or not any(k == 1 and a <= x < y <= b for k, a, b in winner):
                        continue
                    score = item['score']
                    gap = total - forced[x, y]
                    if score == 1 or gap <= log(max(1, score / (1 - score))):
                        outcomes['protected'] += 1
                        continue
                    outcomes['cut'] += 1
                    item.update(score=min(.45, score), evidence=['seed', 'bio-forced-v1:theme', ALT])
                # The unranked lattice changes neither glyphs nor these char-only weights.
                result, diagnostics = guard.guard(turns, deepcopy(ranked), ranked, model)
                self.assertEqual(result, expected)
                count = sum(ALT in x['evidence'] for x in expected)
                self.assertEqual(diagnostics['demoted'], count)
                outcomes['multi'] += count > 1
        for name in ('cut', 'protected', 'multi'):
            self.assertGreater(outcomes[name], 0, name)

    def test_anchor_is_local_ranked_and_exact_preserving_original_lattice(self):
        # P on the first glyph, one theme on the remaining three.
        model = model_for([[0, 0, 0, 8, 0], [0, 8, 0, 0, 0],
                           [0, 0, 8, 0, 0], [0, 0, 8, 0, 0]])
        turns = [dict(text=TEXT, speaker=s) for s in ('a', 'b')]
        ranked = [proposal(x, y, turn=t, alt=alt) for t in range(2)
                  for x, y, alt in [(0, 1, t == 1), (0, 3, True), (1, 3, False),
                                    (3, 6, False), (1, 6, True)]]
        pool = deepcopy(ranked)
        pool[0]['evidence'].append(ALT)
        pool[5]['evidence'].remove(ALT)
        snapshot = deepcopy((turns, pool, ranked, model))
        result, diag = guard.guard(turns, pool, ranked, model)
        self.assertEqual((turns, pool, ranked, model), snapshot)
        self.assertEqual(diag['demoted'], 2)
        self.assertEqual([x['span'] for x in ranked], [x['span'] for x in result])
        self.assertEqual([i for i, (x, y) in enumerate(zip(ranked, result)) if x != y], [2, 3])
        self.assertEqual(guard.guard(turns, pool, result, model)[0], result)

    def test_tied_forced_path_and_unit_prior_protect_the_predicate(self):
        # Btheme precedes BP in TAGS. The winning path alone cannot settle this tie.
        turns = [dict(speaker='a', text=TEXT)]
        ranked = [proposal(0, 1), proposal(1, 3), proposal(3, 5, score=1.), proposal(5, 6)]
        model = model_for([[0, 0, 0, 5, 0], [0, 5, 0, 5, 0],
                           [0, 5, 0, 0, 0], [0, 5, 0, 4, 0]])
        result, diag = guard.guard(turns, deepcopy(ranked), ranked, model)
        self.assertEqual(result[:3], ranked[:3])
        self.assertIn(ALT, result[3]['evidence'])
        self.assertEqual(diag['demoted'], 1)

    def test_exact_endpoints_near_prior_boundary(self):
        turns = [dict(speaker='a', text=TEXT)]
        # Nonzero transition terms on both sides of the forced span.
        edges = [[(i - 3*j) * 431 for j in range(5)] for i in range(5)]
        for target, anchor, bounds in [([3, 1, 2, 2], (0, 1), OFFSETS[1:]),
                                       ([1, 2, 2, 3], (5, 6), OFFSETS[:-1])]:
            emissions = [[100_000 if i == tag else 0 for i in range(5)] for tag in target]
            total, _, forced = oracle(emissions, edges)
            model = dict(model_for(emissions, edges), scale=100_000)
            for x, y in combinations(bounds, 2):
                gap = (total - forced[x, y]) / model['scale']
                pool = sorted([proposal(*anchor), proposal(x, y)], key=lambda p: p['span'])
                for delta in (-1e-7, 1e-7):
                    ranked = deepcopy(pool)
                    pos = int(x > anchor[0])
                    ranked[pos]['score'] = 1 / (1 + exp(-gap-delta))
                    result, _ = guard.guard(turns, pool, ranked, model)
                    self.assertEqual(ALT in result[pos]['evidence'], delta < 0)
                    self.assertEqual(result[1-pos], ranked[1-pos])

    def test_no_leakage_from_labels_or_ranked_origin_into_input_features(self):
        turns = [dict(speaker='a', text=TEXT)]
        pool = [proposal(1, 3, score=.82, alt=True), proposal(3, 6, score=.65)]
        features, = guard.features(turns, pool)
        self.assertEqual(len(features), 4)
        self.assertEqual(features[1]['0:open2'], .82)
        self.assertNotIn('0:open:primary', features[1])
        self.assertEqual(features[1]['1:open:primary'], 1)
        self.assertEqual(features[2]['0:close2'], .82)
        self.assertEqual(features[3]['1:close3'], .65)
        turns[0].update(gold={'events': [{'predicate': [0, 1, 3]}]}, family='synthetic')
        pool[0].update(role='time', label='P')
        self.assertEqual(list(guard.features(turns, pool)), [features])

    def test_invalid_inputs_rejected_even_without_active_competition(self):
        turns = [dict(speaker='a', text=TEXT)]
        model = model_for([[0] * 5 for _ in TEXT])
        base = [proposal(0, 1), proposal(1, 3, alt=True)]
        for bad in ([0, 2, 3], [0, 1, 4], [False, 1, 3], [-1, 1, 3], [1, 0, 1],
                    [0, 1, 1], [0, 0, 1], [0, 1, 7]):
            pool = deepcopy(base)
            pool[1]['span'] = bad
            with self.subTest(span=bad), self.assertRaises(ValueError):
                guard.guard(turns, pool, deepcopy(pool), model)
        for bad in (base[::-1], base[:1],
                    *[[base[0], proposal(1, 3, score=s, alt=True)]
                      for s in [False, -1., 1.2, float('nan'), float('inf')]]):
            for pair in [(base, bad), (bad, base)]:
                with self.subTest(pair=pair), self.assertRaises(ValueError):
                    guard.guard(turns, *pair, model)


def train_replay():
    """Compare the offline float prototype to the JSON artifact. No accuracy claims."""
    import numpy as np
    from s90_lanes.eval.dataset import DATA, read_rows
    from scripts import research25 as study
    from scripts import study_guard31 as reference

    check = TestCase()
    raw = guard.MODEL.read_bytes()
    artifact = json.loads(raw)
    check.assertEqual(artifact['train_sha256'], sha256((DATA / 'train/rows.jsonl').read_bytes()).hexdigest())
    rows = read_rows('train')
    samples = [(r, list(study.features(r['turns'], study.api.predict_candidates(r['turns']))))
               for r in rows]
    float_model = study.fit(samples, 'typed')
    encoder, tags, weights, intercept, edges = float_model
    check.assertFalse(intercept.any())
    check.assertEqual(tags, artifact['tags'])
    check.assertEqual(set(encoder.feature_names_), set(artifact['weights']))
    scale = artifact['scale']
    local = np.asarray([artifact['weights'][key] for key in encoder.feature_names_])
    trans = np.asarray(artifact['transitions'])
    np.testing.assert_array_equal(local, np.rint(weights * scale))
    np.testing.assert_array_equal(trans, np.rint(edges * scale))
    stats = Counter()
    maxima = dict(local=float(abs(weights - local/scale).max()),
                  transition=float(abs(edges - trans/scale).max()), emission=0., gap=0.)
    competition, segments = study.coefficients('competition'), study.coefficients('segments')
    for row, sequences in samples:
        turns = row['turns']
        pool = study.api.predict_candidates(turns)
        prior = list(study.competition.compete(turns, pool, competition))
        ranked = study.segments.rerank(turns, pool, prior, segments, policy='empty')
        guarded, diag = guard.guard(turns, pool, ranked, artifact)
        cuts = []
        expected = reference.predict(turns, model=float_model, competition=competition,
                                     segments=segments, arm='forced', decisions=cuts)
        for actual, item in zip(guarded, expected, strict=True):
            key = tuple(item['span'])
            if key in cuts[0]:
                label = 'bio-forced-v1:' + cuts[0][key][0]
                item['evidence'].insert(-1, label)
            check.assertEqual(actual, item)
        check.assertEqual(diag['demoted'], len(cuts[0]))
        stats.update(dialogues=1, proposals=len(pool), active=len(study.active(ranked)),
                     demotions=diag['demoted'], decoded=diag['decoded_turns'], skipped=diag['skipped_turns'])
        for t, series in enumerate(sequences):
            matrix = encoder.transform(series)
            floating, fixed = matrix @ weights, matrix @ local / scale
            maxima['emission'] = max(maxima['emission'], float(abs(floating - fixed).max()))
            path, _ = study.path(floating, tags, edges)
            check.assertEqual(path, study.path(fixed, tags, trans / scale)[0])
            stats.update(turns=1, positions=len(path), predicates=path.count('BP'),
                         arguments=sum(tag.startswith('B') and tag != 'BP' for tag in path))
            # Probe all lattice spans, including ones that don't reach the live guard.
            bounds = {len(turns[t]['text'][:i].encode('utf-16-le')) // 2: i for i in range(len(path)+1)}
            a = reference.best_score(floating, tags, edges)
            b = reference.best_score(fixed, tags, trans / scale)
            for item in pool:
                turn, start, end = item['span']
                if turn == t:
                    span = bounds[start], bounds[end]
                    x = a - reference.best_score(floating, tags, edges, span)
                    y = b - reference.best_score(fixed, tags, trans / scale, span)
                    maxima['gap'] = max(maxima['gap'], abs(x-y))
                    stats.update(forced_spans=1)
    check.assertEqual(stats['forced_spans'], stats['proposals'])
    check.assertGreater(stats['demotions'], 0)
    return dict(model_sha256=sha256(raw).hexdigest(), counts=stats, max_abs_error=maxima)


if __name__ == '__main__':
    if sys.argv[1:] == ['--train']:
        print(json.dumps(train_replay(), sort_keys=True, indent=2))
    else:
        main()
