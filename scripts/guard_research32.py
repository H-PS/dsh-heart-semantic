"""Offline comparison of exact BIO span scores. Only --study needs training packages."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
from itertools import product
import json
from math import ceil, exp, expm1, fsum, inf, isclose, log
from pathlib import Path
from random import Random
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.predicate import bio_guard as guard


def logsum(values):
    pivot = max(values)
    if pivot == -inf:
        return pivot
    return pivot + log(fsum(exp(x - pivot) for x in values))


def _step(previous, edges, combine):
    if combine is max:
        values = []
        for row in edges:
            best = -inf
            for state, weight in row:
                value = previous[state] + weight
                if value > best:
                    best = value
            values.append(best)
        return values
    return [combine([previous[state] + weight for state, weight in row]) for row in edges]


def exact(emissions, tags, transitions, edges, queries, *, combine=max, normalize=False):
    """Reduce the scores of all legal paths supporting each (label, left, right).

    Visits the prefix only to the last requested start unless the total is
    needed. The reverse scan ends at the first requested exclusive endpoint.
    """
    length = len(emissions)
    if not queries or any(not 0 <= a < b <= length for _, a, b in queries):
        raise ValueError("expected nonempty in-range spans")
    starts = {a for _, a, _ in queries}
    ends = {b for _, _, b in queries}
    outgoing = [[] for _ in tags]
    for dest, row in enumerate(edges):
        for src, weight in row:
            outgoing[src].append((dest, weight))

    forward = {}
    row = [x if tag[0] != 'I' else -inf for x, tag in zip(emissions[0], tags, strict=True)]
    stop = length if normalize else max(starts) + 1
    for index in range(stop):
        if index:
            row = [x + y for x, y in zip(_step(row, edges, combine), emissions[index], strict=True)]
        if index in starts:
            forward[index] = row
    total = combine(row) if normalize else 0
    suffix = {}
    row = [0] * len(tags)
    first_end = min(ends)
    for index in range(length - 1, first_end - 1, -1):
        row = [x + y for x, y in zip(row, emissions[index], strict=True)]
        if index in ends:
            suffix[index] = row
        if index > first_end:
            row = _step(row, outgoing, combine)

    values = []
    for role, left, right in queries:
        state = tags.index('B' + role)
        score = forward[left][state]
        if right > left + 1:
            inside = tags.index('I' + role)
            for pos in range(left + 1, right):
                score += transitions[state][inside] + emissions[pos][inside]
                state = inside
        if right < length:
            # The exact end disallows continuation of this chunk.
            score += combine([suffix[right][j] + w for j, w in outgoing[state]
                              if tags[j] != 'I' + role])
        values.append(score - total)
    return values


def exhaustive():
    tags = ['O', 'BP', 'IP', 'Btheme', 'Itheme', 'Bresult']
    rng = Random(32)
    checked = 0
    for length, scale in product(range(1, 6), (0, 7, 10000)):
        def draw():
            return [rng.randint(-scale, scale) for _ in tags]
        emissions = [draw() for _ in range(length)]
        transitions = [draw() for _ in tags]
        edges = guard.incoming(tags, transitions)
        paths = []
        for seq in product(range(len(tags)), repeat=length):
            labels = [tags[j] for j in seq]
            if any(tag.startswith('I') and (not i or labels[i-1][1:] != tag[1:])
                   for i, tag in enumerate(labels)):
                continue
            score = sum(emissions[i][j] for i, j in enumerate(seq))
            score += sum(transitions[i][j] for i, j in zip(seq, seq[1:]))
            paths.append((score, labels))
        queries = [(role, left, right) for left in range(length) for right in range(left+1, length+1)
                   for role in ('P', 'theme', 'result') if role != 'result' or right == left+1]
        for combine in (max, logsum):
            normalized = combine is logsum
            total = combine([score for score, _ in paths]) if normalized else 0
            observed = exact(emissions, tags, transitions, edges, queries,
                             combine=combine, normalize=normalized)
            for (role, a, b), value in zip(queries, observed, strict=True):
                chunk = ['B' + role] + ['I' + role] * (b-a-1)
                target = combine([score for score, labels in paths
                                  if labels[a:b] == chunk and labels[b:b+1] != ['I' + role]]) - total
                if not isclose(value, target, rel_tol=0., abs_tol=1e-8):
                    raise AssertionError((length, role, a, b, scale, value, target))
                checked += 1
    return checked


def benchmark():
    """Time only additional forced scores after one shared unconstrained decode."""
    rng = Random(32)
    model = json.loads(guard.MODEL.read_bytes())
    tags, transitions = model['tags'], model['transitions']
    edges = guard.incoming(tags, transitions)
    for length, count in [(24, 1), (24, 2), (24, 4), (256, 1), (256, 2), (256, 4), (256, 16)]:
        emissions = [[rng.uniform(-1e5, 1e5) for _ in tags] for _ in range(length)]
        points = [(2*i+1)*length // (2*count) for i in range(count)]
        queries = [('P', pos, pos + 1 + i % 3) for i, pos in enumerate(points)]

        def repeat():
            return [guard.best_path(emissions, tags, edges, force=(a, b))[0] for _, a, b in queries]

        def shared():
            return exact(emissions, tags, transitions, edges, queries)

        for old, new in zip(repeat(), shared(), strict=True):
            if not isclose(old, new, abs_tol=1e-6, rel_tol=0.):
                raise AssertionError('batched max scores differ')
        samples = {repeat: [], shared: []}
        for i in range(51):
            for function in ((repeat, shared) if i % 2 else (shared, repeat)):
                start = process_time_ns()
                function()
                samples[function].append(process_time_ns() - start)
        def quantiles(series):
            return [round(sorted(series)[ceil(q * len(series)) - 1] / 1e6, 4) for q in (.50, .95, .99)]
        yield dict(length=length, count=count, repeat_ms=quantiles(samples[repeat]),
                   shared_ms=quantiles(samples[shared]))


def select(turns, *, model, competition, segments, arm, decisions, counts):
    """Shared typed guard and anchors. Only the evidence for veto changes."""
    from scripts import research25 as r
    from scripts import study_bio29 as prior

    pool = r.api.predict_candidates(turns)
    ranked = list(r.competition.compete(turns, pool, competition))
    original = r.segments.rerank(turns, pool, ranked, segments, policy='empty')
    if arm == 'reference':
        decisions.append({})
        return original
    vetoes = prior.cuts(turns, r.active(original), r.decode(turns, pool, model), 'typed')
    scores = {tuple(item['span']): item['score'] for item in original}
    grouped = defaultdict(list)
    for pred, (role, arg) in sorted(vetoes.items()):
        if scores[pred] < 1:
            grouped[pred[0]].append((pred, role, arg))
    if arm == 'forced':
        counts.update(len(batch) for batch in grouped.values())
    vectorizer, tags, local, bias, transitions = model
    excluded = {}
    if grouped:
        weights = transitions.tolist()
        edges = guard.incoming(tags, weights)
        for index, features in enumerate(guard.features(turns, pool, selected=set(grouped))):
            if not features:
                continue
            offsets = {x: k for k, x in enumerate(r.utf16_offsets(turns[index]['text']))}
            queries = []
            for pred, role, arg in grouped[index]:
                queries.extend([('P', offsets[pred[1]], offsets[pred[2]]),
                                (role, offsets[arg[1]], offsets[arg[2]])])
            emissions = (vectorizer.transform(features) @ local + bias).tolist()
            evidence = exact(emissions, tags, weights, edges, queries,
                             combine=max if arm == 'forced' else logsum, normalize=True)
            for k, (pred, role, arg) in enumerate(grouped[index]):
                predicate, argument = evidence[2*k:2*k+2]
                if arm == 'forced':
                    gap = -predicate
                elif arm == 'paired':
                    gap = argument - predicate
                elif arm == 'complement':
                    gap = log(-expm1(predicate)) - predicate if predicate < 0. else -inf
                else:
                    raise ValueError('unknown arm')
                score = scores[pred]
                if gap > log(max(1., score / (1. - score))):
                    excluded[pred] = role, arg
    decisions.append(excluded)
    return [dict(item, score=min(item['score'], .45), evidence=[*item['evidence'], r.ALT])
            if tuple(item['span']) in excluded else item for item in original]


def compare():
    from scripts import study_guard31 as study

    baseline = study.study.ROOT / 'reports/s90-final/v3/GUARD31.json'
    archived = json.loads(baseline.read_bytes())
    before = study.inputs()
    changed = sorted(k for k, value in before.items() if archived['inputs'].get(k) != value)
    digest = sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()
    report = dict(inputs_digest=digest, changed_from_guard31=changed, extra_generative_calls=0)
    start = process_time_ns()
    train, dev = study.study.datasets()
    if study.prior.audit(train, dev) != archived['isolation']:
        raise ValueError('isolation differs from GUARD31')
    for split, folds in [('oof', study.study.checked_splits(train)), ('dev', [(train, dev)])]:
        counts = Counter()
        with patch.object(study, 'ARMS', ('reference', 'forced', 'paired', 'complement')), \
                patch.object(study, 'predict', partial(select, counts=counts)):
            results = study.evaluate(folds, installed=split == 'dev')
        for arm in ('reference', 'forced'):
            for key, expected in archived[split][arm].items():
                if not key.startswith('cpu_') and results[arm][key] != expected:
                    raise ValueError(f'GUARD31 mismatch {split} {arm} {key}')
        report[split] = dict(turn_conflicts=counts, results=results)
    if before != study.inputs():
        raise RuntimeError('study inputs changed')
    report.update(cpu_ms=round((process_time_ns() - start) / 1e6, 2),
                  peak_rss_kib=study.study.peak_rss_kib())
    return report


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--study', action='store_true', help='include train-fold and dev comparisons')
    args = parser.parse_args()
    result = dict(script=sha256(Path(__file__).read_bytes()).hexdigest(),
                  model=sha256(guard.MODEL.read_bytes()).hexdigest(),
                  exhaustive=exhaustive(), cpu=list(benchmark()))
    if args.study:
        result['study'] = compare()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
