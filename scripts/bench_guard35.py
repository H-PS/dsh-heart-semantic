"""Synthetic comparisons of full per-turn BIO conflicts, including emissions and anchors."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, exp, log, nextafter
from pathlib import Path
from random import Random
import resource
from time import process_time_ns

from s90_integrated.schema import utf16_offsets
from s90_lanes.predicate import bio_guard as bio


def repeat(text, series, active, model, edges):
    """Original one-forced-pass-per-dispute control."""
    tags = model['tags']
    scores = list(bio._emissions(series, model['weights'], len(tags)))
    total, path = bio.best_path(scores, tags, edges)
    offsets = utf16_offsets(text)
    chunks = list(bio._chunks(path))
    if not any(role == 'P' and (offsets[a], offsets[b]) in active for role, a, b in chunks):
        return
    for role, a, b in chunks:
        if role == 'P':
            continue
        for (start, end), prior in active.items():
            if prior < 1 and offsets[a] <= start < end <= offsets[b]:
                span = offsets.index(start), offsets.index(end)
                forced, _ = bio.best_path(scores, tags, edges, force=span)
                if total - forced > model['scale'] * log(max(1., prior / (1. - prior))):
                    yield start, end, role


def case(length, count):
    # Fixed real transition matrix and alphabet, synthetic high-margin emissions.
    raw = bio.load_model()
    tags, transitions = raw['tags'], raw['transitions']
    weights = {k: [int(k == tag) * 1_000_000 for tag in tags] for k in ('BP', 'Btheme', 'Itheme')}
    model = dict(tags=tags, transitions=transitions, weights=weights, scale=raw['scale'])
    series = [{'BP': 1.}, {'Btheme': 1.}] + [{'Itheme': .95}] * (length - 2)
    text = '𠀀' + '甲' * (length-1)
    offsets = utf16_offsets(text)
    active = {(0, 2): 1.}
    if not count:
        active[2, 3] = 1.  # Two active candidates, but no eligible dispute.
    for i in range(count):
        k = 1 + (2*i + 1) * (length - 1) // (2*count)
        active[offsets[k], offsets[k+1]] = .7
    return text, series, active, model, bio.incoming(tags, transitions)


def boundary_trials():
    """Compare strict vetoes at and one float step around the decision threshold."""
    rng = Random(351)
    tags = ['Btheme', 'Itheme', 'O', 'BP', 'IP']
    counts = Counter()
    for _ in range(500):
        n = rng.randint(4, 15)
        scale = rng.choice([1., 1e-8, 1e8, 1e16])
        text = ('𠀀甲🍎乙' * 4)[:n]
        offsets = utf16_offsets(text)

        def row():
            return [rng.uniform(-scale, scale) for _ in tags]

        transitions = [row() for _ in tags]
        weights = {str(j): row() for j in range(n)}
        weights['0'][3] = weights['1'][0] = weights['2'][1] = scale * 10
        series = [{str(j): .8} for j in range(n)]
        model = dict(tags=tags, weights=weights, transitions=transitions, scale=scale*3)
        edges = bio.incoming(tags, transitions)
        scores = list(bio._emissions(series, weights, len(tags)))
        total, path = bio.best_path(scores, tags, edges)
        active = {(0, 2): 1.}
        for role, a, b in bio._chunks(path):
            if role == 'P':
                continue
            for left, right in combinations(range(a, b+1), 2):
                forced, _ = bio.best_path(scores, tags, edges, force=(left, right))
                p = 1 / (1 + exp((forced - total) / model['scale']))
                active[offsets[left], offsets[right]] = rng.choice(
                    [p, nextafter(p, 0.), nextafter(p, 1.), rng.random()])
        args = text, series, active, model, edges
        control = list(repeat(*args))
        if control != list(bio.conflicts(*args)):
            raise AssertionError('strict threshold decision drift')
        counts.update(turns=1, conflicts=len(active)-1, demotions=len(control))
    return counts


def summary(samples):
    ordered = sorted(samples)
    return {label: round(ordered[ceil(q * len(ordered))-1] / 1e6, 4)
            for label, q in [('p50', .50), ('p95', .95), ('p99', .99)]}


def measure(length, count, repetitions=51):
    args = case(length, count)
    expected = list(repeat(*args))
    if len(expected) != count or list(bio.conflicts(*args)) != expected:
        raise AssertionError('unexpected synthetic conflict decisions')
    times = {'repeat': [], 'shared': []}
    arms = [('repeat', repeat), ('shared', bio.conflicts)]
    for index in range(repetitions):
        for label, arm in (arms if index % 2 else reversed(arms)):
            start = process_time_ns()
            actual = list(arm(*args))
            times[label].append(process_time_ns() - start)
            if actual != expected:
                raise AssertionError('decision drift')
    return dict(chars=length, conflicts=count, repetitions=repetitions,
                cpu_ms={key: summary(samples) for key, samples in times.items()})


if __name__ == '__main__':
    # Seven disputes plus an anchor fill the fusion pool. Sixteen stress the helper.
    cases = [measure(length, count) for length in (24, 256) for count in (0, 1, 2, 4, 7, 16)]
    print(json.dumps(dict(cases=cases, boundary_trials=boundary_trials(), extra_generative_calls=0,
                          script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                          module_sha256=sha256(Path(bio.__file__).read_bytes()).hexdigest(),
                          model_sha256=bio.MODEL_SHA256,
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     indent=2, sort_keys=True))
