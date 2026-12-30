"""Window admission controls on synthetic ranked rows. No semantic model or corpus."""
from __future__ import annotations

from collections import Counter
from heapq import nlargest
from math import ceil
from random import Random
from resource import getrusage, RUSAGE_SELF
from time import process_time_ns
import json

WIDTH, CAP, PER_TURN = 50, 192, 8
POLICIES = ('credit', 'periodic', 'old', 'new', 'heap', 'reserve')
PROFILES = ('light', 'burst', 'dense', 'skew')


def periodic():
    """Smooth weighted round robin between four and three items per turn."""
    base, extra = divmod(CAP, WIDTH)
    balance = 0
    grants = []
    for _ in range(WIDTH):
        balance += extra
        up = 2 * balance >= WIDTH
        balance -= WIDTH * up
        grants.append(base + up)
    return tuple(grants)


GRANTS = periodic()


def allocate(policy, rows):
    """Return retained prefix lengths per visible row. Rows are sorted high to low."""
    if policy not in POLICIES:
        raise ValueError('unknown policy')
    first = max(0, len(rows) - WIDTH)
    window = rows[first:]
    demand = list(map(len, window))
    if policy == 'credit':
        # Control: WINDOW83 admission only, without scoring or context leakage.
        burst = 3 * PER_TURN
        result = []
        carry = 0
        for i in range(first - first % WIDTH, len(rows)):
            if not i % WIDTH:
                carry = 0 if i else burst
            issued = ((i + 1) * (CAP - burst)) // WIDTH - (i * (CAP - burst)) // WIDTH
            used = min(len(rows[i]), issued + carry)
            carry = min(burst, issued + carry - used)
            if i >= first:
                result.append(used)
        return result
    if policy == 'periodic':
        return [min(n, GRANTS[i % WIDTH]) for i, n in enumerate(demand, first)]
    if sum(demand) <= CAP:
        return demand
    if policy in ('old', 'new'):
        # Integer equal-weight max-min sharing. One incomplete layer at most.
        level = 1
        while sum(min(level, n) for n in demand) <= CAP:
            level += 1
        result = [min(level - 1, n) for n in demand]
        spare = CAP - sum(result)
        indices = range(len(window)) if policy == 'old' else reversed(range(len(window)))
        for i in indices:
            if not spare:
                break
            if demand[i] >= level:
                result[i] += 1
                spare -= 1
        return result
    # Score first. Older rows and better local ranks break ties deterministically.
    result = [int(policy == 'reserve' and n > 0) for n in demand]
    extras = ((score, -i, -j) for i, row in enumerate(window)
              for j, score in enumerate(row) if j >= result[i])
    selected = nlargest(CAP - sum(result), extras)
    for _, neg_i, _ in selected:
        result[-neg_i] += 1
    return result


def generate(profile, seed, length=112):
    """Produce ordered, position-independent scores and separate hidden relevance."""
    rng = Random(seed)
    scores, truth = [], []
    for t in range(length):
        bias = 0
        if profile == 'light':
            n = rng.choice((0, 1, 2, 3, 4, 5))
        elif profile == 'burst':
            n = 8 if (t + seed) % 24 < 12 else rng.choice((0, 1, 2))
        elif profile == 'dense':
            n = 8
        elif profile == 'skew':
            n = rng.choice((4, 6, 8))
            # Between-turn score shift unrelated to correctness.
            bias = 120 if (t + seed) % 3 else -120
        else:
            raise ValueError('unknown profile')
        annotated = []
        for _ in range(n):
            latent = rng.randrange(100)
            score = latent + rng.randint(-25, 25) + bias
            relevant = rng.randrange(100) < latent
            annotated.append((score, relevant))
        annotated.sort(key=lambda pair: -pair[0])
        scores.append(tuple(score for score, _ in annotated))
        truth.append(tuple(hit for _, hit in annotated))
    return scores, truth


def observations(policy, profile, seed):
    rows, truth = generate(profile, seed)
    previous = {}
    stats = dict(demand=0, kept=0, positives=0, hits=0, tails=0, starved=0, old=0,
                 rewritten=0, lost=0, past_hits=0, replaced=0, clipped=0, checks=0)
    for end in range(1, len(rows) + 1):
        first = max(0, end - WIDTH)
        counts = allocate(policy, rows[:end])
        if len(counts) != end - first or sum(counts) > CAP:
            raise AssertionError('budget')
        current = dict(enumerate(counts, first))
        for i, n in current.items():
            if not 0 <= n <= len(rows[i]):
                raise AssertionError('demand')
            stats['demand'] += len(rows[i])
            stats['kept'] += n
            stats['positives'] += sum(truth[i])
            stats['hits'] += sum(truth[i][:n])
            if i in previous:
                p = previous[i]
                stats['old'] += bool(p or n)
                stats['rewritten'] += p != n
                stats['past_hits'] += sum(truth[i][:p])
                stats['lost'] += sum(truth[i][n:p])
        stats['tails'] += bool(rows[end - 1])
        stats['starved'] += bool(rows[end - 1]) and not counts[-1]
        if first:
            suffix = rows[first:end]
            old = [()] * first
            full = [(0,) * PER_TURN] * first
            stats['checks'] += 1
            stats['replaced'] += any(allocate(policy, prior + suffix) != counts
                                     for prior in (old, full))
            stats['clipped'] += allocate(policy, suffix) != counts
        previous = current
    return stats


def benchmark(policy, seeds):
    # Timed input already sorted. No target labels, prefix construction or audit in timer.
    inputs = [generate(profile, seed)[0] for profile in PROFILES for seed in range(seeds)]
    for rows in inputs:
        allocate(policy, rows)
    micros = []
    for _ in range(8):
        for rows in inputs:
            start = process_time_ns()
            allocate(policy, rows)
            micros.append((process_time_ns() - start) / 1000)
    micros.sort()
    return {f'p{q}_us': micros[ceil(q * len(micros) / 100) - 1] for q in (50, 95, 99)}


def run(seeds=8):
    report = {}
    # Only the last 24 rows contain positives. The earlier 26 are false alarms.
    decoys = [(1,)] * 26 + [(2,) * PER_TURN] * 24
    for policy in POLICIES:
        groups = {}
        pooled = Counter()
        for profile in PROFILES:
            combined = Counter()
            for seed in range(seeds):
                combined.update(observations(policy, profile, seed))
            pooled.update(combined)
            groups[profile] = dict(combined)
        report[policy] = dict(groups=groups, pooled=dict(pooled), cpu=benchmark(policy, seeds),
                              decoy_hits=sum(allocate(policy, decoys)[-24:]))
    return dict(seeds=seeds, arms=report, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                generative_calls=0)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
