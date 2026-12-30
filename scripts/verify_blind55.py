"""Offline second count of the BLIND55 projections, including paired changes.

Use the frozen rows and their SHA only. No call to a decoder, score(), project()
or recount(). Data outside the annotated historical role are not recoverable
from this file and are checked during the original inference.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

from scripts import blind55 as protocol


FREEZE = '295f6ca85d10425204d7f841743263a04d94cd8f64b00e296bad1489e173ddad'
GUARD = 'e730e3a29eecb987aa9c7e9ce4cde6003c3d95f201891a38b9e56ac84e1cf5c2'
ORIGINAL = protocol.FOLDER / 'BLIND55-guard.json'
FIELDS = ('candidates', 'events', 'eligible', 'pool', 'emitted')


def require(condition, detail):
    if not condition:
        raise ValueError('BLIND55 replay mismatch in ' + detail)


def read(path, digest):
    data = Path(path).read_bytes()
    require(sha256(data).hexdigest() == digest, 'file hash')
    return json.loads(data)


def edge_sets(row, obs):
    """Check the archived projection again before reducing it to sets."""
    turns = row['turns']

    def span(value, final):
        require(type(value) is list and len(value) == 3 and
                all(type(v) is int for v in value), 'span type')
        t, start, end = value
        require(0 <= t < len(turns) and (t == len(turns)-1) == final, 'turn')
        text = turns[t]['text'].encode('utf-16-le')
        require(0 <= start < end and 2*end <= len(text), 'bounds')
        text[2*start:2*end].decode('utf-16-le')
        return tuple(value)

    def pair(value):
        require(type(value) is list and len(value) == 2, 'edge')
        return span(value[0], True), span(value[1], False)

    require(obs.keys() == set(FIELDS), 'observation keys')
    values = []
    for key in FIELDS:
        project = pair if key in ('pool', 'emitted') else lambda p: span(p, True)
        require(type(obs[key]) is list, 'projection array')
        items = [project(v) for v in obs[key]]
        require(items == sorted(set(items)), 'order or duplicate')
        values.append(set(items))
    candidates, events, eligible, pool, emitted = values
    require(eligible <= events <= candidates and emitted <= pool, 'subset')
    for edges, allowed, cap in ((pool, candidates, 4), (emitted, events, 1)):
        counts = Counter(p for p, _ in edges)
        require(counts.keys() <= allowed and max(counts.values(), default=0) <= cap,
                'predicate or capacity')
    return values


def tally(rows, arm):
    counts, sets = defaultdict(Counter), defaultdict(set)
    require(len(arm['observations']) == len(rows), 'case count')
    for row, obs in zip(rows, arm['observations'], strict=True):
        family, positive = row['family'], row['positive']
        p, s = row['predicate'], row['source']
        candidates, events, eligible, pool, emitted = edge_sets(row, obs)
        target = p, s
        hit = positive and target in emitted
        wrong = {(q, a) for q, a in emitted if not positive or (q, a) != target}
        correct = hit and not wrong if positive else not emitted
        if correct:
            sets['positive_exact' if positive else 'negative_exact'].add(family)
        if hit:
            sets['hit'].add(family)
        if positive and target in pool:
            sets['covered'].add(family)
        sets['wrong'].update((family, positive, q, a) for q, a in wrong)
        sets['eligible'].update((family, positive, q) for q in eligible)
        sets['pool'].update((family, positive, q, a) for q, a in pool)
        sets['events'].update((family, positive, q) for q in events)
        sets['candidates'].update((family, positive, q) for q in candidates)
        cells = Counter(cases=1, gold=int(positive), hit=int(hit), predicted=len(emitted),
                        covered=int(positive and target in pool), offered=len(pool), exact=int(correct),
                        wrong=len(wrong), negative_alarm=int(not positive and not correct),
                        wrong_predicate=sum(q != p for q, _ in wrong),
                        wrong_source=sum(q == p for q, _ in wrong),
                        wrong_eligible=sum(q in eligible for q, _ in wrong))
        if p is None:
            cells.update(eventless=1, eventless_alarm=int(bool(events)))
        else:
            cells.update(annotated=1, proposed=int(p in candidates), selected=int(p in events))
        if positive:
            cells['reachable'] = int(p in events and target in pool)
            # Resolve the deepest stage reached, counting each reference once.
            levels = [p in candidates, p in events, target in pool, hit]
            stage = next((i for i, ok in enumerate(levels) if not ok), 4)
            cells['positive_' + ('no_predicate', 'not_selected', 'no_argument',
                                 'wrong_choice', 'hit')[stage]] = 1
        for key in ['all', row['role'], str(row['length']), row['group'], row['speaker'],
                    'positive' if positive else 'negative']:
            counts[key].update(cells)
    sets['both_exact'] = sets['positive_exact'] & sets['negative_exact']
    require({k: dict(group) for k, group in counts.items()} == arm['metrics'] and all(type(n) is int
            for group in arm['metrics'].values() for n in group.values()), 'metric recount')
    return sets


def difference(before, after):
    delta = {}
    for key in sorted(before.keys() | after.keys()):
        left, right = before.get(key, set()), after.get(key, set())
        delta[key] = dict(before=len(left), after=len(right),
                          gained=len(right - left), lost=len(left - right))
    return delta


def check(report, original, rows, candidate=None):
    names = {'guard'} if candidate is None else {'guard', 'candidate'}
    require(report['arms'].keys() == names and report['candidate'] == candidate, 'methods')
    require(report['freeze'] == FREEZE and report['calls'] == len(rows)*len(names)
            and type(report['generated']) is int and report['generated'] == 0, 'run metadata')
    for field in ('signature', 'observations', 'metrics'):
        require(report['arms']['guard'][field] == original['arms']['guard'][field],
                'guard ' + field)
    tables = {}
    for key, arm in report['arms'].items():
        times = arm['cpu_percentiles_ms']
        require(len(times) == 3 and sorted(times) == times and all(
                type(v) in (int, float) and isfinite(v) and v > 0
                for v in [*times, arm['cpu_dialogues_s'], report['peak_kib'],
                          report['guard_fit_cpu_ms']]), 'CPU measurements')
        require(re.fullmatch('[0-9a-f]{64}', arm['signature']), 'signature')
        tables[key] = tally(rows, arm)
    return difference(tables['guard'], tables.get('candidate', tables['guard']))


def verify(report=None, candidate=None):
    freeze = read(protocol.PIN, FREEZE)
    rows = list(protocol.cases())
    require(protocol.digest(rows) == freeze['rows'] and sha256(
            Path(protocol.__file__).read_bytes()).hexdigest() == freeze['script'], 'protocol')
    original = read(ORIGINAL, GUARD)
    return check(original if report is None else report, original, rows, candidate)


if __name__ == '__main__':
    print(json.dumps(verify(), sort_keys=True, indent=2))
