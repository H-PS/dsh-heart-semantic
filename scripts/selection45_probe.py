"""Fixed train/dev paths. Gold is read only to score the generated menus."""
from collections import Counter, defaultdict
import json
from math import ceil
from resource import RUSAGE_SELF, getrusage
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.eval.dataset import read_rows
from s90_lanes.predicate import api, competition, segments
from s90_lanes.ranking import coefficients
from scripts.type43_research import decode


def oracle(options, gold, retain):
    """Maximize exact TP without dropping an existing TP, then minimize FP."""
    return max((p for p in options if retain <= p), key=lambda p: (len(p & gold), -len(p - gold)))


def count_path(counts, pred, gold):
    counts.update(tp=len(pred & gold), fp=len(pred - gold), fn=len(gold - pred),
                  exact=int(pred == gold), multi_exact=int(len(gold) > 1 and pred == gold),
                  empty_error=int(not gold and bool(pred)))


def menus(turns, pool, model):
    covered = set()
    for members, paths in segments.lattice(turns, pool, prior=model['prior'], structure=model['structure']):
        if covered.intersection(members) or () not in paths or len(paths) > 256:
            raise ValueError('overlapping clauses or invalid paths')
        covered.update(members)
        # Match the existing insertion order on equal scores.
        def score(path):
            return sum(x * model['weights'].get(k, 0.) for k, x in paths[path].items())

        yield set(members), [set(p) for p in sorted(paths, key=score, reverse=True)]
    if covered != set(range(len(pool))):
        raise ValueError('outside-lattice candidates need separate handling')


def active(predictions):
    return {i for i, c in enumerate(predictions) if 'fusion:alternative' not in c['evidence']}


def selected(turns, ranked):
    with patch.object(api, 'predict_engine_candidates', lambda _: ranked):
        result, elapsed = decode(turns, 'installed', None)
    spans = {tuple(item['span']): i for i, item in enumerate(ranked)}
    output = {spans[tuple(event['predicate'])] for event in result['events']}
    if len(output) != len(result['events']) or output - active(ranked):
        raise RuntimeError('unexpected joint selection')
    return output, elapsed


def measure(split):
    if split not in ('train', 'dev'):
        raise ValueError('diagnostic uses train/dev only')
    rows = read_rows(split)
    summary = Counter(dialogues=len(rows))
    scores, times = defaultdict(Counter), defaultdict(list)
    model = coefficients('segments')
    start = process_time_ns()
    for row in rows:
        turns = row['turns']
        pool = api.predict_candidates(turns)
        prior = list(competition.compete(turns, pool, coefficients('competition')))
        ranked = {key: segments.rerank(turns, pool, prior, model, policy=key)
                  for key in ('empty', 'backoff', 'path')}
        choices = {key: active(pred) for key, pred in ranked.items()}
        partitions = list(menus(turns, pool, model))
        if split == 'dev':
            for key, pred in ranked.items():
                choices[key + '_joint'], elapsed = selected(turns, pred)
                times[key].append(elapsed)
        events = {tuple(e['predicate']): len(e['roles']) for e in row['gold']['events']}
        supported = {i: events[tuple(c['span'])] for i, c in enumerate(pool) if tuple(c['span']) in events}
        summary.update(gold=len(events), missing=len(events) - len(supported), candidates=len(pool))
        for members, order in partitions:
            gold = members.intersection(supported)
            base = choices['empty'] & members
            if order[0] != choices['path'] & members or base not in order:
                raise RuntimeError('selector drift')
            summary.update(clauses=1, paths=len(order), multi=int(len(gold) > 1), zero=int(not gold))
            summary['rank_' + str(order.index(gold) + 1)] += 1
            for key, indices in choices.items():
                count_path(scores[key], members & indices, gold)
            for k in (1, 2, 3, 5, 8):
                best = oracle([base] + order[:k], gold, base & gold)
                count_path(scores[f'oracle_{k}'], best, gold)
                scores[f'oracle_{k}']['new_role_support'] += sum(supported[i] for i in (best - base) & gold)
            if split == 'dev':
                before = gold & choices['empty_joint']
                after = gold & choices['backoff_joint']
                summary.update(gained=len(after - before), lost=len(before - after),
                               dropped=len(before - choices['backoff']),
                               dropped_multi=len(before - choices['backoff']) if len(gold) > 1 else 0,
                               dropped_rival=sum(any(competition._overlap(pool[i]['span'], pool[j]['span'])
                                                     for j in choices['backoff']) for i in before - choices['backoff']))
    elapsed = (process_time_ns() - start) / 1e6
    return dict(summary=summary, paths=scores, cpu_ms=round(elapsed, 3), generation_calls=0,
                downstream_calls=sum(map(len, times.values())),
                downstream_cpu_ms={k: [round(sorted(v)[ceil(len(v) * q) - 1], 3) for q in (.5, .95, .99)]
                                   for k, v in times.items()})


if __name__ == '__main__':
    data = {split: measure(split) for split in ('train', 'dev')}
    data['peak_kib'] = getrusage(RUSAGE_SELF).ru_maxrss
    print(json.dumps(data, indent=2, sort_keys=True))
