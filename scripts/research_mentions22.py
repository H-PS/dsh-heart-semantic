"""Learn source proposals on train, evaluate bounded role alternatives on dev."""
from collections import Counter, defaultdict
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.argument import link, mentions
from s90_lanes.argument.api import predict_arguments
from s90_lanes.crossturn.api import resolve
from s90_lanes.integration.api import _seed_events
from s90_lanes.predicate import api
from scripts import research_slots16 as slots
from scripts.research_frame_v3 import datasets, peak_rss_kib
from scripts.research_links18 import encoded
from scripts import study_history22 as history
from scripts.research_v3 import gold, key


def prepare(rows, predictor):
    for row in rows:
        turns = row['turns']
        pool = predictor(turns)
        args = predict_arguments(turns, pool)
        yield row, pool, args, resolve(turns, _seed_events(pool, args))


def train_links(scenes, extractor, *, method):
    group = []
    for index, (row, pool, args, context) in enumerate(scenes):
        targets = gold(row)
        known = {tuple(e['predicate']) for e in row['gold']['events']}
        for item, vec in extractor(row['turns'], pool, args, context):
            p, role, span = key(item)
            if p not in known or span[0] == p[0]:
                continue
            group.append(((index, p, link._SLOTS[role]), vec, int((p, role, span) in targets)))
    return slots.fit_slots(group, method)


def paired(rows, results, reference):
    counts = Counter()
    by_role = defaultdict(Counter)
    for row, result, base in zip(rows, results, reference, strict=True):
        expected = {k for k in gold(row) if k[0][0] > k[2][0]}
        def history(out, field):
            return {key(a) for a in out[field] if a['span'][0] < a['predicate'][0]}
        pool = history(result, 'argument_candidates')
        previous = history(base, 'argument_candidates')
        links = history(result, 'triples')
        original = history(base, 'triples')
        counts.update(available=len(expected & pool), pool=len(pool),
                      gained_pool=len((pool - previous) & expected),
                      lost_pool=len((previous - pool) & expected),
                      gained=len((links - original) & expected), lost=len((original - links) & expected),
                      added_fp=len(links - original - expected), removed_fp=len(original - links - expected))
        for field, edges in [('gold', expected), ('offered', expected & pool), ('pred', links), ('tp', expected & links)]:
            for p, role, s in edges:
                by_role[role][field] += 1
    return dict(counts, by_role=dict(by_role))


def evaluate(rows, predictor, weights, extractor):
    with patch.object(link, 'examples', extractor):
        return slots.evaluate(rows, predictor, weights)


def study(rows, held, predictor, local, reference, methods):
    scenes = list(prepare(rows, predictor))
    detector = mentions.train_detector(scenes)
    arms = {'reference': (reference, mentions._BASE)}
    for top, method in methods:
        extractor = mentions.extractor(detector, top)
        history = train_links(scenes, extractor, method=method)
        arms[f'top{top}_{method}'] = (dict(local=local, history=history), extractor)
    return detector, arms, {k: evaluate(held, predictor, *arm) for k, arm in arms.items()}


def report(rows, runs):
    stats = slots.collect(rows, runs)
    for name, (results, _) in runs.items():
        stats[name]['past'] = paired(rows, results, runs['reference'][0])
    return stats


def compare():
    before = history.inputs()
    training, dev = datasets()
    slots.check_auxiliary(training + dev)
    start = process_time_ns()
    reference = link.train()
    if history.digest(reference)["sha256"] != history.BASE:
        raise RuntimeError("retrained reference drift")
    detector, arms, runs = study(training, dev, api.predict_engine_candidates, reference['local'],
                                 reference, [(top, method) for top in (1, 2, 4)
                                             for method in ('binary', 'balanced', 'root')])
    if history.inputs() != before:
        raise RuntimeError('study inputs changed')
    return dict(dev=report(dev, runs), inputs=before, detector=history.digest(detector),
                models={name: history.digest(model) for name, (model, _) in arms.items()},
                cpu_ms=(process_time_ns() - start) / 1e6, peak_rss_kib=peak_rss_kib(), extra_generative_calls=0)


if __name__ == '__main__':
    print(encoded(compare()).decode(), end='')
