"""Cross-fitted predicate-aware role experiments. Offline train/dev only."""
import argparse
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.argument import link
from s90_lanes.argument.api import predict_arguments
from s90_lanes.argument.corpus import load
from s90_lanes.crossturn.api import resolve
from s90_lanes.eval.dataset import fingerprints
from s90_lanes.integration.api import _seed_events
from s90_lanes.predicate import api, competition, segments
from s90_lanes.ranking import fit
from scripts import research_slots16 as slots
from scripts.research_frame_v3 import ROOT, datasets, peak_rss_kib
from scripts.research_path14 import splits
from scripts.research_segments11 import examples, train


ORIGINAL = link.examples
METHODS = ('conditional', 'hard', 'shape', 'joint', 'pair')


def describe(turns, candidates):
    layout = {}
    for item, vector in zip(candidates, competition.vectors(turns, candidates), strict=True):
        layout[tuple(item['span'])] = vector
    for text, bounds, members in segments._parts(turns, candidates):
        for index, edges in members.items():
            key = tuple(candidates[index]['span'])
            layout[key] = segments._local(text, bounds, edges, layout[key], prior=True)
    return {key: {'pred:' + name: value for name, value in vector.items() if value}
            for key, vector in layout.items()}


def enriched(turns, candidates, arguments, context, *, expand=True):
    descriptors = describe(turns, candidates)
    for item, vector in ORIGINAL(turns, candidates, arguments, context, expand=expand):
        predicate = tuple(item['predicate'])
        features = descriptors[predicate]
        role = item['role']
        paired = {'pair:' + role + ':' + name: value for name, value in features.items()
                  if name.startswith(('pred:type:', 'pred:after:', 'pred:before:', 'pred:width:'))}
        yield item, vector | features | paired


def labeled(row, predictor, *, auxiliary=False):
    turns = row['turns']
    candidates = predictor(turns)
    arguments = predict_arguments(turns, candidates)
    context = resolve(turns, _seed_events(candidates, arguments))
    active = {tuple(item['span']) for item in candidates if 'fusion:alternative' not in item['evidence']}
    targets = {}
    for event in row['gold']['events']:
        roles = event['roles'] if not auxiliary else {arg['role']: arg['span'] for arg in event['arguments']}
        targets[tuple(event['predicate'])] = roles
    for item, features in enriched(turns, candidates, arguments, context):
        predicate = tuple(item['predicate'])
        if auxiliary and features['history']:
            continue
        if predicate not in targets and (auxiliary or predicate not in active):
            continue
        positive = targets.get(predicate, {}).get(item['role']) == item['span']
        yield features, int(positive), predicate not in targets


def predictor_for(rows):
    return partial(slots.routed, reference=competition.train(rows), model=train(examples(rows)))


def checked_splits(rows):
    expected = {row['id'] for row in rows}
    if len(expected) != len(rows):
        raise ValueError('duplicate dialogue')
    seen = set()
    for training, held in splits(rows):
        held_ids = {row['id'] for row in held}
        training_ids = {row['id'] for row in training}
        if (not held or not training or len(training) + len(held) != len(rows) or
                training_ids | held_ids != expected or seen & held_ids):
            raise ValueError('invalid fold partition')
        keys = {key for row in training for key in (row['family'], *fingerprints(row))}
        if any(keys.intersection((row['family'], *fingerprints(row))) for row in held):
            raise ValueError('fold overlap')
        seen.update(held_ids)
        yield training, held
    if seen != expected:
        raise ValueError('incomplete held coverage')


def cross_fit(rows):
    for training, held in checked_splits(rows):
        predictor = predictor_for(training)
        for row in held:
            yield from labeled(row, predictor)


def head(samples, method):
    if method not in METHODS:
        raise ValueError('unknown link experiment')
    include_negatives = method in ('hard', 'joint', 'pair')
    include_shape = method in ('shape', 'joint', 'pair')
    vectors, labels = [], []
    for features, label, hard in samples:
        if hard and not include_negatives:
            continue
        vectors.append({key: value for key, value in features.items()
                        if (include_shape or not key.startswith('pred:'))
                        and (method == 'pair' or not key.startswith('pair:'))})
        labels.append(label)
    positives = sum(labels)
    if not 0 < positives < len(labels):
        raise ValueError('missing link class')
    return fit(vectors, labels, (len(labels) - positives) / positives)


def models_for(rows, auxiliary):
    samples = list(cross_fit(rows)) + auxiliary
    models = {name: {} for name in METHODS}
    totals = {}
    for scope in ('local', 'history'):
        group = [item for item in samples if item[0]['history'] == (scope == 'history')]
        totals[scope] = dict(Counter('hard' if hard else 'positive' if label else 'negative'
                                     for _, label, hard in group))
        for method in METHODS:
            models[method][scope] = head(group, method)
    for method in ('joint', 'pair'):
        for scope in ('local', 'history'):
            models[method + '_' + scope] = dict(models['conditional'], **{scope: models[method][scope]})
    return models, totals


def encoded(weights):
    return (json.dumps(weights, sort_keys=True, indent=2, ensure_ascii=False) + '\n').encode()


def run(rows, predictor, models):
    for method, weights in models.items():
        extractor = enriched if any(name.startswith(('pred:', 'pair:')) for model in weights.values()
                                    for name in model) else ORIGINAL
        with patch.object(link, 'examples', extractor):
            yield method, slots.evaluate(rows, predictor, weights)


def inputs():
    files = slots.inputs()
    for name in ('scripts/research_links18.py', 'baselines/s89_b/lexicon.txt',
                 'reports/s90-final/v3/SLOTS16-baseline.json'):
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def compare(nested=False, emit=None):
    before = inputs()
    if before[str(slots.BASE.relative_to(ROOT))] != '4ea1955d78c1ef4278453c21b6c4ff6f63d96f1563dcd910be0c80aa74e12055':
        raise RuntimeError('changed reference weights')
    training, dev = datasets()
    slots.check_auxiliary(training + dev)
    start = process_time_ns()
    auxiliary = [sample for row in load('train') for sample in labeled(row, api.predict_candidates, auxiliary=True)]
    models, totals = models_for(training, auxiliary)
    if emit:
        if inputs() != before:
            raise RuntimeError('study inputs changed')
        return models[emit]
    train_ms = round((process_time_ns() - start) / 1e6, 3)
    models = {'f63d8bc': json.loads(slots.BASE.read_bytes()), 'retrain': link.train(), **models}
    results = slots.collect(dev, dict(run(dev, api.predict_engine_candidates, models)))
    if results['f63d8bc']['role_f1'] != .581345 or results['retrain']['role_f1'] != .585792:
        raise RuntimeError('changed reference route')
    report = dict(inputs=before, dev=results, training=totals, fit_cpu_ms=train_ms,
                  models={key: dict(bytes=len(encoded(model)), sha256=sha256(encoded(model)).hexdigest())
                          for key, model in models.items()}, extra_generative_calls=0)
    if nested:
        start = process_time_ns()
        order = []
        runs = defaultdict(lambda: ([], []))
        for fit_rows, held in checked_splits(training):
            predictor = predictor_for(fit_rows)
            models, _ = models_for(fit_rows, auxiliary)
            models = {'retrain': slots.train_heads(fit_rows, predictor)['binary_binary'], **models}
            order.extend(held)
            for method, (outputs, times) in run(held, predictor, models):
                runs[method][0].extend(outputs)
                runs[method][1].extend(times)
        if sorted(row['id'] for row in order) != sorted(row['id'] for row in training):
            raise RuntimeError('incomplete outer evaluation')
        report['train_oof'] = slots.collect(order, runs)
        report['nested_cpu_ms'] = round((process_time_ns() - start) / 1e6, 3)
    if inputs() != before:
        raise RuntimeError('study inputs changed')
    report['peak_rss_kib'] = peak_rss_kib()
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--nested', action='store_true')
    action.add_argument('--weights', choices=(*METHODS, 'joint_local', 'joint_history', 'pair_local', 'pair_history'))
    args = parser.parse_args()
    print(encoded(compare(args.nested, args.weights)).decode(), end='')
