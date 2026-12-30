"""Train-family cross-validation of same-slot versus independent argument links."""
from collections import defaultdict
from functools import partial
from hashlib import sha256
import json
from math import sqrt
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.argument import link
from s90_lanes.argument.api import predict_arguments
from s90_lanes.argument.corpus import load
from s90_lanes.crossturn.api import resolve
from s90_lanes.eval.dataset import fingerprints
from s90_lanes.integration.api import _seed_events, analyze_dialogue
from s90_lanes.predicate import api, competition, segments
from s90_lanes.ranking import fit
from scripts.research_frame_v3 import ROOT, check_route, datasets, manifest, peak_rss_kib, summarize
from scripts.research_path14 import splits
from scripts.research_segments11 import examples, train


BASE = ROOT / 'reports/s90-final/v3/SLOTS16-baseline.json'
METHODS = ('binary', 'equal', 'balanced', 'root')


def check_auxiliary(rows):
    """Do not silently reintroduce a held family from the auxiliary training corpus."""
    keys = {key for row in rows for key in fingerprints(row)}
    aux = load('train')
    for row in aux:
        for event in row['gold']['events']:
            event['roles'] = {a['role']: a['span'] for a in event['arguments']}
        if keys.intersection(fingerprints(row)):
            raise ValueError('auxiliary dialogue or frame overlap')
    return len(aux)


def examples_by_slot(rows, predictor, *, history):
    for index, row in enumerate(rows):
        turns = row['turns']
        candidates = predictor(turns)
        arguments = predict_arguments(turns, candidates)
        context = resolve(turns, _seed_events(candidates, arguments))
        gold = {}
        for event in row['gold']['events']:
            roles = event.get('roles')
            if roles is None:
                roles = {arg['role']: arg['span'] for arg in event['arguments']}
            gold[tuple(event['predicate'])] = roles
        for item, features in link.examples(turns, candidates, arguments, context):
            predicate = tuple(item['predicate'])
            if predicate not in gold or (history is not None and bool(features['history']) != history):
                continue
            role = item['role']
            target = gold[predicate].get(role) == item['span']
            yield (index, predicate, link._SLOTS[role]), features, int(target)


def fit_slots(samples, method):
    """One zero-score null per group. Compare link log odds against that null."""
    import numpy as np
    from scipy.optimize import minimize
    from sklearn.feature_extraction import DictVectorizer

    if method not in METHODS:
        raise ValueError('unknown slot method')
    if not samples:
        raise ValueError('empty slot samples')
    keys, features, labels = zip(*samples)
    positives = sum(labels)
    if not 0 < positives < len(labels):
        raise ValueError('need both link classes')
    ratio = (len(labels) - positives) / positives
    if method == 'binary':
        return fit(features, labels, ratio)
    slots = defaultdict(list)
    for key, vector, label in zip(keys, features, labels, strict=True):
        slots[key].append((vector, label))
    cost = {'equal': 1., 'balanced': ratio, 'root': sqrt(ratio)}[method]
    vectors, owners, starts, targets, costs = [], [], [], [], []
    for index, group in enumerate(slots.values()):
        hit = [position + 1 for position, (_, label) in enumerate(group) if label]
        if len(hit) > 1:
            raise ValueError('competing gold links in one slot')
        starts.append(len(vectors))
        targets.append(len(vectors) + (hit[0] if hit else 0))
        costs.append(cost if hit else 1.)
        owners.extend([index] * (len(group) + 1))
        vectors.append({})
        vectors.extend(dict(vector, bias=1.) for vector, _ in group)
    encoder = DictVectorizer()
    design = encoder.fit_transform(vectors)
    costs = np.asarray(costs)
    owners = np.asarray(owners)
    observed = design[targets].T @ costs

    def objective(weights):
        scores = design @ weights
        offset = np.maximum.reduceat(scores, starts)
        masses = np.exp(scores - offset[owners])
        totals = np.add.reduceat(masses, starts)
        likelihood = costs @ (offset + np.log(totals) - scores[targets])
        gradient = design.T @ (masses * (costs / totals)[owners]) - observed
        return likelihood + .5 * (weights @ weights) / .35, gradient + weights / .35

    result = minimize(objective, np.zeros(design.shape[1]), method='L-BFGS-B', jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return {key: round(float(value), 8) for key, value in zip(encoder.feature_names_, result.x, strict=True)}


def routed(turns, *, reference, model):
    pool = api.predict_candidates(turns)
    baseline = list(competition.compete(turns, pool, reference))
    return segments.rerank(turns, pool, baseline, model, policy='empty')


def train_heads(rows, predictor):
    local = list(examples_by_slot(rows + load('train'), api.predict_candidates, history=False))
    history = list(examples_by_slot(rows, predictor, history=True))
    options = {}
    for scope, samples in [('local', local), ('history', history)]:
        options[scope] = {method: fit_slots(samples, method) for method in METHODS}
    return {f'{current}_{past}': dict(local=options['local'][current], history=options['history'][past])
            for current in METHODS for past in METHODS if current == past or 'binary' in (current, past)}


def evaluate(rows, predictor, weights):
    results, durations = [], []
    def supply(name):
        if name != 'role_rank':
            raise ValueError('unexpected weight request')
        return weights

    with patch.object(api, 'predict_engine_candidates', predictor), patch.object(link, 'coefficients', supply):
        for row in rows:
            start = process_time_ns()
            result = analyze_dialogue(row['turns'], {'mode': 'candidate'})
            durations.append(process_time_ns() - start)
            check_route(result)
            results.append(result)
    return results, durations


def collect(rows, runs):
    reference = None
    report = {}
    for method, (results, durations) in runs.items():
        if len(rows) != len(results) or len(rows) != len(durations):
            raise ValueError('incomplete measurements')
        summary, family = summarize(rows, results, durations, reference)
        summary['role_gold'] = sum(len(e['roles']) for row in rows for e in row['gold']['events'])
        summary['history_gold'] = sum(a[0] < e['predicate'][0] for row in rows
                                      for e in row['gold']['events'] for a in e['roles'].values())
        summary['cpu_dialogues_s'] = round(1e9 * len(rows) / sum(durations), 2)
        reference = reference or family
        report[method] = summary
    return report


def inputs():
    files = manifest()
    for relative in ('s90_lanes/argument/data/train.tsv', 's90_lanes/argument/corpus.py',
                     'scripts/research_slots16.py', 'scripts/research_segments11.py', 'scripts/research_path14.py'):
        files[relative] = sha256((ROOT / relative).read_bytes()).hexdigest()
    return files


def compare():
    before = inputs()
    training, dev = datasets()
    aux = check_auxiliary(training + dev)
    fold_sizes = []
    training_order = []
    runs = defaultdict(lambda: ([], []))
    start = process_time_ns()
    for fit_rows, held in splits(training):
        fold_sizes.append(dict(fit=len(fit_rows), held=len(held), families=len({r['family'] for r in held})))
        predictor = partial(routed, reference=competition.train(fit_rows), model=train(examples(fit_rows)))
        models = train_heads(fit_rows, predictor)
        training_order.extend(held)
        for method, weights in models.items():
            results, durations = evaluate(held, predictor, weights)
            runs[method][0].extend(results)
            runs[method][1].extend(durations)
    if sorted(row['id'] for row in training_order) != sorted(row['id'] for row in training):
        raise RuntimeError('incomplete validation')
    folds = collect(training_order, runs)
    fold_ms = round((process_time_ns() - start) / 1e6, 2)
    start = process_time_ns()
    models = train_heads(training, api.predict_engine_candidates)
    fit_ms = round((process_time_ns() - start) / 1e6, 2)
    if models['binary_binary'] != link.train():
        raise ValueError('grouping changed the binary training baseline')
    if sha256(BASE.read_bytes()).hexdigest() != '4ea1955d78c1ef4278453c21b6c4ff6f63d96f1563dcd910be0c80aa74e12055':
        raise ValueError('changed pre-retraining baseline')
    models = {'f63d8bc': json.loads(BASE.read_bytes()), **models}
    results = collect(dev, {name: evaluate(dev, api.predict_engine_candidates, weights)
                            for name, weights in models.items()})
    digests = {name: sha256((json.dumps(weights, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()).hexdigest()
               for name, weights in models.items()}
    if inputs() != before:
        raise RuntimeError('study inputs changed')
    return dict(inputs=before, folds=fold_sizes, auxiliary_train=aux, fold_ms=fold_ms, fit_ms=fit_ms,
                peak_rss_kib=peak_rss_kib(), extra_generative_calls=0,
                weights=digests, train_oof=folds, dev=results)


if __name__ == '__main__':
    print(json.dumps(compare(), indent=2, sort_keys=True))
