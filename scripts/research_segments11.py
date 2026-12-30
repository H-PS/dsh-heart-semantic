"""Fit on train only; compare segment decisions through the complete dev route."""
from collections import defaultdict
import json
from math import ceil
import resource
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.eval.api import score_all
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.predicate.api import predict_candidates
from s90_lanes.predicate.competition import compete
from s90_lanes.predicate.segments import lattice, rerank
from s90_lanes.ranking import coefficients
from scripts.research_frame_v3 import check_route, datasets


def examples(rows):
    for row in rows:
        turns = row['turns']
        gold = {tuple(event['predicate']) for event in row['gold']['events']}
        yield turns, predict_candidates(turns), gold


def balanced_mass(domains):
    """Give each observed domain equal loss mass without rescaling the L2 term."""
    from collections import Counter

    sizes = Counter(domains)
    if len(sizes) < 2:
        raise ValueError('need at least two populated domains')
    share = len(domains) / len(sizes)
    return [share / sizes[domain] for domain in domains]


def path_costs(paths, truth, margin):
    """Loss augmentation on the reachable lattice, including the empty path."""
    from math import isfinite

    fp, fn = margin
    if any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in (fp, fn)):
        raise ValueError('invalid path cost')
    gold = set(truth)
    return [fp * len(set(path) - gold) + fn * len(gold.difference(path)) for path in paths]


def train(samples, *, prior=True, structure=True, augment=None, domains=None, margin=None):
    import numpy as np
    from scipy.optimize import minimize
    from sklearn.feature_extraction import DictVectorizer

    features, targets, groups, origins, penalties = [], [], [], [], []
    aligned = ((sample, None) for sample in samples) if domains is None else zip(samples, domains, strict=True)
    for sample_index, ((turns, pool, gold), origin) in enumerate(aligned):
        for indices, paths in lattice(turns, pool, prior=prior, structure=structure):
            origins.append(origin)
            truth = tuple(index for index in indices if tuple(pool[index]['span']) in gold)
            if truth not in paths:
                raise ValueError('conflicting positive spans')
            if margin is not None:
                penalties.extend(path_costs(paths, truth, margin))
            groups.extend([len(targets)] * len(paths))
            targets.append(len(features) + list(paths).index(truth))
            if augment is None:
                features.extend(paths.values())
            else:
                features.extend(augment(sample_index, vector) for vector in paths.values())
    encoder = DictVectorizer()
    design = encoder.fit_transform(features)
    start = np.flatnonzero(np.diff(groups, prepend=-1))
    if domains is None:
        costs = row_weights = 1.
        positive = np.asarray(design[targets].sum(axis=0)).ravel()
    else:
        costs = np.asarray(balanced_mass(origins))
        row_weights = costs[groups]
        positive = design[targets].T @ costs
    augmentation = np.asarray(penalties) if margin is not None else None

    def objective(weights):
        scores = design @ weights
        # The gold path has zero cost. Never add the training loss at inference.
        if augmentation is not None:
            scores += augmentation
        maxima = np.maximum.reduceat(scores, start)
        mass = np.exp(scores - maxima[groups])
        normalizers = np.add.reduceat(mass, start)
        loss = (costs * (maxima + np.log(normalizers) - scores[targets])).sum()
        gradient = design.T @ (row_weights * (mass / normalizers[groups])) - positive
        return loss + .5 * weights @ weights, gradient + weights

    result = minimize(objective, np.zeros(design.shape[1]), method='L-BFGS-B', jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    weights = {name: round(float(value), 8) for name, value in zip(encoder.feature_names_, result.x, strict=True)}
    return dict(prior=prior, structure=structure, weights=weights)


def predict(turns, model=None, policy='path'):
    pool = predict_candidates(turns)
    baseline = list(compete(turns, pool, coefficients('competition')))
    return baseline if model is None else rerank(turns, pool, baseline, model, policy=policy)


def trial(rows, model=None, policy='path', reference=None):
    results, times = [], []
    families = defaultdict(list)
    with patch('s90_lanes.predicate.api.predict_engine_candidates', lambda turns: predict(turns, model, policy)):
        for row in rows:
            start = process_time_ns()
            result = analyze_dialogue(row['turns'], {'mode': 'candidate'})
            times.append((process_time_ns() - start) / 1e6)
            check_route(result)
            results.append(result)
            families[row['family']].append((row, result))
    metrics = score_all(rows, results)
    family = {name: score_all(*map(list, zip(*items)))['role_f1'] for name, items in families.items()}
    reference = reference or family
    summary = {key: metrics[key] for key in (
        'predicate_candidates_hit', 'predicate_hit', 'predicate_predicted', 'argument_oracle_hit',
        'role_hit', 'role_predicted', 'role_f1', 'historical_role_hit', 'historical_role_predicted',
        'complete_event_accuracy', 'strict_complete_event_accuracy', 'negated_f1', 'quoted_f1',
        'hypothetical_f1', 'factuality_accuracy', 'refusal_rate', 'negative_accuracy', 'role_misses')}
    summary.update(domains={name: values['role_f1'] for name, values in metrics['by_domain'].items()},
                   up=sum(score > reference[name] for name, score in family.items()),
                   down=sum(score < reference[name] for name, score in family.items()),
                   cpu_ms=[round(sorted(times)[ceil(len(times)*percent/100)-1], 4) for percent in (50, 95, 99)])
    return summary, family


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', action='store_true', help='emit the train-only structured model')
    if parser.parse_args().weights:
        from s90_lanes.eval.dataset import read_rows
        print(json.dumps(train(examples(read_rows('train'))), ensure_ascii=False, sort_keys=True, indent=2))
        return
    training, dev = datasets()
    samples = list(examples(training))
    baseline, reference = trial(dev)
    report = dict(baseline=baseline)
    for prior, structure in ((True, False), (True, True), (False, True)):
        start = process_time_ns()
        model = train(samples, prior=prior, structure=structure)
        elapsed = (process_time_ns() - start) / 1e6
        for policy in ('path', 'backoff', 'empty', 'union', 'agree', 'anchor'):
            result, _ = trial(dev, model, policy, reference)
            result.update(fit_ms=round(elapsed, 3), coefficients=len(model['weights']))
            report[f'{int(prior)}{int(structure)}_{policy}'] = result
    report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
