"""Offline train/dev sequence ablations. No engine changes or generated data."""
from collections import defaultdict
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from platform import python_version
from time import process_time_ns

import numpy as np
from scipy.optimize import minimize
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from s90_integrated.schema import utf16_offsets, validate_span
from s90_lanes.argument import link
from s90_lanes.predicate.bio_guard import features
from s90_lanes.predicate import api, competition, segments
from s90_lanes.ranking import coefficients
from scripts import research_slots16 as slots
from scripts.research_frame_v3 import ROOT, datasets, peak_rss_kib
from scripts.research_links18 import checked_splits, encoded
from scripts.research_mentions22 import report
from scripts.research_path14 import active, changes
from scripts.study_history22 import BASE, digest, inputs as previous_inputs

MODES = ('independent', 'predicate', 'pooled', 'typed')
ALT = 'fusion:alternative'


def inputs():
    files = previous_inputs()
    guard = 's90_lanes/predicate/bio_guard.py'
    files[guard] = sha256((ROOT / guard).read_bytes()).hexdigest()
    name = 'scripts/research25.py'
    files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def annotate(row, mode):
    """Local training spans only. Refuse ambiguous geometry, including broken UTF-16."""
    if mode not in MODES:
        raise ValueError('unknown labels')
    offsets = [{x: i for i, x in enumerate(utf16_offsets(t['text']))} for t in row['turns']]
    target = [['O'] * len(t['text']) for t in row['turns']]
    seen = set()
    for event in row['gold']['events']:
        turn = event['predicate'][0]
        for role, span in [('P', event['predicate']), *event['roles'].items()]:
            t, a, b = validate_span(span, row['turns'])
            if t > turn:
                raise ValueError('future argument')
            if t != turn or (role != 'P' and mode == 'predicate'):
                continue
            label = 'A' if role != 'P' and mode == 'pooled' else role
            key = (t, a, b, label)
            if key in seen:
                continue
            seen.add(key)
            start, end = offsets[t][a], offsets[t][b]
            for k in range(start, end):
                tag = ('B' if k == start else 'I') + label
                if target[t][k] != 'O':
                    raise ValueError('overlapping training spans')
                target[t][k] = tag
    return target


def legal(tags):
    start = np.array([tag[0] != 'I' for tag in tags])
    allowed = np.array([[new[0] != 'I' or (old != 'O' and old[1:] == new[1:])
                         for new in tags] for old in tags])
    return start, allowed


def objective(matrix, groups, tags, y, penalty=1.):
    """Linear-chain log Z and expected counts, batching positions across turns."""
    num = len(tags)
    start, allowed = legal(tags)
    truth = np.eye(num)[y]
    previous = np.concatenate([g[:len(h)] for g, h in zip(groups, groups[1:])]) if len(groups) > 1 else []
    current = np.concatenate(groups[1:]) if len(groups) > 1 else []
    if not start[y[groups[0]]].all() or not allowed[y[previous], y[current]].all():
        raise ValueError('invalid BIO training chain')
    observed = np.zeros((num, num))
    np.add.at(observed, (y[previous], y[current]), 1.)

    def value(weights):
        trans = weights[-num*num:].reshape(num, num)
        edge = np.exp(np.where(allowed, trans, -np.inf))
        scores = matrix @ weights[:-num*num].reshape(-1, num)
        # Do not scale the first position against unreachable high-scoring I tags.
        scores[np.ix_(groups[0], ~start)] = -np.inf
        maxima = scores.max(axis=1, keepdims=True)
        emission = np.exp(scores - maxima)
        alpha = emission.copy()
        scale = np.empty(len(y))
        for i, idx in enumerate(groups):
            if i:
                alpha[idx] *= alpha[groups[i-1][:len(idx)]] @ edge
            scale[idx] = alpha[idx].sum(axis=1)
            alpha[idx] /= scale[idx, None]
        loss = (np.log(scale).sum() + maxima.sum()
                - scores[np.arange(len(y)), y].sum() - np.sum(trans * observed))
        beta = np.ones_like(alpha)
        gradient = -observed
        for i in range(len(groups)-1, 0, -1):
            idx = groups[i]
            prev = groups[i-1][:len(idx)]
            suffix = emission[idx] * beta[idx] / scale[idx, None]
            gradient += (alpha[prev].T @ suffix) * edge
            beta[prev] = suffix @ edge.T
        local = matrix.T @ (alpha * beta - truth)
        return (loss + penalty / 2 * (weights @ weights),
                np.r_[local.ravel(), gradient.ravel()] + penalty * weights)
    return value


def fit(samples, mode):
    series = sorted(((x, y) for row, seq in samples for x, y in
                     zip(seq, annotate(row, mode), strict=True) if x), key=lambda p: -len(p[0]))
    vectorizer = DictVectorizer()
    design = vectorizer.fit_transform([f for x, _ in series for f in x])
    labels = [tag for _, tags in series for tag in tags]
    tags = sorted(set(labels))
    num = len(tags)
    y = np.array([tags.index(tag) for tag in labels])
    if mode == 'independent':
        model = LogisticRegression(max_iter=500, tol=1e-6, fit_intercept=False).fit(design, y)
        local, intercept, transition = model.coef_.T, model.intercept_, np.zeros((num, num))
        if num == 2:
            # sklearn stores binary log odds as one column. Restore both states for MAP.
            local = np.column_stack((np.zeros(len(local)), local[:, 0]))
            intercept = np.zeros(num)
    else:
        groups = defaultdict(list)
        for index, pos in enumerate(k for x, _ in series for k in range(len(x))):
            groups[pos].append(index)
        fun = objective(design, [np.asarray(a) for a in groups.values()], tags, y)
        model = minimize(fun, np.zeros((design.shape[1] + num) * num), method='L-BFGS-B', jac=True)
        if not model.success:
            raise RuntimeError(model.message)
        local = model.x[:-num*num].reshape(-1, num)
        transition = model.x[-num*num:].reshape(num, num)
        intercept = np.zeros(num)
    return vectorizer, tags, local, intercept, transition


def path(scores, tags, transition):
    """Constrained MAP and per-token max-marginal exclusion gaps."""
    start, allowed = legal(tags)
    edge = np.where(allowed, transition, -np.inf)
    left = scores.copy()
    left[0, ~start] = -np.inf
    back = np.zeros_like(scores, dtype=int)
    for k in range(1, len(scores)):
        options = left[k-1, :, None] + edge
        back[k] = options.argmax(axis=0)
        left[k] += options.max(axis=0)
    best = [int(left[-1].argmax())]
    margin = [0.] * len(scores)
    suffix = np.zeros(len(tags))
    for k in range(len(scores)-1, -1, -1):
        totals = left[k] + suffix
        j = best[-1]
        winning = totals[j]
        totals[j] = -np.inf
        margin[k] = float(winning - totals.max())
        if k:
            best.append(int(back[k, j]))
            suffix = (edge + (scores[k] + suffix)[None, :]).max(axis=1)
    return [tags[j] for j in reversed(best)], margin


def decode(turns, pool, model):
    vectorizer, tags, local, intercept, transition = model
    for t, seq in enumerate(features(turns, pool)):
        if not seq:
            continue
        pred, margin = path(vectorizer.transform(seq) @ local + intercept, tags, transition)
        offsets = utf16_offsets(turns[t]['text'])
        for k, tag in enumerate(pred):
            if not tag.startswith('B'):
                continue
            end = k + 1
            while end < len(pred) and pred[end] == 'I' + tag[1:]:
                end += 1
            gap = min(margin[k:end])
            yield tag[1:], (t, offsets[k], offsets[end]), float(1 / (1 + np.exp(-gap)))


def predict(turns, *, model, competition_model, path_model, policy):
    pool = api.predict_candidates(turns)
    prior = list(competition.compete(turns, pool, competition_model))
    original = segments.rerank(turns, pool, prior, path_model, policy='empty')
    if model is None:
        return original
    offers = {tuple(c['span']) for c in pool}
    decoded = list(decode(turns, pool, model))
    proposals = {s: p for role, s, p in decoded if role == 'P' and s in offers}
    if policy == 'replace':
        chosen = set(proposals)
    elif policy == 'union':
        chosen = set(proposals) | {s for s in active(original)
                                   if not any(competition._overlap(s, other) for other in proposals)}
    elif policy in ('add', 'veto', 'both'):
        chosen = active(original)
        if policy in ('veto', 'both'):
            # Only a second predicate confirmed by both selectors licenses a veto.
            agreed = {s[0] for s in chosen.intersection(proposals)}
            arguments = [s for role, s, _ in decoded if role != 'P' and s[0] in agreed]
            chosen = {s for s in chosen if not any(t == s[0] and a <= s[1] and s[2] <= b
                                                   for t, a, b in arguments)}
        proposals = {s: score for s, score in proposals.items() if policy != 'veto'
                     and not any(competition._overlap(s, other) for other in chosen)}
        chosen.update(proposals)
    else:
        raise ValueError('unknown policy')
    output = []
    for c in original:
        span = tuple(c['span'])
        evidence = [item for item in c['evidence'] if item != ALT] + ['study25:bio']
        score = max(c['score'], proposals.get(span, 0.))
        if span not in chosen:
            evidence.append(ALT)
            score = min(score, .45)
        output.append(dict(c, score=round(score, 6), evidence=evidence))
    return output


def run(rows, dev=False):
    start = process_time_ns()
    if dev:
        reference = coefficients('competition')
        path_model = coefficients('segments')
    else:
        reference = competition.train(rows)
        path_model = slots.train(slots.examples(rows))
    weights = link.train() if dev else slots.train_heads(rows, partial(
        slots.routed, reference=reference, model=path_model))['binary_binary']
    samples = [(r, list(features(r['turns'], api.predict_candidates(r['turns'])))) for r in rows]
    models = {}
    metrics = {'init_ms': round((process_time_ns() - start) / 1e6, 2),
               'rows': len(rows), 'families': len({r['family'] for r in rows}),
               'baseline': digest(weights), 'models': {}}
    for mode in MODES:
        start = process_time_ns()
        models[mode] = fit(samples, mode)
        vec, tags, local, intercept, transition = models[mode]
        payload = encoded([vec.feature_names_, tags, local.tolist(), intercept.tolist(), transition.tolist()])
        metrics['models'][mode] = dict(ms=round((process_time_ns() - start)/1e6, 2),
                                      labels=len(tags), features=len(vec.feature_names_),
                                      bytes=len(payload), sha256=sha256(payload).hexdigest())
    if dev and metrics['baseline']['sha256'] != BASE:
        raise RuntimeError('unexpected retrained reference')
    def evaluate(test, *, installed=False):
        if installed and not dev:
            raise ValueError('full-train heads cannot score held training folds')
        head = coefficients('role_rank') if installed else weights
        options = [('reference', None, None)] + [(k + '_' + policy, model, policy)
                for k, model in models.items() for policy in ('replace', 'union')]
        options.extend((name + '_' + policy, models[name], policy)
                       for name in ('pooled', 'typed') for policy in ('add', 'veto', 'both'))
        for name, model, policy in options:
            predictor = partial(predict, model=model, competition_model=reference,
                                path_model=path_model, policy=policy)
            if installed and name == 'reference':
                predictor = api.predict_engine_candidates
            yield name, slots.evaluate(test, predictor, head)
    return metrics, evaluate


def stats(rows, runs):
    summary = report(rows, runs)
    for name, (results, _) in runs.items():
        summary[name]['predicate_changes'] = changes(rows, runs['reference'][0], results)
        summary[name]['predicate_gold'] = sum(len(r['gold']['events']) for r in rows)
        summary[name]['predicate_offered'] = sum(
            len({tuple(c['predicate']) for c in output['candidates']}
                & {tuple(e['predicate']) for e in row['gold']['events']})
            for row, output in zip(rows, results, strict=True))
    return summary


def compare():
    before = inputs()
    training, dev = datasets()
    auxiliary = slots.check_auxiliary(training + dev)
    started = process_time_ns()
    held_order, folds = [], []
    scores = defaultdict(lambda: ([], []))
    for train, test in checked_splits(training):
        metrics, predict_fold = run(train)
        metrics['held_families'] = sorted({r['family'] for r in test})
        folds.append(metrics)
        held_order.extend(test)
        for name, (results, times) in predict_fold(test):
            scores[name][0].extend(results)
            scores[name][1].extend(times)
    oof = stats(held_order, scores)
    metrics, predict_all = run(training, dev=True)
    result = stats(dev, dict(predict_all(dev, installed=True)))
    retrained = stats(dev, dict(predict_all(dev)))
    if before != inputs():
        raise RuntimeError('study input drift')
    return dict(inputs=before, oof=oof, folds=folds, train=metrics, dev=result,
                dev_retrained=retrained, installed=digest(coefficients('role_rank')),
                auxiliary_train=auxiliary, python=python_version(),
                versions={name: version(name) for name in ('numpy', 'scipy', 'scikit-learn')},
                cpu_ms=round((process_time_ns()-started)/1e6, 2), peak_rss_kib=peak_rss_kib(),
                extra_generative_calls=0)


if __name__ == '__main__':
    print(encoded(compare()).decode(), end='')
