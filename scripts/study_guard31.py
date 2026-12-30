"""Train-family folds and dev only: can competing paths protect real predicates?"""
from collections import defaultdict
from functools import partial
from hashlib import sha256
from math import log
from pathlib import Path
from time import process_time_ns

import numpy as np

from scripts import research25 as study
from scripts import study_bio29 as prior


ARMS = ('reference', 'typed', 'weakest', 'forced')


def best_score(scores, tags, transitions, force=None):
    """Maximum legal score, optionally requiring one exact predicate [start,end)."""
    start, allowed = study.legal(tags)
    edges = np.where(allowed, transitions, -np.inf)
    emissions = scores.copy()
    emissions[0, ~start] = -np.inf
    if force is not None:
        left, right = force
        if not 0 <= left < right <= len(scores):
            raise ValueError('invalid predicate boundary')
        labels = np.asarray(tags)
        emissions[left, labels != 'BP'] = -np.inf
        emissions[left + 1:right, labels != 'IP'] = -np.inf
        if right < len(scores):
            emissions[right, labels == 'IP'] = -np.inf
    previous = emissions[0]
    for row in emissions[1:]:
        previous = row + (previous[:, None] + edges).max(axis=0)
    return float(previous.max())


def force_gap(turns, pool, model, span):
    encoder, tags, weights, bias, transitions = model
    turn, start, end = span
    offsets = study.utf16_offsets(turns[turn]['text'])
    indices = offsets.index(start), offsets.index(end)
    sequence = next(features for index, features in enumerate(study.features(turns, pool)) if index == turn)
    scores = encoder.transform(sequence) @ weights + bias
    return best_score(scores, tags, transitions) - best_score(scores, tags, transitions, indices)


def predict(turns, *, model, competition, segments, arm, decisions):
    pool = study.api.predict_candidates(turns)
    ranked = list(study.competition.compete(turns, pool, competition))
    original = study.segments.rerank(turns, pool, ranked, segments, policy='empty')
    if arm == 'reference':
        decisions.append({})
        return original
    decoded = list(study.decode(turns, pool, model))
    vetoes = prior.cuts(turns, study.active(original), decoded, 'typed')
    strengths = {span: strength for _, span, strength in decoded}
    scores = {tuple(item['span']): item['score'] for item in original}

    def protect(span, argument):
        score = scores[span]
        if arm == 'weakest':
            return score >= strengths[argument]
        if arm == 'forced':
            if score >= 1:
                return True
            odds = max(1., score / (1 - score))
            return log(odds) >= force_gap(turns, pool, model, span)
        if arm != 'typed':
            raise ValueError('unknown decision policy')
        return False

    excluded = {span: pair for span, pair in vetoes.items() if not protect(span, pair[1])}
    decisions.append(excluded)
    return [dict(item, score=min(item['score'], .45), evidence=[*item['evidence'], study.ALT])
            if tuple(item['span']) in excluded else item for item in original]


def evaluate(folds, *, installed=False):
    rows = []
    runs = defaultdict(lambda: ([], []))
    decisions = defaultdict(list)
    for fit, held in folds:
        prior.check_partition(fit, held)
        if installed and (fit, held) != study.datasets():
            raise ValueError('installed heads require train/dev')
        rows.extend(held)
        competition = study.coefficients('competition') if installed else study.competition.train(fit)
        segments = study.coefficients('segments') if installed else study.slots.train(study.slots.examples(fit))
        reference = partial(study.slots.routed, reference=competition, model=segments)
        weights = (study.coefficients('role_rank') if installed else
                   study.slots.train_heads(fit, reference)['binary_binary'])
        samples = [(row, list(study.features(row['turns'], study.api.predict_candidates(row['turns']))))
                   for row in fit]
        model = study.fit(samples, 'typed')
        for arm in ARMS:
            predictor = partial(predict, model=model, competition=competition, segments=segments,
                                arm=arm, decisions=decisions[arm])
            answers, timing = study.slots.evaluate(held, predictor, weights)
            runs[arm][0].extend(answers)
            runs[arm][1].extend(timing)
    return prior.analyze(rows, runs, decisions)


def inputs():
    files = study.inputs()
    for path in (Path(__file__), Path(prior.__file__)):
        files[str(path.resolve().relative_to(study.ROOT))] = sha256(path.read_bytes()).hexdigest()
    return files


def compare():
    before = inputs()
    started = process_time_ns()
    train, dev = study.datasets()
    isolation = prior.audit(train, dev)
    oof = evaluate(study.checked_splits(train))
    development = evaluate([(train, dev)], installed=True)
    if before != inputs():
        raise RuntimeError('input drift')
    return dict(inputs=before, isolation=isolation, oof=oof, dev=development, extra_generative_calls=0,
                cpu_ms=round((process_time_ns() - started) / 1e6, 2), peak_rss_kib=study.peak_rss_kib())


if __name__ == '__main__':
    print(study.encoded(compare()).decode(), end='')
