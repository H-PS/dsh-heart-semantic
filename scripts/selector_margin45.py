"""Train-only softmax-margin heads, with full four-stage comparisons on dev."""
from functools import partial
from hashlib import sha256
import json
from time import process_time_ns

from scripts import selector44 as study
from scripts.research_frame_v3 import manifest, verify_inputs
from scripts.research_segments11 import examples, train
from scripts.study_bio29 import check_partition
from s90_lanes.predicate import api, competition, segments
from s90_lanes.ranking import coefficients

LOSSES = {'mle': None, 'symmetric': (1., 1.), 'recall': (1., 2.), 'precision': (2., 1.)}
ALT = 'fusion:alternative'


def fit_models(sources):
    samples = {key: list(examples(batch)) for key, batch in sources.items()}
    for domain, batch in [('target', samples[study.TARGET]), ('pooled', sum(samples.values(), []))]:
        for label, penalty in LOSSES.items():
            start = process_time_ns()
            model = train(batch, margin=penalty)
            elapsed = round((process_time_ns() - start) / 1e6, 3)
            if domain == 'target' and penalty is None and model != coefficients('segments'):
                raise ValueError('unreproducible segment head')
            yield domain + '_' + label, model, elapsed


def prune(turns, pool, reference, model):
    """Only allow a nonempty strict subset of an existing multi-span decision.

    Keep every surviving score identical and preserve all empty-clause decisions.
    A path proposing a different boundary has no veto over the primary head.
    """
    output = list(reference)
    parts = []
    for text, bounds, members in segments._parts(turns, pool):
        if sum(ALT not in reference[i]['evidence'] for i in members) > 1:
            parts.append((text, bounds, members))
    if not parts:
        return output
    for indices, paths in segments._paths(turns, pool, parts, model['prior'], model['structure']):
        winner = set(segments.decide(paths, model['weights']))
        active = {i for i in indices if ALT not in reference[i]['evidence']}
        if winner and winner < active:
            for i in active - winner:
                item = reference[i]
                output[i] = dict(item, evidence=[*item['evidence'], ALT, 'rank:subset'],
                                 score=min(.45, item['score']))
    return output


def predict(turns, *, model, policy):
    pool = api.predict_candidates(turns)
    prior = list(competition.compete(turns, pool, coefficients('competition')))
    if policy == 'prune':
        base = segments.rerank(turns, pool, prior, coefficients('segments'), policy='empty')
        return prune(turns, pool, base, model)
    return segments.rerank(turns, pool, prior, model, policy=policy)


def run():
    fixed = manifest()
    sources = study.sources()
    dev = study.read_rows('dev')
    masked = [study.normalize(row, study.TARGET, i) for i, row in enumerate(dev)]
    checks = {domain: check_partition(rows, masked) for domain, rows in sources.items()}
    arms = {'reference': None}
    models = {}
    for name, model, elapsed in fit_models(sources):
        payload = json.dumps(model, sort_keys=True, ensure_ascii=False).encode()
        models[name] = dict(digest=sha256(payload).hexdigest(), bytes=len(payload), fit_cpu_ms=elapsed)
        for policy in ('path', 'backoff', 'prune'):
            arms[name + '_' + policy] = partial(predict, model=model, policy=policy)
    verify_inputs(fixed)
    return study.compare(dev, arms, fixed, checks=checks, losses=LOSSES, models=models)


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))
