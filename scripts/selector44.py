"""Train-only multi-domain segment models and paired end-to-end development runs."""
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from math import ceil
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from baselines.s89_b.data import load as external
from s90_integrated.schema import utf16_offsets, validate_span
from s90_lanes.argument.corpus import load as argument
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.predicate import api, competition, segments
from s90_lanes.predicate.data import gold_spans
from s90_lanes.ranking import coefficients
from scripts.research_frame_v3 import manifest, verify_inputs
from scripts.research_path14 import changes
from scripts.research_segments11 import examples, train
from scripts.study_bio29 import check_partition
from scripts.type43_research import decode, family_effects


TARGET = 'target'
SEPARATOR = '|'


def normalize(row, domain, index):
    turns = row['turns']
    if domain == 'seed':
        offsets = [utf16_offsets(turn['text']) for turn in turns]
        spans = [[turn, offsets[turn][left], offsets[turn][right]] for turn, left, right in gold_spans(row)]
    else:
        spans = [event['predicate'] for event in row.get('gold', row)['events']]
    events = [dict(predicate=validate_span(span, turns), roles={}) for span in spans]
    return dict(row, id=row.get('id', f'{domain}-{index}'), gold=dict(events=events))


def sources():
    inputs = {TARGET: read_rows('train'), 'seed': api.load_split('train'),
              'argument': argument('train'), 'external': external('train')}
    return {domain: [normalize(row, domain, index) for index, row in enumerate(rows)]
            for domain, rows in inputs.items()}


def augment(domains, index, vector):
    """Duplicate a path vector into shared and corpus-specific coordinates."""
    prefix = domains[index] + SEPARATOR
    if any(SEPARATOR in key for key in vector):
        raise ValueError('reserved feature separator')
    return dict(vector, **{prefix + key: value for key, value in vector.items()})


def project(weights, domain):
    """Collapse private and shared coefficients for a single inference domain."""
    output = Counter()
    for name, weight in weights.items():
        owner, separator, key = name.partition(SEPARATOR)
        if not separator:
            output[name] += weight
        elif owner == domain:
            output[key] += weight
    return {key: round(weight, 8) for key, weight in output.items()}


def fit_models(samples, *, balanced=False):
    labels = [domain for domain, batch in samples.items() for _ in batch]
    full = [sample for batch in samples.values() for sample in batch]
    private = partial(augment, labels)
    plans = [('single', samples[TARGET], None, None), ('pooled', full, None, None),
             ('adapted', full, private, None)]
    if balanced:
        binary = [label == TARGET for label in labels]
        plans.extend([('balanced', full, None, binary), ('balanced_adapted', full, private, binary)])
    for name, batch, transform, domains in plans:
        start = process_time_ns()
        model = train(batch, augment=transform, domains=domains)
        if transform:
            model['weights'] = project(model['weights'], TARGET)
        elapsed = round((process_time_ns() - start) / 1e6, 3)
        yield name, model, elapsed


def predict(turns, model, policy):
    pool = api.predict_candidates(turns)
    prior = list(competition.compete(turns, pool, coefficients('competition')))
    return segments.rerank(turns, pool, prior, model, policy=policy)


def omissions(rows, results):
    buckets = Counter()
    for row, result in zip(rows, results, strict=True):
        selected = {tuple(event['predicate']) for event in result['events']}
        offered = {tuple(item['predicate']): item['evidence'] for item in result['candidates']}
        for event in row['gold']['events']:
            span = tuple(event['predicate'])
            if span in selected:
                continue
            if span not in offered:
                reason = 'unavailable'
            elif any(competition._overlap(span, rival) for rival in selected):
                reason = 'overlap'
            elif 'fusion:alternative' in offered[span]:
                reason = 'inactive'
            else:
                reason = 'joint'
            buckets[reason + '_predicates'] += 1
            buckets[reason + '_roles'] += len(event['roles'])
    return buckets


def evaluate(rows, results, reference, cpu, wall):
    for current, original in zip(results, reference, strict=True):
        if [item['predicate'] for item in current['candidates']] != [item['predicate'] for item in original['candidates']]:
            raise RuntimeError('proposal order or coverage changed')
    metrics = score_all(rows, results)
    summary = {key: metrics[key] for key in (
        'predicate_candidate_recall', 'predicate_hit', 'predicate_predicted', 'predicate_f1',
        'argument_oracle_coverage', 'role_hit', 'role_predicted', 'role_gold', 'role_f1', 'role_misses',
        'historical_role_hit', 'historical_role_predicted', 'historical_role_gold',
        'strict_complete_event_accuracy', 'complete_event_accuracy', 'source_accuracy', 'factuality_accuracy',
        'negated_f1', 'quoted_f1', 'hypothetical_f1', 'negative_accuracy', 'refusal_rate')}
    summary['domains'] = {key: value['role_f1'] for key, value in metrics['by_domain'].items()}
    summary['by_role'] = metrics['by_role']
    summary['omissions'] = omissions(rows, results)
    missed = metrics['role_misses']
    if sum(value for key, value in summary['omissions'].items() if key.endswith('_roles')) != (
            missed['no_candidate'] + missed['not_selected']):
        raise RuntimeError('omission ledger drift')
    summary['selection'] = changes(rows, reference, results)
    summary['families'] = family_effects(rows, results, reference)
    for label, values in [('cpu_ms', cpu), ('wall_ms', wall)]:
        summary[label] = [round(sorted(values)[ceil(len(values) * quantile) - 1], 3) for quantile in (.5, .95, .99)]
    summary['dialogues_per_second'] = round(1000 * len(rows) / sum(wall), 2)
    return summary


def run(*, balanced=False):
    fixed = manifest()
    train_rows = sources()
    dev = read_rows('dev')
    masked = [normalize(row, TARGET, index) for index, row in enumerate(dev)]
    checks = {domain: check_partition(rows, masked) for domain, rows in train_rows.items()}
    samples = {domain: list(examples(rows)) for domain, rows in train_rows.items()}
    inventory = {}
    for domain, batch in samples.items():
        support = sum(len(gold & {tuple(item['span']) for item in pool}) for _, pool, gold in batch)
        inventory[domain] = dict(rows=len(batch), gold=sum(len(gold) for _, _, gold in batch), supported=support,
                                 sha256=sha256(json.dumps(train_rows[domain], sort_keys=True).encode()).hexdigest())
    arms = {'reference': None}
    models = {}
    policies = ('empty', 'backoff', 'agree', 'union') if balanced else ('empty', 'backoff', 'path')
    for name, model, elapsed in fit_models(samples, balanced=balanced):
        if name == 'single' and model != coefficients('segments'):
            raise RuntimeError('original segment coefficients differ')
        payload = json.dumps(model, sort_keys=True, ensure_ascii=False).encode()
        models[name] = dict(digest=sha256(payload).hexdigest(), bytes=len(payload), fit_cpu_ms=elapsed)
        for policy in policies:
            arms[name + '_' + policy] = partial(predict, model=model, policy=policy)
    return compare(dev, arms, fixed, checks=checks, inventory=inventory, models=models)


def compare(dev, arms, fixed, **metadata):
    original = api.predict_engine_candidates
    names = list(arms)
    batches = {name: ([], [], []) for name in names}
    for index, row in enumerate(dev):
        offset = index % len(names)
        for name in names[offset:] + names[:offset]:
            results, cpu, wall = batches[name]
            with patch.object(api, 'predict_engine_candidates', arms[name] or original):
                start = perf_counter_ns()
                result, elapsed = decode(row['turns'], 'installed', None)
                wall.append((perf_counter_ns() - start) / 1e6)
            results.append(result)
            cpu.append(elapsed)
    baseline = batches['reference'][0]
    report = {name: evaluate(dev, results, baseline, cpu, wall) for name, (results, cpu, wall) in batches.items()}
    verify_inputs(fixed)
    return dict(development_only=True, engine=baseline[0]['engine_version'], generated=0, calls=len(names)*len(dev),
                dialogue_count=len(dev), peak_kib_shared=getrusage(RUSAGE_SELF).ru_maxrss, arms=report, **metadata)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--balanced', action='store_true')
    print(json.dumps(run(**vars(parser.parse_args())), ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))
