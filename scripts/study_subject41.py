"""Fit only on train, then replay the same local CPU candidate engine on dev."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import resource
from time import process_time_ns
from unittest.mock import patch

from s90_integrated.schema import utf16_offsets, validate_result
from s90_lanes.argument import link, subject
from s90_lanes.argument.api import predict_arguments
from s90_lanes.argument.corpus import load
from s90_lanes.crossturn.api import resolve
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import _seed_events, analyze_dialogue
from s90_lanes.predicate.api import predict_engine_candidates
from s90_lanes.ranking import fit
from scripts.audit_perspective41 import audit


def supplemental():
    contexts = ('', '我察觉', '他提到', '我问过邻居，', '灯灭时', '你注意到', '我发现')
    people = ('邻居', '她', '我的师傅', '你旁边的队长', '我', '小陆', '那位司机', '船长')
    clauses = (('着急', '起来', 'experiencer'), ('担心', '工期', 'experiencer'),
               ('推开', '木门', 'actor'), ('拿', '了钥匙', 'actor'))
    for index, prefix in enumerate(contexts):
        for number, person in enumerate(people):
            predicate, tail, role = clauses[(number + index) % len(clauses)]
            modifier = ('一直', '也', '', '今天')[(number + 2 * index) % 4]
            left = prefix + person + modifier
            text = left + predicate + tail + '。'
            offsets = utf16_offsets(text)
            event = dict(predicate=[0, offsets[len(left)], offsets[len(left + predicate)]],
                         roles={role: [0, offsets[len(prefix)], offsets[len(prefix + person)]]})
            yield dict(turns=[dict(speaker='speaker', text=text)], gold=dict(events=[event]))


def training(rows, *, states_only=False):
    for row in rows:
        turns = row['turns']
        candidates = predict_engine_candidates(turns)
        arguments = predict_arguments(turns, candidates)
        context = resolve(turns, _seed_events(candidates, arguments))
        scorer = link.scored_links if states_only else link.refine
        links = scorer(turns, candidates, arguments, context)
        gold = {tuple(event['predicate']): event.get('roles') or
                {item['role']: item['span'] for item in event.get('arguments', [])}
                for event in row['gold']['events']}
        for predicate, _, options in subject.groups(turns, candidates, links, states_only=states_only):
            if predicate in gold and options:
                yield [(features, int(gold[predicate].get(item['role']) == item['span']))
                       for item, features in options]


def train(samples, pairwise):
    vectors, labels = [], []
    for options in samples:
        for vector, label in options:
            vectors.append(vector)
            labels.append(label)
            if pairwise and label:
                for rival, correct in options:
                    if correct:
                        continue
                    delta = {key: vector.get(key, 0) - rival.get(key, 0) for key in vector | rival}
                    vectors.extend((delta, {key: -value for key, value in delta.items()}))
                    labels.extend((1, 0))
    if not 0 < sum(labels) < len(labels):
        raise ValueError('both subject classes required')
    model = fit(vectors, labels, positive_cost=1.)
    return model, dict(groups=len(samples), vectors=len(labels), positive=sum(labels))


def measure(rows, model=None, *, expand=True, states_only=False, margin=False):
    base = link.refine

    def variant(turns, candidates, arguments, context, **kwargs):
        if states_only:
            return base(turns, candidates, arguments, context, state_model=model, expand_subjects=expand,
                        subject_margin=margin, **kwargs)
        links = base(turns, candidates, arguments, context, **kwargs)
        if model is None:
            return links
        return subject.rerank(turns, candidates, links, model, expand=expand, states_only=states_only)

    outputs, times = [], []
    with patch.object(link, 'refine', variant):
        for row in rows:
            start = process_time_ns()
            output = analyze_dialogue(row['turns'], {'mode': 'candidate'})
            times.append((process_time_ns() - start) / 1e6)
            info = output['diagnostics']
            if (info['errors'] or info['input_mutations'] or info['selected'] != 'candidate'
                    or info['stages'] != dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')):
                raise RuntimeError('incomplete pipeline')
            validate_result(output, row['turns'])
            outputs.append(output)
        perspective = audit()['totals']
    metrics = score_all(rows, outputs)
    return dict(metrics=metrics, perspective41=perspective, links=sum(len(output['argument_candidates']) for output in outputs),
                calls=len(times), perspective_calls=perspective['dialogues'], generation_calls=0,
                first_ms=round(times[0], 4), cpu_ms={str(percent): round(sorted(times)[ceil(len(times) * percent / 100) - 1], 4)
                                                    for percent in (50, 95, 99)})


def run(model_output=None, *, states_only=False):
    start = process_time_ns()
    samples = list(training(read_rows('train') + load('train'), states_only=states_only))
    extra = list(training(supplemental(), states_only=states_only))
    report = dict(split='dev', states_only=states_only, preparation_cpu_ms=round((process_time_ns() - start) / 1e6, 4), arms={})
    rows = read_rows('dev')
    report['arms']['base'] = measure(rows)
    for name, examples, paired in [('point', samples, False), ('augmented', samples + extra, False),
                                   ('paired', samples + extra, True)]:
        start = process_time_ns()
        model, stats = train(examples, paired)
        payload = json.dumps(model, sort_keys=True, indent=2) + '\n'
        stats.update(cpu_ms=round((process_time_ns() - start) / 1e6, 4),
                     sha256=sha256(payload.encode()).hexdigest(), bytes=len(payload.encode()))
        if model_output and name == 'paired':
            model_output.write_text(payload, encoding='utf-8')
        report['arms'][name] = dict(train=stats, **measure(rows, model, states_only=states_only))
        if paired:
            report['arms']['no_expansion'] = measure(rows, model, expand=False, states_only=states_only)
    report['process_peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-output', type=Path)
    parser.add_argument('--states-only', action='store_true')
    args = parser.parse_args()
    result = run(args.model_output, states_only=args.states_only)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    for arm, details in result['arms'].items():
        metrics = details['metrics']
        print(arm, metrics['role_hit'], metrics['role_predicted'], metrics['role_f1'],
              metrics['by_domain']['daily']['role_f1'], metrics['argument_oracle_hit'],
              metrics['strict_complete_event_accuracy'], metrics['by_role']['experiencer'],
              details['perspective41']['exact_subject'], details['perspective41']['life']['all'])
