"""Compare three score transforms using the same train-only state subject model on dev."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil, exp
from resource import getrusage, RUSAGE_SELF
from time import process_time_ns
from unittest.mock import patch

from scripts import audit_perspective41 as probe
from scripts import study_state42 as fit
from s90_integrated.schema import validate_result
from s90_lanes.argument import link, subject
from s90_lanes.argument.spans import predicate_kind
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration import analyze_dialogue


ARMS = ('null', 'margin', 'softmax')
PIN = 'b8f22db7a75f9ef30d03a8859e478c9577fde34a82a380be0378c6ea6b7a8c4a'


def normalized(model, choices, margin):
    """Softmax over all scored local subjects and an implicit zero-logit null."""
    values = [model['bias'] + sum(model.get(key, 0.) * value for key, value in features.items())
              for _, features in choices]
    peak = max([0., *values])
    terms = [exp(x - peak) for x in values]
    denominator = exp(-peak) + sum(terms)
    return [term / denominator for term in terms]


def stress():
    """Feed synthetic edge logits through the real slot solver, without constructing events."""
    pred = {'predicate': [0, 4, 6]}
    tests = {}
    for name, values in (('near', (1., .99)), ('tie', (1., 1.)),
                         ('three', (1., .6, .4)), ('large', (2000., 2000.))):
        result = tests[name] = {}
        edges = [(dict(pred, role='experiencer', span=[0, n, n + 1]), {'z': z})
                 for n, z in enumerate(values)]
        for arm in ARMS:
            transform = normalized if arm == 'softmax' else subject._scores
            scores = transform({'bias': 0., 'z': 1.}, edges, arm == 'margin')
            pool = [dict(edge, confidence=round(p, 6)) for (edge, _), p in zip(edges, scores, strict=True)]
            chosen, _, conflicts = link.select_links(pred, pool)
            result[arm] = 'conflict' if conflicts else 'winner' if chosen else 'empty'
        expected = 'winner' if name in ('near', 'three') else 'empty'
        probe.require(result == dict(null='conflict', margin=expected, softmax='empty'),
                      'score transform or slot solver changed')
    return tests


def decode(turns, model, arm):
    refine = link.refine

    def adjusted(*args, **kw):
        return refine(*args, **dict(kw, state_model=model, subject_margin=arm == 'margin'))

    transform = normalized if arm == 'softmax' else subject._scores
    inputs = [dict(turn) for turn in turns]
    with patch.object(link, 'refine', adjusted), patch.object(subject, '_scores', transform):
        start = process_time_ns()
        result = analyze_dialogue(inputs, probe.CONFIG.copy())
        cpu_ms = (process_time_ns() - start) / 1e6
    probe.require(inputs == turns, 'modified turns')
    probe.check_route(result)
    validate_result(result, turns)
    return result, cpu_ms


def group(event):
    role = 'experiencer'
    if role in event['roles']:
        location = 'local' if event['roles'][role][0] == event['predicate'][0] else 'history'
        return location + '_' + predicate_kind(event['predicate_text'])


def breakdown(rows, outputs):
    counts = Counter()
    for row, result in zip(rows, outputs, strict=True):
        offered = {tuple(c['predicate']) for c in result['candidates']}
        selected = {tuple(e['predicate']): e for e in result['events']}
        for event in row['gold']['events']:
            label = group(event)
            if label is None:
                continue
            key = tuple(event['predicate'])
            expected = ('experiencer', tuple(event['roles']['experiencer']))
            pool = [a for a in result['argument_candidates'] if tuple(a['predicate']) == key]
            matches = [a for a in pool if probe.binding(row['turns'], a, key) == expected]
            if key not in offered:
                status = 'missing_predicate'
            elif key not in selected:
                status = 'unselected_predicate'
            elif not matches:
                status = 'missing_link'
            elif not any(a['confidence'] > .5 for a in matches):
                status = 'below_gate'
            elif expected in {probe.binding(row['turns'], a, key) for a in selected[key]['arguments']}:
                status = 'correct'
            else:
                status = 'competition'
            counts[label + '/' + status] += 1
    return counts


def target(turns, row, result):
    obs = probe.score(turns, row, result)
    probe.require(not obs['competing_subjects'], 'subject exclusivity failed')
    predicate = probe.anchor(turns, row['predicate'])
    frame = next((e for e in result['events'] if tuple(e['predicate']) == predicate), {})
    plausible = sum(subject.STATE_MARKER in a['evidence'] and a['confidence'] > .5
                    for a in result['argument_candidates'] if tuple(a['predicate']) == predicate)
    return {**obs, 'multi_local': plausible > 1, 'unresolved': bool(frame.get('unresolved')),
            'empty': obs['selected'] and not obs['singleton_subject']}


def run():
    start = process_time_ns()
    model, training = fit.choice(fit.batches()[-1])
    report = dict(train=training, model_sha256=sha256(fit.payload(model)).hexdigest(),
                  prep_fit_cpu_ms=round((process_time_ns() - start) / 1e6, 3),
                  development_only=True, generation_calls=0, stress=stress(), arms={})
    probe.require(report['model_sha256'] == PIN, 'training digest drift')
    rows = read_rows('dev')
    report['eval_train_experiencer'] = Counter(group(e) for r in read_rows('train')
                                               for e in r['gold']['events'] if group(e))
    cases = [row for group_rows in probe.load_freeze()['groups'].values() for row in group_rows]
    observed = {arm: [] for arm in ARMS}
    outputs = {arm: [] for arm in ARMS}
    timings = {arm: [] for arm in ARMS}
    for idx, row in enumerate(rows + cases):
        is_eval = idx < len(rows)
        turns = (row['turns'] if is_eval else
                 [dict(speaker=s, text=t) for s, t in row['turns']])
        first = idx % len(ARMS)
        for arm in ARMS[first:] + ARMS[:first]:
            result, cpu_ms = decode(turns, model, arm)
            if is_eval:
                outputs[arm].append(result)
                timings[arm].append(cpu_ms)
            else:
                observed[arm].append(target(turns, row, result))
    for arm in ARMS:
        metrics = score_all(rows, outputs[arm])
        counts = probe.aggregate(observed[arm])
        times = sorted(timings[arm])
        transitions = Counter()
        for before, after in zip(observed['null'], observed[arm], strict=True):
            if before['unresolved'] and after['selected'] and not after['unresolved']:
                transitions['resolved'] += 1
                if after['life'] in ('tp', 'fp'):
                    transitions['life_' + after['life']] += 1
                if after['emotion'] in ('tp', 'fp'):
                    transitions['emotion_' + after['emotion']] += 1
        hits = sum(subject.STATE_MARKER in a['evidence'] for output in outputs[arm]
                   for a in output['argument_candidates'])
        probe.require(hits > 0, 'state subject experiment not active')
        report['arms'][arm] = dict(eval_calls=len(rows), perspective_calls=len(cases),
            eval_cpu_ms=[round(times[ceil(p * len(times)) - 1], 3) for p in (.5, .95, .99)],
            eval_marked_edges=hits, roles={k: metrics[k] for k in
                ('role_hit', 'role_predicted', 'role_f1', 'strict_complete_event_accuracy')},
            experiencer=breakdown(rows, outputs[arm]), changes=transitions,
            probe={k: counts[k] for k in ('selected', 'exact_subject', 'empty', 'multi_local', 'unresolved')},
            life=counts['life']['all'], emotion=counts['emotion']['all'])
    report['joint_process_peak_kib'] = getrusage(RUSAGE_SELF).ru_maxrss
    return report


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
