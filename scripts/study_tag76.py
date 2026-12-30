"""Train four heads once and compare their selection policies on dev only."""
import json
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns

from scripts import tag76
from scripts.audit_modal66 import digest, latency
from s90_lanes.eval import api as scoring
from s90_lanes.eval.dataset import read_rows


def selected(rows, predictions):
    return {(row['id'], *event['predicate'])
            for row, result in zip(rows, predictions, strict=True) for event in result['events']}


def missed(rows, predictions):
    """Describe reachability before attempting to fill any unoccupied interval."""
    summary = defaultdict(Counter)
    for row, pred in zip(rows, predictions, strict=True):
        selected = {tuple(e['predicate']) for e in pred['events']}
        pool = {tuple(c['predicate']) for c in pred['candidates']}
        active = {tuple(c['predicate']) for c in pred['candidates']
                  if tag76.ALT not in c['evidence']}
        for event in row['gold']['events']:
            p = tuple(event['predicate'])
            if p in selected:
                continue
            if p not in pool:
                group = 'absent'
            elif p in active:
                group = 'rejected'
            elif any(tag76.competition._overlap(p, q) for q in active):
                group = 'overlap'
            else:
                group = 'gap'
            summary[group].update(predicates=1, roles=len(event['roles']))
    return dict(summary)


def _roles(result):
    return {(tuple(t['predicate']), t['role'], tuple(t['span'])) for t in result['triples']}


def impact(rows, baseline, predictions, metrics):
    """Paired changes, including effects on already selected events and family concentration."""
    groups = defaultdict(Counter)
    for row, old, new in zip(rows, baseline, predictions, strict=True):
        before, after = _roles(old), _roles(new)
        original = {tuple(e['predicate']): e for e in old['events']}
        current = {tuple(e['predicate']): e for e in new['events']}
        gold = {(tuple(e['predicate']), role, tuple(span)) for e in row['gold']['events']
                for role, span in e['roles'].items()}
        groups[row['family']].update(
            added_tp=len((after - before) & gold), lost_tp=len((before - after) & gold),
            added_fp=len(after - before - gold), lost_fp=len(before - after - gold),
            existing_changed=sum(original[p] != current[p] for p in original.keys() & current.keys()),
            before=len(before & gold), support=len(before) + len(gold))
    total = sum(groups.values(), Counter())
    hits = total['before'] + total['added_tp'] - total['lost_tp']
    support = total['support'] + total['added_tp'] + total['added_fp'] - total['lost_tp'] - total['lost_fp']
    if (hits != metrics['role_hit'] or support != metrics['role_gold'] + metrics['role_predicted']):
        raise ValueError('role counts disagree')
    deltas = []
    for group in groups.values():
        old_den = total['support'] - group['support']
        old_hits = total['before'] - group['before']
        new_den = support - group['support'] - group['added_tp'] - group['added_fp'] + group['lost_tp'] + group['lost_fp']
        new_hits = hits - group['before'] - group['added_tp'] + group['lost_tp']
        if old_den and new_den:
            deltas.append(round(2 * new_hits / new_den - 2 * old_hits / old_den, 6))
    return dict(totals=total, families=len(groups), changed={
        name: value for name, value in groups.items()
        if any(v for k, v in value.items() if k not in ('before', 'support'))},
        leave_one_dev_family_out=[min(deltas), max(deltas)] if deltas else [])


def comparison(rows, outputs, costs, probes):
    gold = selected(rows, [row['gold'] for row in rows])
    baseline = selected(rows, outputs['base'])
    report = {}
    for arm, predictions in outputs.items():
        spans = selected(rows, predictions)
        changes = Counter()
        for item in spans ^ baseline:
            operation = 'gain' if item in spans else 'loss'
            changes[operation + ('_gold' if item in gold else '_other')] += 1
        metrics = scoring.score_all(rows, predictions)
        domains = {name: entry['role_f1'] for name, entry in metrics.pop('by_domain').items()}
        report[arm] = dict(metrics=metrics, daily_f1=domains['daily'], domain_f1=domains,
                           changes=dict(changes), probes=probes[arm],
                           impact=impact(rows, outputs['base'], predictions, metrics),
                           predictions=digest(predictions), timing=latency(costs[arm]))
    return report


def study():
    from scripts.research64 import check_partitions
    train, dev = read_rows('train'), read_rows('dev')
    check_partitions((train, dev))
    inputs = dict(train=digest(train), dev=digest(dev))
    models, training = {}, {}
    for head in tag76.HEADS:
        start = process_time_ns()
        model = models[head] = tag76.train_model(train, head)
        training[head] = dict(cpu_ms=round((process_time_ns() - start) / 1e6, 3),
                              bytes=len(json.dumps(model, separators=(',', ':')).encode()),
                              sha256=digest(model), coefficients=len(model))
    outputs = {arm: [] for arm in tag76.ARMS}
    costs = {arm: [] for arm in tag76.ARMS}
    probes = {arm: Counter() for arm in tag76.ARMS}
    for index, row in enumerate(dev):
        shift = index % len(tag76.ARMS)
        for arm in tag76.ARMS[shift:] + tag76.ARMS[:shift]:
            model = models.get(tag76.head(arm))
            cpu, wall = process_time_ns(), perf_counter_ns()
            result = tag76.infer(row['turns'], model, arm, counts=probes[arm])
            costs[arm].append((process_time_ns() - cpu, perf_counter_ns() - wall, 1))
            outputs[arm].append(result)
    if inputs != dict(train=digest(train), dev=digest(dev)):
        raise RuntimeError('input mutation')
    files = [Path(name) for name in (__file__, tag76.__file__, scoring.__file__)]
    return dict(inputs=inputs, training=training, results=comparison(dev, outputs, costs, probes),
                files={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                baseline_misses=missed(dev, outputs['base']), config=tag76.peer73._CONFIG,
                python=python_version(), jieba=version('jieba'), sklearn=version('scikit-learn'),
                max_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, generative_calls=0)


if __name__ == '__main__':
    print(json.dumps(study(), sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2))
