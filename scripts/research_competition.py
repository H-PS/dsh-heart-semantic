"""Compare fixed candidate sets through the full candidate pipeline on dev only."""
from __future__ import annotations

from collections import defaultdict
import json
import resource
from statistics import median
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.predicate.api import predict_candidates
from s90_lanes.predicate.competition import compete, train
from scripts.research_v3 import history_errors


def trial(rows, model=None, *, mode='model', reference=None):
    def predict(turns):
        pool = predict_candidates(turns, rerank=False)
        return list(compete(turns, pool, model, mode=mode)) if model else pool

    results, times = [], []
    groups = defaultdict(list)
    with patch('s90_lanes.predicate.api.predict_engine_candidates', predict):
        for row in rows:
            start = process_time_ns()
            result = analyze_dialogue(row['turns'], {'mode': 'candidate'})
            times.append((process_time_ns() - start) / 1e6)
            diagnostics = result['diagnostics']
            if diagnostics['errors'] or diagnostics.get('role_decoder') != 'rank:role-v3':
                raise RuntimeError('degraded candidate route')
            groups[row['family']].append((row, result))
            results.append(result)
    metrics = score_all(rows, results)
    family = {name: score_all(*map(list, zip(*items)))['role_f1'] for name, items in groups.items()}
    reference = reference or family
    summary = {key: metrics[key] for key in (
        'predicate_candidates_hit', 'predicate_hit', 'predicate_predicted', 'argument_oracle_hit',
        'role_hit', 'role_predicted', 'role_f1', 'historical_role_hit', 'historical_role_predicted',
        'complete_event_accuracy', 'strict_complete_event_accuracy', 'negated_f1', 'quoted_f1',
        'hypothetical_f1', 'factuality_accuracy', 'refusal_rate', 'negative_accuracy', 'role_misses')}
    summary.update(daily=metrics['by_domain']['daily']['role_f1'], history=history_errors(rows, results),
                   up=sum(score > reference[name] for name, score in family.items()),
                   down=sum(score < reference[name] for name, score in family.items()),
                   cpu_p50=round(median(times), 4), cpu_p95=round(sorted(times)[(95*len(times)-1)//100], 4))
    return summary, family


def main():
    training, dev = read_rows('train'), read_rows('dev')
    if {row['family'] for row in training} & {row['family'] for row in dev}:
        raise RuntimeError('train/dev family overlap')
    analyze_dialogue(dev[0]['turns'], {'mode': 'candidate'})
    baseline, reference = trial(dev)
    report = dict(fusion=baseline)
    for name in ('unary', 'pairwise'):
        start = process_time_ns()
        model = train(training, pairwise=name == 'pairwise')
        elapsed = (process_time_ns() - start) / 1e6
        for mode in ('model', 'blend', 'union', 'replace', 'conserve'):
            result, _ = trial(dev, model, mode=mode, reference=reference)
            result.update(fit_cpu_ms=round(elapsed, 4), features=len(model))
            report[name + '_' + mode] = result
    report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
