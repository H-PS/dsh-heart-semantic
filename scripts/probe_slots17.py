"""Independent fixed-event role audit on dev. Run python -B -m scripts.probe_slots17."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, fsum, isclose, log
from time import process_time_ns
from unittest.mock import patch

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from s90_lanes.argument import link
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue
from scripts.research_frame_v3 import ROOT, check_route, manifest, peak_rss_kib


def key(a):
    return a['role'], tuple(a['span'])


def conflicts(left, right):
    first, (t, x, y) = key(left)
    second, (u, a, b) = key(right)
    return (first == second or {first, second} == {'actor', 'experiencer'}
            or t == u and a < y and x < b)


def solve(options, utility):
    """Binary packing with an independent row for every pair of conflicts."""
    scores = np.array([utility(a) for a in options], dtype=float)
    if not len(scores):
        return set(), 0.
    edges = [pair for pair in combinations(range(len(options)), 2)
             if conflicts(*(options[i] for i in pair))]
    matrix = np.zeros((len(edges), len(options)))
    for row, (i, j) in enumerate(edges):
        matrix[row, [i, j]] = 1.
    optimum = milp(-scores, bounds=Bounds(0, 1), integrality=1,
                   constraints=LinearConstraint(matrix, -np.inf, 1),
                   options={'mip_rel_gap': 0.})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    selected = [a for a, bit in zip(options, optimum.x, strict=True) if bit > .5]
    if any(conflicts(a, b) for a, b in combinations(selected, 2)):
        raise RuntimeError('infeasible MILP assignment')
    return set(map(key, selected)), -float(optimum.fun)


def margin(a):
    return a['confidence'] - .5


def logit(a):
    p = min(1. - 1e-6, max(1e-6, a['confidence']))
    return log(p / (1. - p))


def quantiles(ns):
    return [round(sorted(ns)[ceil(len(ns) * q / 100) - 1] / 1e6, 5) for q in (50, 95, 99)]


def probe():
    before = manifest()
    weights = ROOT / 'reports/s90-final/v3/SLOTS16-baseline.json'
    if sha256(weights.read_bytes()).hexdigest() != '4ea1955d78c1ef4278453c21b6c4ff6f63d96f1563dcd910be0c80aa74e12055':
        raise RuntimeError('reference weights changed')
    dev = read_rows('dev')
    with patch.object(link, 'coefficients', return_value=json.loads(weights.read_bytes())):
        outputs = [analyze_dialogue(row['turns'], {'mode': 'candidate'}) for row in dev]
    for output in outputs:
        check_route(output)
    metrics = score_all(dev, outputs)
    if [metrics[name] for name in ('role_hit', 'role_predicted', 'role_gold', 'predicate_predicted')] != [268, 482, 440, 248]:
        raise RuntimeError('expected f63d8bc dev baseline')
    counts = Counter()
    strata = defaultdict(Counter)
    timings = defaultdict(list)
    # Warm up just the optimizer. No training, inference or labels involved.
    solve([dict(role='theme', span=[0, 0, 1], confidence=.6)], margin)
    for row, output in zip(dev, outputs, strict=True):
        targets = {tuple(e['predicate']): {(r, tuple(s)) for r, s in e['roles'].items()}
                   for e in row['gold']['events']}
        groups = defaultdict(list)
        for option in output['argument_candidates']:
            groups[tuple(option['predicate'])].append(option)
        for event in output['events']:
            p = tuple(event['predicate'])
            options = groups[p]
            positive = [a for a in options if margin(a) > 0]
            start = process_time_ns()
            chosen, _, _ = link.select_links(event, options)
            timings['dp'].append(process_time_ns() - start)
            live = set(map(key, chosen))
            if len(set(map(key, options))) != len(options) or live != set(map(key, event['arguments'])):
                raise RuntimeError('duplicate or replay mismatch')
            start = process_time_ns()
            replay, optimum = solve(positive, margin)
            timings['milp'].append(process_time_ns() - start)
            if not isclose(optimum, fsum(map(margin, chosen)), abs_tol=1e-8):
                raise RuntimeError('objective mismatch')
            alternative, _ = solve(positive, logit)
            # The following ceilings are diagnostic only. Never pass targets to the live decoder.
            truth = targets.get(p, set())
            reachable = [a for a in options if key(a) in truth]
            above = [a for a in reachable if margin(a) > 0]
            oracle, _ = solve(reachable, lambda _: 1.)
            restricted, _ = solve(above, lambda _: 1.)
            present, positive_set = set(map(key, reachable)), set(map(key, above))
            for role, span in truth:
                location = 'history' if span[0] < p[0] else 'local'
                label = ('absent' if (role, span) not in present else 'below_or_at_null'
                         if (role, span) not in positive_set else 'hit'
                         if (role, span) in live else 'competition')
                strata[location][label] += 1
            for _, span in live - truth:
                location = 'history' if span[0] < p[0] else 'local'
                strata[location]['wrong_predicate' if p not in targets else 'wrong_link'] += 1
            counts.update(events=1, candidates=len(options), above_null=len(positive),
                          tied_set_changes=int(replay != live), logit_changes=int(live != alternative),
                          selected_gold=len(truth), in_pool=len(reachable), above_gold=len(above),
                          oracle=len(oracle), restricted=len(restricted), false_pred_fp=len(live) if p not in targets else 0)
            for arm, links in [('live', live), ('logit', alternative)]:
                counts[arm + '_tp'] += len(links & truth)
                counts[arm + '_fp'] += len(links - truth)
                counts[arm + '_history_tp'] += sum(s[0] < p[0] for _, s in links & truth)
                counts[arm + '_history_fp'] += sum(s[0] < p[0] for _, s in links - truth)
    for field, value in [('live_tp', metrics['role_hit']), ('live_fp', metrics['role_predicted'] - metrics['role_hit']),
                         ('live_history_tp', metrics['historical_role_hit']),
                         ('live_history_fp', metrics['historical_role_predicted'] - metrics['historical_role_hit'])]:
        if counts[field] != value:
            raise RuntimeError('metric disagreement')
    if before != manifest():
        raise RuntimeError('inputs changed during audit')
    return dict(counts=counts, strata=strata,
                solver_cpu_ms_p50_p95_p99={name: quantiles(ns) for name, ns in timings.items()},
                peak_rss_kib=peak_rss_kib(), input_sha256=sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
                extra_generative_calls=0)


if __name__ == '__main__':
    print(json.dumps(probe(), sort_keys=True, indent=2))
