"""Read-only train/dev diagnostic: python -B -m scripts.research_support16."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil, fsum
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.argument.link import select_links
from s90_lanes.eval.api import score_all
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint.api import PREDICATE_THRESHOLD
from s90_lanes.joint.aspect import is_adverbial
from s90_lanes.predicate import api
from s90_lanes.predicate.competition import _overlap
from s90_lanes.predicate.segments import _parts
from scripts.research_frame_v3 import check_route, datasets, manifest, peak_rss_kib, verify_inputs


def competition_only(turns):
    # Keep the same validation, deep copies, and consumer assembly in both timings.
    with patch.object(api, 'predict_engine_candidates', api.predict_competition_candidates):
        result = analyze_dialogue(turns, {'mode': 'candidate'})
    check_route(result)
    if any('rank:segment' in item['evidence'] for item in result['candidates']):
        raise RuntimeError('segmented competition baseline')
    return result


def live(turns):
    result = analyze_dialogue(turns, {'mode': 'candidate'})
    check_route(result)
    if (result['engine_version'] != 's90-engine/1.4.0'
            or result['diagnostics']['segment_decoder'] != 'rank:segment-empty'):
        raise RuntimeError('expected 1.4.0 empty route')
    return result


def links(arguments):
    return frozenset((item['role'], tuple(item['span'])) for item in arguments)


def events(result):
    return {tuple(event['predicate']): links(event['arguments']) for event in result['events']}


@dataclass(frozen=True)
class Proposal:
    span: tuple
    stage: str
    prior: float
    pool: frozenset
    strong: frozenset
    chosen: frozenset
    gain: float
    replaces: tuple
    adverbial: bool


def proposals(turns, before, current):
    """Replay links for all spans, without changing seeds, context or emitted events."""
    previous = before['candidates']
    spans = [item['predicate'] for item in previous]
    if spans != [item['predicate'] for item in current['candidates']]:
        raise RuntimeError('predicate pool drift')
    stages = {}
    for _, _, members in _parts(turns, [{'span': span} for span in spans]):
        empty = all('fusion:alternative' in previous[index]['evidence'] for index in members)
        for index in members:
            stages[index] = 'empty' if empty else 'occupied'
    offered = defaultdict(list)
    for argument in current['argument_candidates']:
        offered[tuple(argument['predicate'])].append(argument)
    output = events(current)
    rejected = {tuple(item['predicate']): item['reason']
                for item in current['diagnostics']['rejected_predicates']}
    for index, candidate in enumerate(current['candidates']):
        span = tuple(candidate['predicate'])
        evidence = candidate['evidence']
        stage = stages.get(index, 'outside')
        if ('rank:segment' in evidence) != (stage == 'empty'):
            raise RuntimeError('segment evidence mismatch')
        options = offered[span]
        selected, _, _ = select_links(candidate, options)
        chosen = links(selected)
        if span in output:
            if chosen != output[span]:
                raise RuntimeError('live role replay mismatch')
            continue
        prior = candidate['confidence']
        if rejected[span] != 'below_joint_threshold':
            stage = rejected[span]
        elif 'fusion:alternative' not in evidence:
            stage = 'prior' if prior < PREDICATE_THRESHOLD else 'frame'
        yield Proposal(span, stage, prior, links(options),
                       links(item for item in options if item['confidence'] > .5), chosen,
                       fsum(item['joint_score'] - .5 for item in selected),
                       tuple(other for other in output if _overlap(span, other)),
                       is_adverbial(turns, span))


def counts(item, gold):
    truth = gold.get(item.span, set())
    history = {pair for pair in truth if pair[1][0] < item.span[0]}
    return Counter(proposals=1, gold_predicates=int(item.span in gold), roles=len(truth),
                   pool=len(truth & item.pool), strong=len(truth & item.strong),
                   frozen=len(truth & item.chosen), history=len(history),
                   history_pool=len(history & item.pool), history_frozen=len(history & item.chosen),
                   wrong_on_gold=len(item.chosen - truth) if item.span in gold else 0)


def shortlist(items, allow_swap):
    by_turn = defaultdict(list)
    for item in items:
        if item.chosen and not item.adverbial and (allow_swap or not item.replaces):
            by_turn[item.span[0]].append(item)
    for group in by_turn.values():
        prior = min(group, key=lambda item: (-item.prior, item.span))
        support = min(group, key=lambda item: (-item.gain, -item.prior, item.span))
        yield group, {'prior': prior, 'support': support}


def exchange(item, gold, output):
    correct = len(item.chosen & gold.get(item.span, set()))
    lost = sum(len(output[span] & gold.get(span, set())) for span in item.replaces)
    removed = sum(len(output[span]) for span in item.replaces)
    return Counter(offers=1, predicate_hits=int(item.span in gold), added_tp=correct,
                   added_fp=len(item.chosen) - correct, lost_tp=lost, removed_fp=removed - lost,
                   net_tp=correct - lost)


def inspect(rows, baseline, live_results):
    buckets, probes = defaultdict(Counter), defaultdict(Counter)
    transition, total = Counter(), Counter()
    for row, before, current in zip(rows, baseline, live_results, strict=True):
        items = list(proposals(row['turns'], before, current))
        old, output = events(before), events(current)
        gold = {tuple(event['predicate']): {(role, tuple(span)) for role, span in event['roles'].items()}
                for event in row['gold']['events']}
        pool = {tuple(item['predicate']) for item in current['candidates']}
        for span in (gold.keys() & pool) - old.keys():
            if span not in output:
                transition['not_selected'] += len(gold[span])
                continue
            offered = links(item for item in current['argument_candidates'] if tuple(item['predicate']) == span)
            transition.update(hit=len(gold[span] & output[span]), no_argument=len(gold[span] - offered),
                              wrong_choice=len((gold[span] & offered) - output[span]))
        for item in items:
            detail = counts(item, gold)
            buckets[item.stage + ('_swap' if item.replaces else '_free')].update(detail)
            total.update(detail)
        for mode in ('free', 'either'):
            for group, choices in shortlist(items, allow_swap=mode == 'either'):
                best = max(exchange(item, gold, output)['net_tp'] for item in group)
                probes[mode].update(eligible=len(group), turns=1, oracle_net_tp=max(0, best))
                for arm, choice in choices.items():
                    probes[mode + '_' + arm].update(exchange(choice, gold, output))
    return dict(old_not_selected=transition, buckets=buckets, total=total, top1=probes)


def summary(rows, results):
    metrics = score_all(rows, results)
    fields = ('samples', 'turns', 'predicate_candidates_hit', 'predicate_candidate_precision',
              'candidate_pool_per_turn', 'argument_oracle_hit', 'role_misses', 'negative_accuracy',
              'refusal_rate', 'strict_complete_event_accuracy', 'source_accuracy', 'factuality_accuracy')
    report = {key: metrics[key] for key in fields}
    for name in ('predicate', 'role', 'historical_role'):
        report[name] = {key: metrics[name + '_' + key] for key in
                        ('hit', 'predicted', 'gold', 'precision', 'recall', 'f1')}
    report['domain_f1'] = {name: values['role_f1'] for name, values in metrics['by_domain'].items()}
    return report


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def run():
    inputs = manifest()
    train, dev = datasets()
    results, elapsed = defaultdict(list), defaultdict(list)
    start = process_time_ns()
    live(dev[0]['turns'])
    cold_ms = round((process_time_ns() - start) / 1e6, 4)
    arms = (('empty', live), ('competition', competition_only))
    for index, row in enumerate(dev):
        for name, predict in (arms if index % 2 == 0 else reversed(arms)):
            start = process_time_ns()
            results[name].append(predict(row['turns']))
            elapsed[name].append(process_time_ns() - start)
    arms = {name: summary(dev, outputs) for name, outputs in results.items()}
    start = process_time_ns()
    analysis = inspect(dev, results['competition'], results['empty'])
    analysis_ms = round((process_time_ns() - start) / 1e6, 3)
    if (sum(analysis['old_not_selected'].values()) != arms['competition']['role_misses']['not_selected']
            or analysis['total']['roles'] != arms['empty']['role_misses']['not_selected']):
        raise RuntimeError('miss attribution disagrees with scorer')
    verify_inputs(inputs)
    report = dict(inputs_sha256=digest(inputs), train_rows=len(train), extra_generative_calls=0,
                  train_families=len({row['family'] for row in train}),
                  dev_families=len({row['family'] for row in dev}), arms=arms, **analysis)
    cpu = {name: [round(sorted(times)[ceil(len(times) * pct / 100) - 1] / 1e6, 4)
                  for pct in (50, 95, 99)] for name, times in elapsed.items()}
    return dict(**report, study_sha256=digest(report), cpu_ms_p50_p95_p99=cpu,
                first_empty_ms=cold_ms,
                analysis_cpu_ms=analysis_ms, peak_rss_kib=peak_rss_kib())


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False))
