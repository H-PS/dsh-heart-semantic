"""Read-only dev study: python -B -m scripts.diagnose_selection11."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import resource
from statistics import median
from time import process_time_ns

from s90_lanes.argument.link import select_links
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint import api as joint
from s90_lanes.joint.aspect import is_adverbial
from s90_lanes.predicate.api import predict_candidates
from s90_lanes.predicate.competition import compete, vectors
from s90_lanes.ranking import coefficients, probability
from s90_lanes.research.spans import select_intervals


ROOT = Path(__file__).resolve().parents[1]
STAGES = ('pool', 'competition', 'decode', 'selected')
ARMS = ('decode', 'free50', 'free25', 'linked25', 'linked0', 'overlap25')
SCORED = ('events', 'candidates', 'argument_candidates', 'triples')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def manifest():
    paths = '''baselines/__init__.py baselines/s89_b/__init__.py baselines/s89_b/lattice.py
        s90_integrated/__init__.py s90_integrated/decoder.py s90_integrated/schema.py'''.split()
    modules = '''__init__.py argument/__init__.py argument/api.py argument/link.py
        argument/rank.py argument/spans.py argument/weights.json competition.json
        crossturn/__init__.py crossturn/api.py crossturn/controls.py eval/__init__.py eval/api.py
        eval/data/dev/rows.jsonl eval/dataset.py integration/__init__.py integration/api.py
        integration/views.py joint/__init__.py joint/api.py joint/aspect.py joint/scope.py
        predicate/__init__.py predicate/api.py predicate/competition.py predicate/data/__init__.py
        predicate/data/synthetic_dialogues.py predicate/features.py predicate/fusion.py
        predicate/model.py ranking.py research/__init__.py research/api.py research/core.py
        research/decoding.py research/spans.py role_rank.json'''.split()
    paths.extend('s90_lanes/' + name for name in modules)
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}


def overlaps(span, others):
    turn, start, end = span
    return any(turn == index and left < end and start < right for index, left, right in others)


@dataclass(frozen=True)
class Frame:
    span: tuple
    stage: str
    reason: str
    score: float
    anchored: bool
    adverbial: bool
    offered: frozenset
    linked: frozenset


def pairs(arguments):
    return frozenset((item['role'], tuple(item['span'])) for item in arguments)


def replay(turns, result):
    """Trace the pre-cap model and pre-boost joint gates without consulting labels."""
    audit = result['diagnostics']
    if (audit['errors'] or audit['missing_modules'] or audit['input_mutations']
            or audit['stages'] != dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')
            or audit['route_mode'] != 'candidate' or audit['selected'] != 'candidate'
            or audit['predicate_decoder'] != 'rank:competition' or audit['role_decoder'] != 'rank:role-v3'
            or audit['thresholds'] != {'predicate': .5, 'argument': .5}):
        raise RuntimeError('unexpected or degraded candidate route')
    raw = predict_candidates(turns)
    model = coefficients('competition')
    scores = {tuple(item['span']): probability(model, features)
              for item, features in zip(raw, vectors(turns, raw), strict=True)}
    anchors = {tuple(item['span']) for item in raw if 'fusion:alternative' not in item['evidence']}
    intervals = [dict(predicate=span, confidence=score) for span, score in scores.items()]
    winners = {item['predicate'] for item in select_intervals(intervals, .5)}
    ranked = list(compete(turns, raw, model))
    predicates, _ = joint._normalise_predicates(turns, ranked)
    selected = {tuple(event['predicate']): pairs(event['arguments']) for event in result['events']}
    rejected = {tuple(item['predicate']): item['reason'] for item in audit['rejected_predicates']}
    if (len(raw) != len(scores) or selected.keys() & rejected.keys()
            or selected.keys() | rejected.keys() != scores.keys()):
        raise RuntimeError('candidate partition changed')
    arguments = defaultdict(list)
    for item in result['argument_candidates']:
        arguments[tuple(item['predicate'])].append(item)
    frames = {}
    for prior, actual in zip(predicates, result['candidates'], strict=True):
        span = tuple(prior['predicate'])
        chosen, unused, _ = select_links(prior, arguments[span])
        support = joint._frame_confidence(prior, chosen, unused)
        confidence = prior['confidence']
        modifier = is_adverbial(turns, span)
        reason = ('below_joint_threshold' if min(confidence, support) < .5 else
                  'adverbial_context' if modifier else None)
        boosted = max(confidence, support) if reason is None else confidence
        if (actual['predicate'] != prior['predicate'] or actual['evidence'] != prior['evidence']
                or abs(actual['confidence'] - boosted) > 1e-6 or rejected.get(span) != reason
                or (span in selected and selected[span] != pairs(chosen))):
            raise RuntimeError('frame replay disagrees with candidate route')
        anchored = overlaps(span, anchors)
        if span in selected:
            stage, reason = 'selected', 'accepted'
        elif 'fusion:alternative' in prior['evidence']:
            stage = 'competition'
            gate = 'score' if scores[span] <= .5 else 'interval' if span not in winners else 'anchor'
            reason = gate + (':overlap' if anchored else ':free')
        else:
            stage = 'decode'
            if reason == 'below_joint_threshold':
                reason = 'prior' if confidence < .5 else 'support'
        frames[span] = Frame(span, stage, reason, scores[span], anchored, modifier,
                             pairs(arguments[span]), pairs(chosen))
    return frames


def additions(frames, arm):
    """Post-decode stress tests. Keep all live events and never seed new history."""
    if arm not in ARMS:
        raise ValueError('unknown arm')
    if arm == 'decode':
        return {span for span, frame in frames.items() if frame.stage == 'decode' and not frame.adverbial}
    live = {span for span, frame in frames.items() if frame.stage == 'selected'}
    threshold = {'free50': .5, 'linked0': 0.}.get(arm, .25)
    proposals = []
    for span, frame in frames.items():
        if frame.stage != 'competition' or frame.adverbial or frame.score <= threshold:
            continue
        if not arm.startswith('free') and not frame.linked:
            continue
        if arm != 'overlap25' and (frame.anchored or overlaps(span, live)):
            continue
        proposals.append(dict(predicate=span, confidence=frame.score))
    if arm != 'overlap25':
        proposals = select_intervals(proposals, threshold)
    return {item['predicate'] for item in proposals}


def project(result, frames, extra):
    events = list(result['events'])
    for span in sorted(extra):
        if frames[span].stage == 'selected':
            raise ValueError('cannot duplicate live event')
        roles = [dict(role=role, span=list(location)) for role, location in sorted(frames[span].linked)]
        events.append(dict(predicate=list(span), arguments=roles))
    return dict(events=events, candidates=result['candidates'], argument_candidates=result['argument_candidates'])


def event_counts(span, expected, frame):
    offered = frame.offered if frame else frozenset()
    linked = frame.linked if frame else frozenset()
    history = {pair for pair in expected if pair[1][0] < span[0]}
    extra = linked - expected
    return Counter(events=1, roles=len(expected), reachable=len(expected & offered),
                   linked=len(expected & linked), extra=len(extra), history=len(history),
                   h_reachable=len(history & offered), h_linked=len(history & linked),
                   h_extra=sum(location[0] < span[0] for _, location in extra),
                   complete=int(frame is not None and expected <= linked),
                   strict=int(frame is not None and expected == linked))


def table():
    return {name: Counter() for name in STAGES}


def breakdown(rows, scenes):
    total = table()
    domains, families = defaultdict(table), defaultdict(table)
    causes, history = defaultdict(Counter), defaultdict(Counter)
    for row, frames in zip(rows, scenes, strict=True):
        groups = total, domains[row['domain']], families[row['family']]
        for event in row['gold']['events']:
            span = tuple(event['predicate'])
            expected = {(role, tuple(location)) for role, location in event['roles'].items()}
            frame = frames.get(span)
            stage = frame.stage if frame else 'pool'
            counts = event_counts(span, expected, frame)
            for group in groups:
                group[stage].update(counts)
            if frame and stage != 'selected':
                causes[stage + ':' + frame.reason].update(counts)
            for role, location in expected:
                if location[0] < span[0]:
                    one = event_counts(span, {(role, location)}, frame)
                    history[role].update(gold=1, hit=one['linked'] if stage == 'selected' else 0)
                    if stage != 'selected':
                        history[role].update({stage: 1, 'reachable': one['reachable'], 'linked': one['linked']})
    return dict(total=total, domains=domains, families=families, causes=causes, history_roles=history)


def reconcile(total, metrics):
    selected = total['selected']
    missed = total['competition'] + total['decode']
    gold = selected + missed + total['pool']
    checks = dict(predicate_gold=gold['events'], predicate_hit=selected['events'], role_gold=gold['roles'],
                  role_hit=selected['linked'], historical_role_gold=gold['history'],
                  historical_role_hit=selected['h_linked'], argument_oracle_hit=gold['reachable'],
                  predicate_candidates_hit=gold['events'] - total['pool']['events'])
    buckets = dict(no_candidate=total['pool']['roles'], not_selected=missed['roles'],
                   no_argument=selected['roles'] - selected['reachable'],
                   wrong_choice=selected['reachable'] - selected['linked'])
    if buckets != metrics['role_misses'] or any(metrics[name] != count for name, count in checks.items()):
        raise RuntimeError('loss accounting disagrees with scorer')


def summary(metrics):
    fields = '''predicate_gold predicate_hit predicate_predicted predicate_f1 role_gold role_hit role_predicted
        role_precision role_recall role_f1 historical_role_gold historical_role_hit historical_role_predicted
        historical_role_precision historical_role_recall complete_event_accuracy strict_complete_event_accuracy
        negative_accuracy refusal_rate role_misses'''.split()
    return dict(daily_f1=metrics['by_domain']['daily']['role_f1'], **{key: metrics[key] for key in fields})


def timing(values):
    ordered = sorted(values)
    return [round(value / 1e6, 4) for value in (median(values), ordered[ceil(.95 * len(values)) - 1],
                                                ordered[ceil(.99 * len(values)) - 1])]


def diagnose():
    initial = manifest()
    rows = read_rows('dev')
    results, scenes = [], []
    controls, durations = defaultdict(list), defaultdict(list)
    start = process_time_ns()
    analyze_dialogue(rows[0]['turns'], {'mode': 'candidate'})
    cold = (process_time_ns() - start) / 1e6
    for row in rows:
        turns = row['turns']
        start = process_time_ns()
        result = analyze_dialogue(turns, {'mode': 'candidate'})
        durations['engine'].append(process_time_ns() - start)
        results.append(result)
        start = process_time_ns()
        frames = replay(turns, result)
        durations['replay'].append(process_time_ns() - start)
        scenes.append(frames)
        for arm in ARMS:
            start = process_time_ns()
            controls[arm].append(project(result, frames, additions(frames, arm)))
            durations[arm].append(process_time_ns() - start)
    metrics = score_all(rows, results)
    losses = breakdown(rows, scenes)
    reconcile(losses['total'], metrics)
    for row, frames, result in zip(rows, scenes, results, strict=True):
        gold = {tuple(event['predicate']) for event in row['gold']['events']}
        missed = {span for span in gold & frames.keys() if frames[span].stage != 'selected'}
        controls['oracle_add'].append(project(result, frames, missed))
    arms = {arm: summary(score_all(rows, projected)) for arm, projected in controls.items()}
    if manifest() != initial:
        raise RuntimeError('study inputs changed during execution')
    return dict(inputs=digest(initial), outputs=digest([{key: result[key] for key in SCORED} for result in results]),
                samples=len(rows), turns=metrics['turns'], candidates=sum(map(len, scenes)),
                arguments=sum(len(result['argument_candidates']) for result in results),
                baseline=summary(metrics), arms=arms, losses=losses, first_cpu_ms=round(cold, 4),
                cpu_ms={key: timing(values) for key, values in durations.items()},
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    print(json.dumps(diagnose(), ensure_ascii=False, indent=2, sort_keys=True))
