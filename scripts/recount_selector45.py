"""Independently replay both SELECT44/45 snapshots. Only train and dev are read."""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from s90_integrated.schema import ROLES, validate_result, validate_span
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.predicate import api, competition, segments
from s90_lanes.ranking import coefficients

ROOT = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3'
CONFIG = dict(mode='candidate', state_subjects=True, subject_types=True)
SNAPSHOTS = {
    'SELECT44-dev.json': '2db68eddd320e87d4cfdd973f4ebaddcd5660172cbaf7a14d6e23146f0e58b34',
    'SELECT45-balanced-dev.json': '937e4856b32dbb3bb1f096e269e9447106d29eb2d94fd4e49b3ee22eb43b46f9',
}
DEV = 'b634c460d3e461f361e8a00e1e9037ba8b25e1b4cb2ab9ef1405c1dc491cb278'
FLAGS = ('negated', 'quoted', 'hypothetical')
MISSES = ('no_candidate', 'not_selected', 'no_argument', 'wrong_choice')


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def rerank(turns, model, policy):
    pool = api.predict_candidates(turns)
    prior = list(competition.compete(turns, pool, coefficients('competition')))
    return segments.rerank(turns, pool, prior, model, policy=policy)


def controls():
    """Share only the training procedure. Scores and routing are reconstructed here."""
    from scripts.selector44 import fit_models, sources
    from scripts.research_segments11 import examples

    snapshots = [json.loads((ROOT / name).read_text(encoding='utf-8')) for name in SNAPSHOTS]
    if [digest(s) for s in snapshots] != list(SNAPSHOTS.values()):
        raise ValueError('source report mismatch')
    training = sources()
    for study in snapshots:
        if set(training) != set(study['inventory']) or any(
                sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() != study['inventory'][key]['sha256']
                for key, rows in training.items()):
            raise ValueError('training inventory mismatch')
    samples = {key: list(examples(rows)) for key, rows in training.items()}
    arms = {'reference': api.predict_engine_candidates}
    for name, model, _ in fit_models(samples, balanced=True):
        for study in snapshots:
            if name in study['models'] and digest(model) != study['models'][name]['digest']:
                raise ValueError('weight mismatch: ' + name)
        for policy in ('empty', 'agree', 'union', 'backoff', 'path'):
            key = name + '_' + policy
            if any(key in study['arms'] for study in snapshots):
                arms[key] = partial(rerank, model=model, policy=policy)
    if set(arms) != set().union(*(s['arms'] for s in snapshots)):
        raise ValueError('control coverage mismatch')
    return arms, snapshots


def infer(rows, selector):
    """One genuine four-stage call per dialogue. Record the raw pool before ranking."""
    predict = api.predict_candidates
    outputs = {}
    for row in rows:
        raw = []

        def trace(turns, **kwargs):
            proposal = predict(turns, **kwargs)
            raw.append(deepcopy(proposal))
            return proposal

        turns = deepcopy(row['turns'])
        with patch.object(api, 'predict_candidates', trace), patch.object(api, 'predict_engine_candidates', selector):
            out = analyze_dialogue(turns, CONFIG.copy())
        diag = out['diagnostics']
        if (len(raw) != 1 or diag['stages'] != dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')
                or diag['errors'] or diag['missing_modules'] or diag['selected'] != 'candidate' or turns != row['turns']
                or diag['input_mutations'] or diag['state_subjects']['status'] != 'RUN'
                or diag['subject_types']['status'] != 'RUN' or diag['role_decoder'] != 'rank:role-v3'):
            raise ValueError('incomplete or divergent route')
        validate_result(out, turns)
        inputs = [(p['span'], p['kind']) for p in raw[0]]
        published = [(p['predicate'], p['kind']) for p in out['candidates']]
        if inputs != published or len(set(tuple(x) for x, _ in inputs)) != len(inputs):
            raise ValueError('candidate geometry, kind or order changed')
        outputs[row['id']] = {k: out[k] for k in ('events', 'triples', 'argument_candidates', 'candidates',
                                                   'engine_version')}
        outputs[row['id']]['raw_sha256'] = digest(raw[0])
    return outputs


def triples(items, turns, pool):
    """Validate the exported pools too. validate_result checks event arguments only."""
    result = set()
    for x in items:
        p, role, span = tuple(validate_span(x['predicate'], turns)), x['role'], tuple(validate_span(x['span'], turns))
        if role not in ROLES or p not in pool or span[0] > p[0] or (p, role, span) in result:
            raise ValueError('invalid or duplicate argument')
        result.add((p, role, span))
    return result


def frames(events, *, gold=False):
    result = {}
    for event in events:
        p = tuple(event['predicate'])
        if p in result:
            raise ValueError('duplicate event')
        if gold:
            arguments = event['roles'].items()
        else:
            arguments = ((arg['role'], arg['span']) for arg in event['arguments'])
        result[p] = {(name, tuple(span)) for name, span in arguments}
        if not gold and len(result[p]) != len(event['arguments']):
            raise ValueError('duplicate event argument')
    return result


def sets(frame):
    roles = {(p, label, anchor) for p, args in frame.items() for label, anchor in args}
    return {'predicate': set(frame), 'role': roles,
            'historical_role': {item for item in roles if item[2][0] < item[0][0]}}


def attributes(gold, output, turns):
    """Score proposition attributes against all anchors, including unmatched positives."""
    def read(event, field):
        if field in event:
            return event[field]
        if field == 'quoted':
            return event.get('source') == 'reported'
        if field == 'factuality':
            return event.get('status')
        return None

    counts = Counter()
    for field in FLAGS + ('memory_eligible',):
        actual, predicted = ({tuple(e['predicate']) for e in events if read(e, field) is True}
                             for events in (gold, output))
        counts[field + '_hit'] = len(actual & predicted)
        counts[field + '_gold'] = len(actual)
        counts[field + '_predicted'] = len(predicted)
    observed = {tuple(e['predicate']): e for e in output}
    anchored = {p: tuple(validate_span(event['source_span'], turns)) for p, event in observed.items()
                if event.get('source_span') is not None}
    counts['source_span_predicted'] = len(anchored)
    for event in gold:
        p = tuple(event['predicate'])
        candidate = observed.get(p, {})
        if 'source_span' in event:
            counts['source_span_gold'] += 1
            counts['source_span_hit'] += int(anchored.get(p) == tuple(validate_span(event['source_span'], turns)))
        for key in ('factuality', 'source'):
            truth, guess = read(event, key), read(candidate, key)
            if truth is not None:
                counts[key + '_gold'] += 1
                counts[key + '_hit'] += int(type(truth) is type(guess) and truth == guess)
    return counts


def overlaps(span, anchors):
    return any(turn == span[0] and start < span[2] and end > span[1] for turn, start, end in anchors)


def predicate_changes(gold, selected, previous, candidates):
    offered = {tuple(item['predicate']): item.get('evidence', ()) for item in candidates}
    counts = Counter()
    for span in selected - previous:
        action = 'replacement' if overlaps(span, previous) else 'new'
        counts[action + ('_tp' if span in gold else '_fp')] += 1
    for span in gold.keys() - selected:
        # A competing proposal rejected downstream cannot count as an overlapping final event.
        if span not in offered:
            reason = 'unavailable'
        elif overlaps(span, selected):
            reason = 'overlap'
        else:
            reason = 'inactive' if 'fusion:alternative' in offered[span] else 'joint'
        counts[reason + '_predicates'] += 1
        counts[reason + '_roles'] += len(gold[span])
    return counts


def score_pair(row, out, ref):
    """Count exact events per turn and pair changes using the original UTF-16 anchors."""
    gold = frames(row['gold']['events'], gold=True)
    expected = sets(gold)
    predictions = []
    geom = []
    if out.get('raw_sha256') != ref.get('raw_sha256') or out['engine_version'] != ref['engine_version']:
        raise ValueError('input pool or engine mismatch')
    for result in (out, ref):
        frame = frames(result['events'])
        predicted = sets(frame)
        candidates = [(tuple(validate_span(x['predicate'], row['turns'])), x['kind']) for x in result['candidates']]
        pool = {p for p, _ in candidates}
        if predicted['role'] != triples(result['triples'], row['turns'], pool):
            raise ValueError('unmatched event arguments and triples')
        if not predicted['predicate'] <= pool or len(pool) != len(candidates):
            raise ValueError('non-unique or missing predicate candidate')
        arguments = triples(result['argument_candidates'], row['turns'], pool)
        geom.append(candidates)
        correct = {p for p in gold if frame.get(p) == gold[p]}
        # Count a turn only if all its anchored frames match, including extra frames.
        incorrect = {p[0] for p in (set(gold) | set(frame)) - correct}
        predictions.append((frame, predicted, correct, incorrect, arguments))
    if geom[0] != geom[1]:
        raise ValueError('published predicate pool differs')
    (frame, new, strict, bad, args), (_, old, initial, prior_bad, _) = predictions
    covered = args & expected['role']
    daily = row['domain'] == 'daily'
    nonempty = {p[0] for p in gold}
    counts = Counter(
        dialogues=1, turns=len(row['turns']), correct_turns=len(row['turns']) - len(bad),
        turns_recovered=len(prior_bad - bad), turns_lost=len(bad - prior_bad),
        nonempty_turns=len(nonempty), correct_nonempty_turns=len(nonempty - bad),
        nonempty_recovered=len(nonempty & (prior_bad - bad)), nonempty_lost=len(nonempty & (bad - prior_bad)),
        exact_dialogues=int(not bad), negative=int(not gold), negative_ok=int(not gold and not frame),
        refused=int(bool(gold) and not frame), strict=len(strict),
        strict_gained=len(strict - initial), strict_lost=len(initial - strict),
        complete=sum(p in frame and gold[p] <= frame[p] for p in gold),
        candidate_count=len(pool), candidate_hit=len(pool & set(gold)),
        argument_count=len(args), oracle=len(covered), reachable=sum(p in frame for p, _, _ in covered),
        history_events=len({item[0] for item in expected['historical_role']}),
        history_events_hit=len({item[0] for item in expected['historical_role'] & new['historical_role']}),
        daily_role_hit=len(new['role'] & expected['role']) if daily else 0,
        daily_total=(len(new['role']) + len(expected['role'])) if daily else 0)
    counts.update(attributes(row['gold']['events'], out['events'], row['turns']))
    counts.update(predicate_changes(gold, new['predicate'], old['predicate'], out['candidates']))
    for name, truth in expected.items():
        actual, before = new[name], old[name]
        details = dict(gold=len(truth), predicted=len(actual), hit=len(truth & actual),
                       gained=len((actual - before) & truth), lost=len((before - actual) & truth),
                       added_fp=len(actual - before - truth), removed_fp=len(before - actual - truth))
        counts.update({name + '_' + k: v for k, v in details.items()})
        if name == 'predicate':
            continue
        counts.update({name + '_' + reason: 0 for reason in MISSES})
        for item in truth - actual:
            p = item[0]
            reason = ('no_candidate' if p not in pool else 'not_selected' if p not in frame else
                      'no_argument' if item not in args else 'wrong_choice')
            counts[name + '_' + reason] += 1
        counts[name + '_hits_outside_pool'] = len((truth & actual) - args)
    for change, newer, previous in (('gain', new, old), ('loss', old, new)):
        changed = (newer['role'] - previous['role']) & expected['role']
        counts['role_' + change + '_same_predicate'] = sum(p in previous['predicate'] for p, _, _ in changed)
    return counts


def ratio(n, d):
    return round(n / d, 6) if d else 0.


def family_comparison(groups):
    """Compare micro-F1 before rounding, both within families and after dropping each family."""
    def delta(counts):
        def f1(prefix):
            total = counts['role_gold'] + counts[prefix + 'predicted']
            return 2 * counts[prefix + 'hit'] / total if total else 0.

        return f1('role_') - f1('reference_')

    overall = sum(groups, Counter())
    margins = [delta(group) for group in groups]
    dropped = [delta(overall - group) for group in groups]
    return dict(families=len(groups), vs_state=dict(gain=sum(value > 0 for value in margins),
                                                   loss=sum(value < 0 for value in margins),
                                                   tied=margins.count(0)),
                leave_one_out_delta_f1=[round(min(dropped), 6), round(max(dropped), 6)])


def recount(rows, outputs, reference):
    """Accept maps from dev IDs to public results. Optional raw_sha256 must match in both."""
    ids = {row['id'] for row in rows}
    if not ids or len(ids) != len(rows) or ids != outputs.keys() or ids != reference.keys():
        raise ValueError('expected exactly one prediction per dev id')
    counts = Counter()
    by_family, by_domain, by_role = (defaultdict(Counter) for _ in range(3))
    for row in rows:
        current = outputs[row['id']]
        change = score_pair(row, current, reference[row['id']])
        counts.update(change)
        by_family[row['family']].update(change)
        by_domain[row['domain']].update(change)
        expected = sets(frames(row['gold']['events'], gold=True))['role']
        actual = sets(frames(current['events']))['role']
        before = sets(frames(reference[row['id']]['events']))['role']
        by_family[row['family']].update(reference_predicted=len(before), reference_hit=len(before & expected))
        for name, items in (('gold', expected), ('predicted', actual), ('hit', expected & actual)):
            for _, role, _ in items:
                by_role[role][name] += 1
    c = counts
    scores = dict(strict_complete_event_accuracy=ratio(c['strict'], c['predicate_gold']),
                  complete_event_accuracy=ratio(c['complete'], c['predicate_gold']),
                  turn_accuracy=ratio(c['correct_turns'], c['turns']),
                  negative_accuracy=ratio(c['negative_ok'], c['negative']),
                  refusal_rate=ratio(c['refused'], c['dialogues'] - c['negative']),
                  predicate_candidate_recall=ratio(c['candidate_hit'], c['predicate_gold']),
                  predicate_candidate_precision=ratio(c['candidate_hit'], c['candidate_count']),
                  mean_predicates_per_turn=ratio(c['candidate_count'], c['turns']),
                  mean_arguments_per_turn=ratio(c['argument_count'], c['turns']),
                  argument_oracle_coverage=ratio(c['oracle'], c['role_gold']),
                  source_span_accuracy=ratio(c['source_span_hit'], c['source_span_gold']),
                  historical_role_hit_rate=ratio(c['history_events_hit'], c['history_events']),
                  historical_wrong_reference_rate=ratio(c['historical_role_predicted'] - c['historical_role_hit'],
                                                        c['historical_role_predicted']),
                  daily_f1=ratio(2 * c['daily_role_hit'], c['daily_total']))
    for name in ('predicate', 'role', 'historical_role'):
        hits = c[name + '_hit']
        actual = c[name + '_predicted']
        truth = c[name + '_gold']
        scores[name + '_precision'] = ratio(hits, actual)
        scores[name + '_recall'] = ratio(hits, truth)
        scores[name + '_f1'] = ratio(2 * hits, truth + actual)
    for key in ('source', 'factuality'):
        scores[key + '_accuracy'] = ratio(c[key + '_hit'], c[key + '_gold'])
    for key in FLAGS + ('memory_eligible',):
        scores[key + '_f1'] = ratio(2 * c[key + '_hit'], c[key + '_gold'] + c[key + '_predicted'])
    shifts = {label: dict(Counter('gain' if f[left] > f[right] else 'loss' if f[left] < f[right] else 'tie'
                                 for f in by_family.values()))
              for label, left, right in (('exact_turns', 'turns_recovered', 'turns_lost'),
                                         ('role_hits', 'role_gained', 'role_lost'),
                                         ('strict', 'strict_gained', 'strict_lost'))}
    domains = {name: ratio(2 * count['role_hit'], count['role_gold'] + count['role_predicted'])
               for name, count in by_domain.items()}
    roles = {}
    for label in sorted(ROLES):
        hit, gold, predicted = (by_role[label][k] for k in ('hit', 'gold', 'predicted'))
        roles[label] = dict(hit=hit, gold=gold, predicted=predicted, precision=ratio(hit, predicted),
                            recall=ratio(hit, gold), f1=ratio(2 * hit, predicted + gold))
    return dict(counts=c, metrics=scores, family_net=shifts, families=family_comparison(by_family.values()),
                domains=domains, by_role=roles)


def compare(summary, published):
    flat = dict(summary['counts'], **summary['metrics'])
    keys = ['predicate_candidate_recall', 'argument_oracle_coverage', 'negative_accuracy', 'refusal_rate',
            'strict_complete_event_accuracy', 'complete_event_accuracy', 'role_gold', 'historical_role_gold']
    keys.extend(name + '_' + field for name in ('predicate', 'role', 'historical_role')
                for field in ('predicted', 'hit'))
    keys.extend(['predicate_f1', 'role_f1', 'source_accuracy', 'factuality_accuracy'])
    keys.extend(flag + '_f1' for flag in FLAGS)
    for key in keys:
        if published[key] != flat[key]:
            raise ValueError('score mismatch: ' + key)
    if published['domains'] != summary['domains'] or published['domains']['daily'] != flat['daily_f1']:
        raise ValueError('domain score mismatch')
    if published['by_role'] != summary['by_role']:
        raise ValueError('role breakdown mismatch')
    if published['families'] != summary['families']:
        raise ValueError('family comparison mismatch')
    if published['role_misses'] != {name: flat.get('role_' + name, 0) for name in MISSES}:
        raise ValueError('role miss mismatch')
    for name, key in (('lost_tp', 'predicate_lost'), ('removed_fp', 'predicate_removed_fp')):
        if published['selection'][name] != flat[key]:
            raise ValueError('incorrect selection removal')
    for key in ('new_tp', 'new_fp', 'replacement_tp', 'replacement_fp'):
        if published['selection'].get(key, 0) != flat.get(key, 0):
            raise ValueError('incorrect selection addition: ' + key)
    if Counter(published['omissions']) != Counter({reason + '_' + unit: flat.get(reason + '_' + unit, 0)
                                                  for reason in ('joint', 'overlap', 'inactive', 'unavailable')
                                                  for unit in ('predicates', 'roles')}):
        raise ValueError('predicate omission mismatch')


def main():
    arms, snapshots = controls()
    rows = read_rows('dev')
    if digest(rows) != DEV:
        raise ValueError('dev mismatch')
    baseline = infer(rows, arms.pop('reference'))
    records = {'reference': recount(rows, baseline, baseline)}
    for name, selector in arms.items():
        outputs = infer(rows, selector)
        if name == 'single_empty' and outputs != baseline:
            raise ValueError('reference prediction drift')
        records[name] = recount(rows, outputs, baseline)
    comparisons = 0
    versions = {item['engine_version'] for item in baseline.values()}
    for snapshot in snapshots:
        if (versions != {snapshot['engine']} or not snapshot['development_only'] or snapshot['dialogue_count'] != len(rows)
                or snapshot['generated'] != 0 or snapshot['calls'] != len(snapshot['arms']) * len(rows)):
            raise ValueError('run metadata mismatch')
        for name, entry in snapshot['arms'].items():
            compare(records[name], entry)
            comparisons += 1
    if records['reference'] != records['single_empty']:
        raise ValueError('reference control mismatch')
    return dict(dev_sha256=digest(rows), source_reports_sha256=[digest(s) for s in snapshots],
                raw_pool_sha256=digest({key: value['raw_sha256'] for key, value in baseline.items()}),
                families=len({r['family'] for r in rows}),
                dialogue_lengths=Counter(len(r['turns']) for r in rows),
                negative_families=len({r['family'] for r in rows if not r['gold']['events']}),
                engine=baseline[rows[0]['id']]['engine_version'],
                development_only=True, generated=0, calls=len(records) * len(rows),
                comparisons=comparisons, arms=records)


def save(report, path):
    """An interrupted rerun must never truncate an existing audit."""
    from tempfile import NamedTemporaryFile

    payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n'
    stream = NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true', help='atomically replace SELECT45-AUDIT.json after verification')
    if parser.parse_args().save:
        save(main(), ROOT / 'SELECT45-AUDIT.json')
    else:
        print(json.dumps(main(), sort_keys=True, indent=2, allow_nan=False))
