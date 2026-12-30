"""Exact dialogue-level evaluation, including missing predicates and negative turns."""

from collections import Counter

from link87.core import valid_span

from .data import ROLES


FLAGS = ('negated', 'quoted', 'hypothetical')


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def prf(counts, name):
    hits = counts[name + '.tp']
    predicted = counts[name + '.p']
    gold = counts[name + '.g']
    return dict(tp=hits, fp=predicted - hits, fn=gold - hits, precision=ratio(hits, predicted),
                recall=ratio(hits, gold), f1=ratio(2 * hits, predicted + gold))


def triples(events):
    return {(pred, role, tuple(span)) for pred, event in events.items() for role, span in event['roles'].items()}


def equal_frame(truth, output):
    return (all(truth[field] == output[field] for field in (*FLAGS, 'factuality', 'implicit'))
            and (not truth['implicit'] or truth['lemma'] == output.get('lemma'))
            and {key: tuple(value) for key, value in truth['roles'].items()} ==
            {key: tuple(value) for key, value in output['roles'].items()})


def measure(row, prediction, oracle):
    final = len(row['turns']) - 1
    gold = {tuple(event['predicate']): event for event in row['events']}
    output = {}
    for event in prediction['events']:
        predicate = tuple(event['predicate'])
        if not valid_span(row['turns'], predicate) or set(event['roles']) - set(ROLES):
            raise ValueError('invalid event')
        for span in event['roles'].values():
            if not valid_span(row['turns'], span) or span[0] > predicate[0]:
                raise ValueError('invalid or future role')
        if predicate[0] == final:
            if predicate in output:
                raise ValueError('duplicate predicate')
            output[predicate] = event
    if any(not valid_span(row['turns'], item['predicate']) for item in prediction['candidates']):
        raise ValueError('invalid predicate candidate')
    candidates = {tuple(item['predicate']) for item in prediction['candidates'] if item['predicate'][0] == final}
    if output.keys() - candidates:
        raise ValueError('output not licensed by candidates')
    counts = Counter(dialogues=1, turns=len(row['turns']), negative=int(not gold),
                     negative_ok=int(not gold and not output), refused=int(bool(gold) and not output))

    def compare(name, expected, actual):
        counts[name + '.tp'] = len(expected & actual)
        counts[name + '.g'] = len(expected)
        counts[name + '.p'] = len(actual)

    compare('candidate', gold.keys(), candidates)
    compare('predicate', gold.keys(), output.keys())
    expected, actual = triples(gold), triples(output)
    compare('role', expected, actual)
    for group in (*ROLES, 'legacy', 'history'):
        def subset(items):
            if group == 'history':
                return {item for item in items if item[2][0] < final}
            roles = ('actor', 'theme') if group == 'legacy' else (group,)
            return {item for item in items if item[1] in roles}
        compare(group, subset(expected), subset(actual))
    for flag in FLAGS:
        compare(flag, {key for key in gold if gold[key][flag]}, {key for key in output if output[key][flag]})
    for status in ('asserted', 'not_asserted', 'possible', 'unknown'):
        compare(status, {key for key in gold if gold[key]['factuality'] == status},
                {key for key in output if output[key]['factuality'] == status})
    for pred in gold.keys() & output.keys():
        counts['complete'] += int(equal_frame(gold[pred], output[pred]))
        counts['fact'] += int(gold[pred]['factuality'] == output[pred]['factuality'])
    counts['turn_ok'] = int(counts['complete'] == len(gold) == len(output))
    for pred, role, span in sorted(expected):
        if pred not in candidates:
            reason = 'no_candidate'
        elif pred not in output:
            reason = 'predicate_rejected'
        elif (pred, role, span) in actual:
            reason = 'hit'
        elif role in ('time', 'result'):
            reason = 'adjunct'
        elif span not in oracle[pred].get(role, []):
            reason = 'argument_missing'
        else:
            reason = 'misranked'
        counts['role.' + reason] += 1
        if span[0] < final:
            pool = oracle[pred].get(role, [])
            counts['oracle_hit'] += int(span in pool)
            counts['oracle_size'] += len(pool)
            counts['oracle_history_size'] += sum(candidate[0] < final for candidate in pool)
            counts['reachable'] += int(pred in output and span in pool)
            counts['history.' + reason] += 1
    return counts


def summary(counts):
    scores = {name: prf(counts, name) for name in ('predicate', 'candidate', 'role', 'legacy', 'history',
              *ROLES, *FLAGS, 'asserted', 'not_asserted', 'possible', 'unknown')}
    for name in ('role', 'history'):
        scores[name]['breakdown'] = {reason: counts[name + '.' + reason] for reason in
                                     ('no_candidate', 'predicate_rejected', 'argument_missing', 'adjunct', 'misranked', 'hit')}
    scores.update({key: counts[key] for key in ('dialogues', 'turns', 'negative', 'negative_ok', 'refused',
                                               'complete', 'fact', 'turn_ok', 'oracle_hit', 'reachable')})
    scores.update(candidates_per_turn=ratio(counts['candidate.p'], counts['dialogues']),
                  complete_accuracy=ratio(counts['complete'], counts['predicate.g']),
                  turn_accuracy=ratio(counts['turn_ok'], counts['dialogues']),
                  fact_accuracy=ratio(counts['fact'], counts['predicate.g']),
                  fact_matched=ratio(counts['fact'], counts['predicate.tp']),
                  wrong_history=ratio(counts['history.p'] - counts['history.tp'], counts['history.p']),
                  oracle_coverage=ratio(counts['oracle_hit'], counts['history.g']),
                  oracle_mean_pool=ratio(counts['oracle_size'], counts['history.g']),
                  oracle_mean_history=ratio(counts['oracle_history_size'], counts['history.g']))
    return scores
