"""Single-process dev ablation of lexical frame transfer, with fixed state-path weights."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import chain
import json
from math import ceil
from resource import getrusage, RUSAGE_SELF
from time import process_time_ns
from unittest.mock import patch

from scripts import study_state42, study_subject41
from s90_integrated.schema import validate_result
from s90_lanes.argument import corpus, spans, subject, subject_type
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows, surface
from s90_lanes.integration import api
from s90_lanes.predicate import segments
from s90_lanes.ranking import fit, probability

BASE_KIND = spans.predicate_kind
ROLES = ('actor', 'experiencer')
STATE_PIN = 'b8f22db7a75f9ef30d03a8859e478c9577fde34a82a380be0378c6ea6b7a8c4a'


def training(extra):
    rows = chain(read_rows('train'), corpus.load('train'))
    if extra:
        rows = chain(rows, study_subject41.supplemental(), study_state42.supplement(), study_state42.modifiers())
    pairs = set()
    for row in rows:
        for e in row['gold']['events']:
            roles = e.get('roles') or {a['role'] for a in e.get('arguments', ())}
            for role in ROLES:
                if role in roles:
                    pairs.add((surface(row['turns'], e['predicate']), role == 'experiencer'))
    return sorted(pairs)


def positions(word):
    if len(word) > 1:
        yield '<' + word[0]
        yield word[-1] + '>'
        yield from word[1:-1]


def subwords(word):
    padded = '<' + word + '>'
    return {padded[i:i + width]: 1 for width in (1, 2, 3)
            for i in range(len(padded) - width + 1) if padded[i:i + width] not in '<>'}


def classify(pairs, method):
    """Train on distinct (surface, role) pairs. Keep unsupported votes off."""
    if method == 'broad':
        return lambda _: True
    if method in ('ngram', 'unweighted'):
        positives = sum(y for _, y in pairs)
        if not 0 < positives < len(pairs):
            raise ValueError('both subject classes required')
        weights = fit([subwords(w) for w, _ in pairs], [int(y) for _, y in pairs],
                      positive_cost=(len(pairs) - positives) / positives if method == 'ngram' else 1.)
        return lambda word: probability(weights, subwords(word)) > .5
    if method not in ('lexical', 'position'):
        raise ValueError('unknown method')
    lexical, counts = defaultdict(set), defaultdict(Counter)
    for word, target in pairs:
        lexical[word].add(target)
        for key in positions(word):
            counts[key][target] += 1

    def vote(word):
        if word in lexical or method == 'lexical':
            return lexical.get(word) == {True}
        margin = 0.
        for key in positions(word):
            if key in counts:
                c = counts[key]
                margin += (c[True] - c[False]) / c.total()
        return margin > 0

    return vote


def leave_word_out(pairs, method):
    """Intrinsic lexical transfer only, without the hand-built state lexicon."""
    counts = Counter()
    for word, gold in pairs:
        model = classify([(w, y) for w, y in pairs if w != word], method)
        decision = model(word)
        counts[('t' if decision == gold else 'f') + ('p' if decision else 'n')] += 1
    return counts


def active_only(turns, candidates, route):
    """Extra local state choices keyed by active UTF-16 span, never by spelling alone."""
    result = set()
    for candidate in candidates:
        if 'fusion:alternative' in candidate['evidence']:
            continue
        word = surface(turns, candidate['span'])
        if BASE_KIND(word) == 'action' and route(word):
            result.add(tuple(candidate['span']))
    return result


def decode(turns, name, route):
    if segments.predicate_kind is not BASE_KIND:
        raise RuntimeError('predicate selector drift')
    if (name in ('base', 'state', 'installed')) != (route is None):
        raise ValueError('inconsistent intervention')
    inputs = [turn.copy() for turn in turns]
    config = dict(mode='candidate', state_subjects=name != 'base', subject_types=name == 'installed')
    check = api._subject_diagnostics
    groups = subject.groups

    def kind(word):
        current = BASE_KIND(word)
        return 'state' if current == 'action' and route(word) else current

    def validate(result, original, *, typed=False):
        if typed:
            raise ValueError('unexpected typed intervention')
        with patch.object(spans, 'predicate_kind', kind):
            check(result, original, typed=typed)

    def active_groups(turns, candidates, arguments, *, extra_states=(), **options):
        if extra_states or not options.get('states_only'):
            raise ValueError('unexpected state scope')
        return groups(turns, candidates, arguments, extra_states=active_only(turns, candidates, route),
                      **options)

    with ExitStack() as stack:
        if route is not None:
            if name in ('active', 'broad_active'):
                stack.enter_context(patch.object(subject, 'groups', active_groups))
            else:
                stack.enter_context(patch.object(subject, 'predicate_kind', kind))
            if name == 'early':
                stack.enter_context(patch.object(spans, 'predicate_kind', kind))
            else:
                stack.enter_context(patch.object(api, '_subject_diagnostics', validate))
        start = process_time_ns()
        sent = config.copy()
        result = api.analyze_dialogue(inputs, sent)
        cpu_ms = (process_time_ns() - start) / 1e6
    info = result['diagnostics']
    if (inputs != turns or sent != config or info['selected'] != 'candidate' or info['errors'] or info['input_mutations']
            or info['role_decoder'] != 'rank:role-v3'
            or info['stages'] != dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')):
        raise RuntimeError(f'invalid four-stage run in {name}')
    if name == 'installed':
        if info.get('subject_types') != subject_type.diagnostics(result['argument_candidates']):
            raise RuntimeError('installed model drift')
    elif 'subject_types' in info:
        raise RuntimeError('unexpected type model')
    if name != 'base':
        model = info['state_subjects']
        if (model != subject.state_diagnostics(result['argument_candidates'])
                or model['model_sha256'] != STATE_PIN):
            raise RuntimeError('subject policy drift')
    elif 'state_subjects' in info or subject.state_diagnostics(result['argument_candidates'])['rescored']:
        raise RuntimeError('active baseline')
    validate_result(result, turns)
    return result, cpu_ms


def hits(result, pred):
    frames = [e for e in result['events'] if e['predicate'] == pred]
    choices = [(a['role'], a['span']) for e in frames for a in e['arguments'] if a['role'] in ROLES]
    if len(frames) > 1 or len(choices) > 1:
        raise ValueError('non-exclusive subject')
    return bool(frames), choices[0] if choices else None


def proposals(result):
    """Undo only the documented post-selection boost, at its recorded precision."""
    boosts = {}
    for item in result['diagnostics']['joint_candidate_boosts']:
        predicate = tuple(item['predicate'])
        if (predicate in boosts or item['reason'] != 'argument_role_support'
                or not 0 <= item['from'] <= item['to'] <= 1):
            raise RuntimeError('invalid candidate boost')
        boosts[predicate] = item
    output = []
    for candidate in result['candidates']:
        score = round(candidate['confidence'], 6)
        boost = boosts.pop(tuple(candidate['predicate']), None)
        if boost:
            if score != boost['to']:
                raise RuntimeError('inconsistent candidate boost')
            score = boost['from']
        output.append(dict(candidate, confidence=score))
    if boosts:
        raise RuntimeError('missing boosted candidate')
    return output


def family_effects(rows, results, baseline):
    """Treat related dev rewrites as one cluster, not independent decisions."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['family']].append(i)

    def counts(batch, indexes):
        score = score_all([rows[i] for i in indexes], [batch[i] for i in indexes])
        return Counter(hits=score['role_hit'], denominator=score['role_gold'] + score['role_predicted'])

    def f1(values):
        return 2 * values['hits'] / values['denominator'] if values['denominator'] else 0.

    shifts = Counter(gain=0, loss=0, tied=0)
    overall, control = counts(results, range(len(rows))), counts(baseline, range(len(rows)))
    omitted = []
    for indexes in groups.values():
        current, prior = counts(results, indexes), counts(baseline, indexes)
        difference = f1(current) - f1(prior)
        shifts['gain' if difference > 0 else 'loss' if difference < 0 else 'tied'] += 1
        omitted.append(round(f1(overall - current) - f1(control - prior), 6))
    return dict(families=len(groups), vs_state=shifts, leave_one_out_delta_f1=[min(omitted), max(omitted)])


def summarize(rows, results, baseline, times):
    if not rows or len(times) != len(rows):
        raise ValueError('invalid call count')
    metrics = score_all(rows, results)
    changes = Counter()
    opportunities = defaultdict(Counter)
    alternative = 0
    for row, result, previous in zip(rows, results, baseline, strict=True):
        if proposals(result) != proposals(previous):
            raise RuntimeError('predicate proposal drift')
        offered = {tuple(c['predicate']) for c in result['candidates']}
        inactive = {tuple(c['predicate']) for c in result['candidates'] if 'fusion:alternative' in c['evidence']}
        alternative += sum(tuple(a['predicate']) in inactive and subject.STATE_MARKER in a['evidence']
                           for a in result['argument_candidates'])
        for e in row['gold']['events']:
            p = e['predicate']
            selected, chosen = hits(result, p)
            _, prior = hits(previous, p)
            pool = [a for a in result['argument_candidates'] if a['predicate'] == p]
            for role in ROLES:
                if role not in e['roles']:
                    continue
                target = role, e['roles'][role]
                if (chosen == target) != (prior == target):
                    changes[role + ('_gain' if chosen == target else '_loss')] += 1
                if role != 'experiencer':
                    continue
                same = target[1][0] == p[0]
                matches = [a for a in pool if (a['role'], a['span']) == target]
                group = ('local_' if same else 'history_') + BASE_KIND(e['predicate_text'])
                opportunities[group].update(gold=1, proposed=tuple(p) in offered, selected=selected,
                    pool=bool(matches), reachable=bool(matches) and selected,
                    admitted=any(a['confidence'] > .5 for a in matches), hit=chosen == target,
                    same_span_actor=chosen == ('actor', target[1]))
    for role in ROLES:
        if sum(1 for row in rows for e in row['gold']['events']
               if role in e['roles']) != metrics['by_role'][role]['gold']:
            raise RuntimeError('invalid role inventory')
    if sum(c['hit'] for c in opportunities.values()) != metrics['by_role']['experiencer']['hit']:
        raise RuntimeError('exact match drift')
    return dict(roles=[metrics[key] for key in ('role_hit', 'role_predicted', 'role_f1')],
                daily=metrics['by_domain']['daily']['role_f1'], strict=metrics['strict_complete_event_accuracy'],
                diagnosis={key: metrics[key] for key in (
                    'role_gold', 'role_misses', 'predicate_candidate_recall', 'argument_oracle_coverage',
                    'historical_role_hit', 'historical_role_predicted', 'historical_role_gold',
                    'source_accuracy', 'factuality_accuracy', 'refusal_rate', 'negative_accuracy')},
                alternative_marked=alternative, stability=family_effects(rows, results, baseline),
                counts={r: metrics['by_role'][r] for r in ROLES}, vs_state=changes, opportunities=opportunities,
                marked=sum(d['diagnostics'].get('state_subjects', {}).get('rescored', 0) for d in results),
                calls=len(times), cpu_ms=[round(sorted(times)[ceil(len(times)*q)-1], 3) for q in (.5, .95, .99)])


def run():
    start = process_time_ns()
    original, extended = training(False), training(True)
    routes = dict(base=None, state=None, installed=None, lexical=classify(extended, 'lexical'),
                  basic=classify(original, 'position'), early=classify(extended, 'position'),
                  late=classify(extended, 'position'), ngram=classify(extended, 'ngram'),
                  unweighted=classify(extended, 'unweighted'), broad=classify(extended, 'broad'),
                  active=classify(extended, 'position'), broad_active=classify(extended, 'broad'))
    prep = round((process_time_ns() - start) / 1e6, 3)
    report = dict(training_pairs=[len(original), len(extended)], positives=sum(y for _, y in extended),
                  prep_cpu_ms=prep, calls_generated=0, development_only=True,
                  pairs_sha256=sha256(json.dumps(extended).encode()).hexdigest())
    start = process_time_ns()
    report['leave_word_out'] = {method: leave_word_out(extended, method)
                                for method in ('lexical', 'position', 'ngram', 'unweighted')}
    report['leave_word_out_cpu_ms'] = round((process_time_ns() - start) / 1e6, 3)
    rows = read_rows('dev')
    names = list(routes)
    results, times = defaultdict(list), defaultdict(list)
    for index, row in enumerate(rows):
        first = index % len(names)
        for name in names[first:] + names[:first]:
            result, cpu_ms = decode(row['turns'], name, routes[name])
            results[name].append(result)
            times[name].append(cpu_ms)
    versions = {item['engine_version'] for batch in results.values() for item in batch}
    if len(versions) != 1:
        raise RuntimeError('version drift')
    report.update(engine_version=versions.pop(), state_sha256=STATE_PIN, type_sha256=subject_type.MODEL_SHA256)
    report['arms'] = {key: summarize(rows, results[key], results['state'], times[key]) for key in names}
    if not report['arms']['state']['marked']:
        raise RuntimeError('inactive state model')
    report['type_edges'] = sum(result['diagnostics']['subject_types']['rescored'] for result in results['installed'])
    if not report['type_edges']:
        raise RuntimeError('inactive type model')
    report['peak_kib_shared'] = getrusage(RUSAGE_SELF).ru_maxrss
    return report


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, allow_nan=False, indent=2))
