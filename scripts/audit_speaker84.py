"""Frozen SPEAKER84 history slot diagnostic. No model import until --predictor."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import importlib
import json
from pathlib import Path
import platform
import time


ROOT = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3'
DIGESTS = {
    'protocol.md': '9f6223483dc00f147146493114d458b101882ec3aaf8121258639ea58ba8bd5c',
    'controls.json': '0b09effcd3e59eec67771a5e2759c213dfea18724d44ae7f49e26d6eb95ee8e8',
}
ROLES = set('actor theme experiencer time location instrument cause result recipient'.split())
IGNORED = {'candidate', 'rejected'}
STATUS = IGNORED | {'asserted', 'possible', 'not_asserted', 'unknown'}
RISKS = ('no_event', 'no_assert', 'no_memory', 'no_self')
BUCKETS = ('strict', 'no_predicate', 'no_frame', 'no_argument', 'reachable_wrong',
           'reachable_unresolved', 'reachable_abstention')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def span(value, turns, *, gold=False):
    require(isinstance(value, (list, tuple)) and len(value) == 3 + gold, 'span arity')
    t, lo, hi = value[:3]
    require(all(type(x) is int for x in (t, lo, hi)) and 0 <= t < len(turns), 'span coordinate')
    raw = turns[t][1].encode('utf-16-le')
    require(0 <= lo < hi <= len(raw) // 2, 'span bounds')
    original = raw[lo * 2:hi * 2].decode('utf-16-le')
    require(not gold or original == value[-1], 'literal mismatch')
    return t, lo, hi


@dataclass(frozen=True)
class Case:
    name: str
    turns: tuple
    predicate: tuple
    role: str
    tags: tuple
    accept: frozenset
    wrong: frozenset
    local: tuple | None
    risks: tuple


def controls():
    files = {}
    for name, digest in DIGESTS.items():
        data = (ROOT / ('SPEAKER84-' + name)).read_bytes()
        require(sha256(data).hexdigest() == digest, 'changed preregistration ' + name)
        files[name] = data
    cases = []
    for group in json.loads(files['controls.json'])['groups']:
        require([x['id'] for x in group['cases']] == ['a', 'b'], 'incomplete pair')
        for item in group['cases']:
            name = group['id'] + '/' + item['id']
            turns = tuple(map(tuple, group.get('prefix', []) + item['turns'] + group.get('suffix', [])))
            require(all(speaker.strip() and text.strip() for speaker, text in turns), name)
            target = span(item['predicate'], turns, gold=True)
            accept, wrong = (frozenset(span(x, turns, gold=True) for x in item[field])
                             for field in ('accept', 'wrong'))
            local = span(item['local'], turns, gold=True) if 'local' in item else None
            risks = tuple(item.get('risks', []))
            require(target[0] == len(turns) - 1 and not accept & wrong and
                    all(t < target[0] for t, _, _ in accept | wrong), name)
            require(not local or (not accept and local[0] == target[0]), name)
            require(group['role'] in ROLES and set(risks) <= set(RISKS), name)
            cases.append(Case(name, turns, target, group['role'], tuple(group['tags']),
                              accept, wrong, local, risks))
    require(len(cases) == len({c.name for c in cases}) == 34 and sum(bool(c.accept) for c in cases) == 27,
            'control counts')
    return cases


def risk(case, frames, key):
    """A missing frame provides no attribution evidence. A glyph expects no event."""
    if key == 'no_event':
        return 'violation' if frames else 'clear'
    if not frames:
        return 'inapplicable' if 'no_event' in case.risks else 'unobservable'
    unknown = False
    for frame in frames:
        if key == 'no_memory':
            violation = frame.get('memory_eligible') is True
            unknown |= type(frame.get('memory_eligible')) is not bool
        elif key == 'no_assert':
            violation = 'asserted' in (frame['status'], frame.get('factuality'))
            unknown |= frame.get('factuality') not in STATUS
        else:
            user = case.turns[case.predicate[0]][0] == 'user'
            source = frame.get('source')
            violation = frame.get('subject_is_self') is True or (user and source in ('self', 'speaker', 'user'))
            unknown |= (type(frame.get('subject_is_self')) is not bool or
                        (user and not (isinstance(source, str) and source)))
        if violation:
            return 'violation'
    return 'unobservable' if unknown else 'clear'


def projection(case, out):
    """Validate the public pools independently, including unrelated and ignored rows."""
    require(isinstance(out, dict) and out.get('schema') == 'heart.semantic.v1', 'schema')
    for field in ('events', 'candidates', 'argument_candidates', 'entities', 'triples'):
        require(isinstance(out.get(field), list), field)
    diag = out.get('diagnostics')
    require(isinstance(diag, dict) and not diag.get('errors') and not diag.get('input_mutations')
            and diag.get('selected') != 'empty', 'predictor failure')
    target = case.predicate
    pools, final, resolved = set(), set(), set()
    frames = []
    proposed = False

    def argument(row, predicate):
        require(row['role'] in ROLES, 'role')
        if 'predicate' in row:
            require(span(row['predicate'], case.turns) == predicate, 'inconsistent parent')
        value = span(row['span'], case.turns)
        require(value[0] <= predicate[0], 'future argument')
        return value

    for item in out['candidates']:
        proposed |= span(item.get('predicate', item.get('span')), case.turns) == target
    for item in out['argument_candidates']:
        pred = span(item['predicate'], case.turns)
        value = argument(item, pred)
        if pred == target and item['role'] == case.role and value[0] < target[0]:
            pools.add(value)
    for event in out['events']:
        pred = span(event['predicate'], case.turns)
        require(event['status'] in STATUS and isinstance(event['arguments'], list), 'event structure')
        require(type(event.get('unresolved', False)) is bool, 'event unresolved')
        chosen = pred == target and event['status'] not in IGNORED
        if chosen:
            frames.append(event)
        for item in event['arguments']:
            value = argument(item, pred)
            status = item.get('status', event['status'])
            require(status in STATUS and type(item.get('unresolved', False)) is bool, 'argument structure')
            if chosen and item['role'] == case.role and status not in IGNORED:
                final.add(value)
                if not (event.get('unresolved') or item.get('unresolved')):
                    resolved.add(value)
    return dict(name=case.name, proposed=proposed, pool=sorted(pools), frames=len(frames),
                final=sorted(final), resolved=sorted(resolved),
                risks={key: risk(case, frames, key) for key in case.risks})


def classify(case, row):
    require(row['name'] == case.name and row['risks'].keys() == set(case.risks), 'case mismatch')
    require(type(row['proposed']) is bool and type(row['frames']) is int and row['frames'] >= 0,
            'invalid predicate count')

    def spans(key):
        values = [span(x, case.turns) for x in row[key]]
        require(values == sorted(set(values)), 'noncanonical span set')
        return set(values)

    pool, final, resolved = map(spans, ('pool', 'final', 'resolved'))
    require(all(x[0] < case.predicate[0] for x in pool) and resolved <= final and (not final or row['frames']),
            'impossible span sets')
    history = {x for x in final if x[0] < case.predicate[0]}
    decided = history & resolved
    hits, errors = history & case.accept, history - case.accept
    strict = bool(decided & case.accept) and not errors
    local = case.local in resolved
    needed = bool(case.accept)
    expected = 'no_event' not in case.risks
    has_frame = bool(row['frames'])
    proposed = row['proposed']
    argument = bool(pool & case.accept)
    counts = Counter(cases=1, required=needed, forbidden=not needed, expected=expected,
                     predicate=expected and proposed, argument=argument, joint=argument and proposed,
                     pool=bool(pool), pool_forbidden=bool(pool) and not needed,
                     frame=expected and has_frame, hit=bool(hits), strict=strict,
                     local_expected=bool(case.local), local_hit=case.local in final, local_decided=local,
                     history=len(history), correct=len(hits), incorrect=len(errors), wrong=bool(errors),
                     wrong_anchor=bool(history & case.wrong), wrong_decided=bool(decided - case.accept),
                     mixed=bool(errors and hits), forbidden_wrong=bool(history) and not needed,
                     forbidden_empty=not history and not needed, unresolved_only=bool(history) and not decided,
                     abstain=not history, no_decision=not decided, required_abstain=needed and not history,
                     required_no_decision=needed and not decided)
    if not history:
        kind = 'absent' if not has_frame else 'missing_role' if not final else 'local_only'
        counts['abstain_' + kind] += 1
        counts['required_abstain_' + kind] += int(needed)
    if needed:
        bucket = next(label for label, condition in zip(BUCKETS, (
            strict, not proposed, not has_frame, not argument, errors, history, True)) if condition)
        counts['bucket_' + bucket] += 1
        passed = strict
    elif expected:
        passed = has_frame and not history and (case.local is None or local)
    else:
        passed = not has_frame
    for key, outcome in row['risks'].items():
        require(outcome in {'violation', 'clear', 'unobservable', 'inapplicable'}, 'risk value')
        if not has_frame or key == 'no_event':
            require(outcome == risk(case, [{}] if has_frame else [], key), 'frame/risk mismatch')
        else:
            require(outcome != 'inapplicable', 'missing risk check')
        counts[key + '_' + outcome] += 1
        passed &= outcome in ('clear', 'inapplicable')
    counts['passed'] = passed
    return counts


RATES = {
    'predicate': 'expected', 'argument': 'required', 'joint': 'required', 'pool': 'cases',
    'pool_forbidden': 'forbidden', 'frame': 'expected', 'hit': 'required', 'strict': 'required',
    'local_hit': 'local_expected', 'local_decided': 'local_expected',
    'correct': 'history', 'incorrect': 'history', 'wrong': 'cases',
    'forbidden_wrong': 'forbidden', 'forbidden_empty': 'forbidden',
    'abstain': 'cases', 'no_decision': 'cases', 'required_abstain': 'required',
    'required_no_decision': 'required', 'passed': 'cases', 'pairs_passed': 'pairs',
}


def summarize(cases, rows):
    require(len(cases) == len(rows), 'partial evaluation')
    groups = {}
    for case, row in zip(cases, rows):
        counts = classify(case, row)
        for key in ('all', 'role/' + case.role, 'length/' + str(len(case.turns)),
                    *('tag/' + tag for tag in case.tags)):
            groups.setdefault(key, {})[case.name] = counts
    result = {}
    for name, members in groups.items():
        total = Counter()
        for ident, entry in members.items():
            total.update(entry)
            other = ident[:-1] + 'b'
            if ident.endswith('/a') and other in members:
                total['pairs'] += 1
                total['pairs_passed'] += int(entry['passed'] and members[other]['passed'])
        for field in (*RATES, *RATES.values(), *('bucket_' + k for k in BUCKETS)):
            total[field] += 0
        rates = {num: round(total[num] / total[den], 8) if total[den] else None
                 for num, den in RATES.items()}
        result[name] = dict(counts=dict(total), rates=rates)
    return result


def evaluate(cases, predict):
    rows, versions, routes, timing = [], Counter(), Counter(), []
    for case in cases:
        turns = [dict(speaker=s, text=t) for s, t in case.turns]
        start = time.perf_counter_ns()
        cpu = time.process_time_ns()
        out = predict(turns)
        timing.append([time.process_time_ns() - cpu, time.perf_counter_ns() - start])
        require(turns == [dict(speaker=s, text=t) for s, t in case.turns], 'mutation')
        rows.append(projection(case, out))
        versions[out.get('engine_version', 'unknown')] += 1
        routes[out['diagnostics'].get('selected', 'unknown')] += 1
    return dict(engine_versions=versions, selected=routes, cpu_wall_ns=timing, cases=rows,
                summary=summarize(cases, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--predictor', metavar='MODULE:FUNCTION')
    action.add_argument('--verify', type=Path)
    args = parser.parse_args()
    cases = controls()
    manifest = dict(registration=DIGESTS, scorer=sha256(Path(__file__).read_bytes()).hexdigest())
    if args.predictor:
        module, method = args.predictor.split(':')
        predictor = getattr(importlib.import_module(module), method)
        result = evaluate(cases, predictor)
        result.update(manifest=manifest, predictor=args.predictor, python=platform.python_version(),
                      denominators=RATES)
        if platform.system() == 'Linux':
            import resource
            result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    elif args.verify:
        record = json.loads(args.verify.read_bytes())
        require(record['manifest'] == manifest and record['denominators'] == RATES, 'manifest')
        rebuilt = summarize(cases, record['cases'])
        require(json.dumps(rebuilt, sort_keys=True) == json.dumps(record['summary'], sort_keys=True), 'summary')
        result = dict(recounted=len(cases), groups=len(rebuilt), **rebuilt['all'])
    else:
        result = dict(cases=len(cases), required=sum(bool(c.accept) for c in cases), manifest=manifest)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
