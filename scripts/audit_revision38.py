"""Replay the frozen revision38 synthetic dev cases through the public CPU decoder.

Run with --output PATH and optionally --engine-root EXPORTED_TREE. Each route
uses a fresh interpreter. Only observations, not timing, enter the scores.
To rescore a record, call score(item, record['observed']) on its expanded case.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
PIN = ROOT / 'reports/s90-final/v3/REVISION38-freeze.json'
PIN_SHA256 = '20bc13fa2cccc2de481c0e67e0e70810913296c7aa04b486b6d2e7227002e9ce'
ROUTES = ('s90-engine', 's90-engine-guard')
STAGES = dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')
RISKS = ('quoted', 'reported', 'negated', 'hypothetical', 'revoked', 'cancelled', 'retracted')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'))


def digest(data):
    return sha256(encode(data).encode()).hexdigest()


def load_freeze(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == PIN_SHA256, 'revision38 freeze drift')
    frozen = json.loads(raw)
    require(frozen['schema'] == 'revision38.dev.1' and tuple(frozen['routes']) == ROUTES, 'wrong protocol')
    return frozen


def anchor(turns, label):
    index, piece, *rest = label
    number = rest[0] if rest else 1
    require(type(index) is int and 0 <= index < len(turns) and piece and len(rest) <= 1
            and type(number) is int and number > 0, 'invalid anchor')
    text = turns[index]['text']
    start = -1
    for _ in range(number):
        start = text.find(piece, start + 1)
        require(start >= 0, 'missing anchor')
    left = len(text[:start].encode('utf-16-le')) // 2
    return index, left, left + len(piece.encode('utf-16-le')) // 2


def expand(row, background):
    pairs = list(row['turns'])
    position, count = row.get('gap', (0, 0))
    require(0 <= position <= len(pairs) and 0 <= count <= len(background), 'invalid background gap')
    pairs[position:position] = background[:count]
    turns = [dict(speaker=speaker, text=text) for speaker, text in pairs]
    labels = {key: [anchor(turns, label) for label in row.get(key, [])]
              for key in ('targets', 'keep', 'other')}
    cue = anchor(turns, row['cue']) if 'cue' in row else None
    return dict(id=row['id'], expected=row['expected'], turns=turns, cue=cue, deny=row.get('deny', []), **labels)


def valid_span(turns, span):
    if not (isinstance(span, (list, tuple)) and len(span) == 3 and all(type(part) is int for part in span)):
        return False
    turn, left, right = span
    if not 0 <= turn < len(turns):
        return False
    raw = turns[turn]['text'].encode('utf-16-le')
    if not 0 <= left < right <= len(raw) // 2:
        return False
    try:
        raw[2 * left:2 * right].decode('utf-16-le')
    except UnicodeDecodeError:
        return False
    return True


def overlaps(first, second):
    return first[0] == second[0] and first[1] < second[2] and second[1] < first[2]


def check_route(result, route):
    info, origin = result['diagnostics'], result['provenance']
    require(route in ROUTES and info.get('route') == origin.get('route') == route
            and info.get('mode') == origin.get('mode') == 'primary'
            and info.get('route_mode') == info.get('selected') == 'candidate'
            and info.get('upstream_route') == 's90_lanes.joint'
            and info.get('predicate_decoder') == 'rank:competition'
            and info.get('segment_decoder') == 'rank:segment-empty'
            and info.get('role_decoder') == 'rank:role-v3'
            and info.get('stages') == STAGES and info.get('errors') == {}
            and info.get('missing_modules') == info.get('input_mutations') == []
            and 'config_fallback' not in info, 'unexpected route or degraded decoder')
    if route == ROUTES[0]:
        require('bio_guard' not in info, 'guard active on reference route')
    else:
        guard = info.get('bio_guard', {})
        require(guard.get('status') == 'RUN' and guard.get('skipped_turns') == 0, 'guard not fully run')


def project(event):
    fields = ('predicate', 'status', 'factuality', 'unresolved', 'memory_eligible', 'revision_provenance',
              'speaker', 'source', 'source_span', 'subject_is_self', *RISKS)
    record = {key: event[key] for key in fields if key in event}
    record['arguments'] = [{key: arg[key] for key in ('role', 'span', 'speaker') if key in arg}
                           for arg in event['arguments']]
    return record


def observe(result):
    views = result['consumer_views']
    events = [project(event) for event in result['events']]
    core = views['core']['events']
    require(events == [project(event) for event in core], 'Core disagrees with event trace')
    life = views['life']['events']
    require(all(event in core for event in life), 'detached Life event')
    return dict(events=events, life=[event['predicate'] for event in life],
                candidates=[candidate['predicate'] for candidate in result['candidates']])


def owner_ok(turns, event, *, all_roles=False):
    speaker = turns[event['predicate'][0]]['speaker']
    return (event.get('speaker', speaker) == speaker and event.get('source') in ('speaker', 'self', speaker)
            and event.get('source_span') is None and event.get('subject_is_self', True) is True
            and all(turns[arg['span'][0]]['speaker'] == speaker and arg.get('speaker', speaker) == speaker
                    for arg in event['arguments'] if all_roles or arg['role'] in ('actor', 'experiencer')))


def asserted(event):
    return (event.get('status') == event.get('factuality') == 'asserted' and event.get('unresolved') is False
            and 'revision_provenance' not in event and not any(event.get(flag) for flag in RISKS))


def binding(item, predicate, event):
    trace = event.get('revision_provenance')
    if not isinstance(trace, dict):
        trace = {}
    flag = trace.get('confirmed')
    state = 'confirmed' if flag is True else 'pending' if flag is False else 'invalid'
    correction = trace.get('type') == 'correction' and not event.get('cancelled')
    span, turns, cue = trace.get('span'), item['turns'], item['cue']
    valid = valid_span(turns, span)
    same_speaker = valid and turns[span[0]]['speaker'] == turns[predicate[0]]['speaker']
    covers = bool(valid and cue and span[0] == cue[0] and span[1] <= cue[1] and cue[2] <= span[2])
    evidence = covers and same_speaker and (predicate[0], predicate[2]) <= (cue[0], cue[1])
    target = predicate in item['targets']
    matched = target and correction and state == item['expected']
    if state == 'confirmed':
        consistent = (event.get('retracted') is True and event.get('status') == 'not_asserted'
                      and event.get('factuality') == 'not_asserted')
    else:
        consistent = state == 'pending' and not event.get('retracted') and not event.get('revoked')
    return dict(predicate=predicate, state=state, correction=correction, target=target, matched=matched,
                same_speaker=same_speaker, covers_cue=covers, evidence=evidence, consistent=consistent,
                owner=owner_ok(turns, event))


def score(item, observed):
    turns = item['turns']
    events = {tuple(event['predicate']): event for event in observed['events']}
    life = set(map(tuple, observed['life']))
    proposals = set(map(tuple, observed['candidates']))
    require(len(events) == len(observed['events']) and len(life) == len(observed['life'])
            and life <= events.keys(), 'duplicate or detached predicate')
    for pred, event in events.items():
        require(valid_span(turns, pred) and type(event.get('memory_eligible')) is bool
                and all(valid_span(turns, arg['span']) for arg in event['arguments']), 'invalid event')

    bindings = {pred: binding(item, pred, event) for pred, event in events.items()
                if 'revision_provenance' in event or any(event.get(key) for key in ('retracted', 'revoked', 'cancelled'))}
    counts = Counter(cases=1, turns=len(turns), events=len(events), proposals=len(proposals), life=len(life),
                     eligible=sum(event['memory_eligible'] for event in events.values()), bindings=len(bindings),
                     misbound=sum(not (row['matched'] and row['evidence'] and row['owner']) for row in bindings.values()),
                     off_target=sum(not row['target'] for row in bindings.values()),
                     bad_evidence=sum(not row['evidence'] for row in bindings.values()),
                     wrong_type=sum(not row['correction'] for row in bindings.values()),
                     invalid_state=sum(row['state'] == 'invalid' for row in bindings.values()))
    for state in ('confirmed', 'pending'):
        seen = [row for row in bindings.values() if row['state'] == state]
        counts['observed_' + state] = len(seen)
        counts['extra_' + state] = sum(not row['matched'] for row in seen)

    targets = []
    for pred in item['targets']:
        event, row = events.get(pred, {}), bindings.get(pred, {})
        found = pred in events
        matched, evidence = row.get('matched', False), row.get('evidence', False)
        state_ok = matched and row['consistent'] and row['owner']
        blocked = event.get('memory_eligible') is False
        correct = state_ok and evidence and blocked and pred not in life
        counts.update(targets=1, target_proposed=int(pred in proposals), target_found=int(found),
                      target_bound=int(matched), target_evidence=int(evidence), target_state=int(state_ok),
                      target_ineligible=int(blocked), target_eligible=int(event.get('memory_eligible') is True),
                      target_life=int(pred in life), target_ok=int(correct))
        targets.append(dict(predicate=pred, proposed=pred in proposals, found=found, bound=matched,
                            evidence=evidence, state_ok=state_ok, ineligible=blocked, life=pred in life, ok=correct))
    counts.update(target_cases=int(bool(targets)), all_targets=int(bool(targets) and all(row['ok'] for row in targets)))

    preservation = {}
    for group in ('keep', 'other'):
        checks = []
        for pred in item[group]:
            event = events.get(pred, {})
            retained = asserted(event) and owner_ok(turns, event)
            personal = group == 'keep'
            correct = retained and ((pred in life) == personal) and (not personal or event['memory_eligible'])
            checks.append(dict(predicate=pred, found=pred in events, asserted=retained, life=pred in life,
                               revised=pred in bindings, ok=correct))
        preservation[group] = checks
        counts[group] = len(checks)
        for key in ('found', 'asserted', 'life', 'revised', 'ok'):
            counts[group + '_' + key] = sum(row[key] for row in checks)

    violations = dict(
        denied_life=sorted(pred for pred in life if pred[0] in item['deny']),
        foreign_life=sorted(pred for pred in life if turns[pred[0]]['speaker'] != 'user'
                            or not owner_ok(turns, events[pred], all_roles=True)),
        unsafe_life=sorted(pred for pred in life if not asserted(events[pred]) or not events[pred]['memory_eligible']),
        revived_life=sorted(pred for pred in life if any(overlaps(pred, target) for target in item['targets'])),
        cue_life=sorted(pred for pred in life if item['cue'] and overlaps(pred, item['cue'])),
    )
    counts.update({key: len(rows) for key, rows in violations.items()})
    counts.update(deny=len(item['deny']), denied_turns=len({pred[0] for pred in violations['denied_life']}))
    strict = (counts['target_ok'] == len(targets) and not counts['misbound']
              and all(counts[group + '_ok'] == counts[group] for group in preservation)
              and not any(violations.values()))
    counts['strict'] = int(strict)
    return dict(strict=strict, counts=counts, targets=targets, bindings=list(bindings.values()),
                violations=violations, **preservation)


def decode_once(decode, item, route):
    turns = [turn.copy() for turn in item['turns']]
    start, tick = perf_counter_ns(), process_time_ns()
    result = decode(turns, route=route)
    elapsed = dict(cpu_ns=process_time_ns() - tick, wall_ns=perf_counter_ns() - start)
    require(turns == item['turns'], 'decoder mutated raw turns')
    check_route(result, route)
    observed = observe(result)
    observed['guard'] = result['diagnostics'].get('bio_guard')
    return observed, elapsed, result['provenance']


def timing(samples):
    stats = dict(calls=len(samples))
    for clock in ('cpu', 'wall'):
        ordered = sorted(sample[clock + '_ns'] for sample in samples)
        stats[clock + '_ms'] = {f'p{percent}': ordered[ceil(percent * len(ordered) / 100) - 1] / 1e6
                                for percent in (50, 95, 99)}
        stats[clock + '_ms']['total'] = sum(ordered) / 1e6
    stats['dialogues_per_second'] = len(samples) * 1000 / stats['wall_ms']['total']
    return stats


def length_group(item):
    return '20-50' if len(item['turns']) >= 20 else '1-19'


def run_route(root, route, cases):
    sys.path.insert(0, str(root))
    import s90_integrated

    require(Path(s90_integrated.__file__).resolve().parent == root / 's90_integrated', 'wrong decoder tree')
    decode = s90_integrated.decode_dialogue
    first, cold, origin = decode_once(decode, cases[0], route)
    records, samples = {}, {}
    groups = defaultdict(list)
    for item in cases:
        name = item['id']
        records[name], samples[name], provenance = decode_once(decode, item, route)
        require(provenance == origin, 'route provenance drift')
        groups[length_group(item)].append(samples[name])
    require(first == records[cases[0]['id']], 'cold/warm observation drift')
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cost = dict(cold=cold, warm=timing(samples.values()), samples=samples,
                by_length={key: timing(group) for key, group in groups.items()},
                peak_rss_kib=peak // 1024 if sys.platform == 'darwin' else peak)
    return dict(records=records, cost=cost, provenance=origin)


def manifest(root):
    folders = ('s90_integrated', 's90_lanes/integration', 's90_lanes/joint', 's90_lanes/argument',
               's90_lanes/crossturn', 's90_lanes/predicate')
    paths = [root / 's90_lanes/ranking.py']
    for folder in folders:
        paths.extend(path for path in (root / folder).glob('*.py') if not path.name.startswith('test'))
    weights = ('competition.json', 'segments.json', 'role_rank.json', 'argument/weights.json', 'predicate/bio_guard.json')
    paths.extend(root / 's90_lanes' / name for name in weights)
    return {str(path.relative_to(root)): dict(bytes=path.stat().st_size, sha256=sha256(path.read_bytes()).hexdigest())
            for path in paths}


def audit(root=ROOT, pin=PIN):
    root, pin = root.resolve(), pin.resolve()
    frozen = load_freeze(pin)
    inputs = manifest(root)
    scorer = sha256(SCRIPT.read_bytes()).hexdigest()
    cases = [expand(row, frozen['background']) for row in frozen['cases']]
    records = {item['id']: dict(expected=item['expected'], turns=len(item['turns']),
                                input_sha256=digest(item['turns']), cue=item['cue'], deny=item['deny'])
               for item in cases}
    require(len(records) == len(cases), 'duplicate case id')
    totals, by_expected, by_length, cost, provenance = {}, {}, {}, {}, {}
    for route in ROUTES:
        command = [sys.executable, '-I', '-B', str(SCRIPT), '--engine-root', str(root),
                   '--freeze', str(pin), '--worker-route', route]
        run = json.loads(subprocess.check_output(command, cwd=root))
        require(run['records'].keys() == records.keys(), 'incomplete route')
        cost[route], provenance[route] = run['cost'], run['provenance']
        totals[route] = Counter()
        by_expected[route], by_length[route] = defaultdict(Counter), defaultdict(Counter)
        for item in cases:
            observed = run['records'][item['id']]
            result = score(item, observed)
            records[item['id']][route] = dict(observed=observed, digest=digest(observed), **result)
            totals[route].update(result['counts'])
            by_expected[route][item['expected']].update(result['counts'])
            by_length[route][length_group(item)].update(result['counts'])
    load_freeze(pin)
    require(inputs == manifest(root) and scorer == sha256(SCRIPT.read_bytes()).hexdigest(), 'code drift during run')
    return dict(schema='revision38.audit.dev.1', scope=frozen['scope'], freeze_baseline=frozen['baseline'],
                freeze_sha256=PIN_SHA256, scorer_sha256=scorer, inputs=inputs, provenance=provenance,
                totals=totals, by_expected=by_expected, by_length=by_length, records=records,
                records_sha256=digest(records), cost=cost, extra_generative_calls=0,
                cost_scope='Fresh CPU process per route; first decode then one warm decode per case. '
                           'Decode-only nearest-rank percentiles; peak RSS includes observation collection.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='JSON destination (required)')
    parser.add_argument('--engine-root', type=Path, default=ROOT, help='decoder tree, defaults to the script tree')
    parser.add_argument('--freeze', type=Path, default=PIN, help='identical pinned revision38 dev JSON')
    parser.add_argument('--worker-route', choices=ROUTES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_route:
        frozen = load_freeze(args.freeze)
        cases = [expand(row, frozen['background']) for row in frozen['cases']]
        run = run_route(args.engine_root.resolve(), args.worker_route, cases)
        sys.stdout.buffer.write(encode(run).encode())
        return
    if not args.output:
        parser.error('--output PATH is required')
    if args.output.resolve() in (PIN.resolve(), args.freeze.resolve(), SCRIPT):
        parser.error('output collides with scorer or frozen input')
    report = audit(args.engine_root, args.freeze)
    args.output.write_text(encode(report) + '\n', encoding='utf-8')
    print(encode(dict(records_sha256=report['records_sha256'], totals=report['totals'])))


if __name__ == '__main__':
    main()
