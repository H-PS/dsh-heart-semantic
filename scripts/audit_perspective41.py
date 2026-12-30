"""Replay pinned PERSPECTIVE41 dev dialogues and emit aggregate scores only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
PIN = ROOT / 'reports/s90-final/v3/PERSPECTIVE41-freeze.json'
PIN_SHA256 = '5afec548b6bb78f22701eaec1d54f8c731b5410c0ef8e2b848ab945e596452fa'
CONFIG = dict(mode='candidate', self_speaker='user')
STAGES = dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')
CONSUMERS = {'life': 'events', 'emotion': 'self_reports'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_freeze():
    raw = PIN.read_bytes()
    require(sha256(raw).hexdigest() == PIN_SHA256, 'PERSPECTIVE41 freeze SHA-256 drift')
    return json.loads(raw)


def anchor(turns, label):
    require(isinstance(label, (list, tuple)) and len(label) in (2, 3), 'invalid anchor')
    turn, literal = label[:2]
    occurrence = label[2] if len(label) == 3 else 0
    require(type(turn) is int and 0 <= turn < len(turns) and isinstance(literal, str) and literal
            and type(occurrence) is int and occurrence >= 0, 'invalid anchor')
    text = turns[turn]['text']
    start = -1
    for _ in range(occurrence + 1):
        start = text.find(literal, start + 1)
        require(start >= 0, 'missing anchor')
    require(len(label) == 3 or text.find(literal, start + 1) == -1, 'ambiguous anchor')
    left = len(text[:start].encode('utf-16-le')) // 2
    return turn, left, left + len(literal.encode('utf-16-le')) // 2


def span(turns, value):
    require(isinstance(value, (list, tuple)) and len(value) == 3
            and all(type(part) is int for part in value), 'invalid span')
    turn, left, right = value
    require(0 <= turn < len(turns), 'invalid span turn')
    raw = turns[turn]['text'].encode('utf-16-le')
    require(0 <= left < right <= len(raw) // 2, 'invalid span bounds')
    try:
        raw[2 * left:2 * right].decode('utf-16-le')
    except UnicodeDecodeError:
        raise ValueError('span splits surrogate pair') from None
    return turn, left, right


def check_route(result):
    info = result['diagnostics']
    require(info.get('route_mode') == info.get('selected') == 'candidate'
            and info.get('route') == 's90_lanes.joint' and info.get('mode') == 'primary'
            and info.get('stages') == STAGES and info.get('errors') == {}
            and info.get('missing_modules') == info.get('input_mutations') == []
            and info.get('predicate_decoder') == 'rank:competition'
            and info.get('segment_decoder') == 'rank:segment-empty'
            and info.get('role_decoder') == 'rank:role-v3'
            and not {'config_fallback', 'fallback', 'bio_guard', 'shadow'} & info.keys(),
            'unexpected route or degraded decoder')
    version = result['engine_version']
    require(isinstance(version, str) and re.fullmatch(r's90-engine/\d+\.\d+\.\d+', version),
            'invalid engine version')
    return version


def rows(items):
    require(isinstance(items, list) and all(isinstance(item, dict) for item in items), 'invalid rows')
    return items


def binding(turns, argument, predicate):
    if 'predicate' in argument:
        require(span(turns, argument['predicate']) == predicate, 'misbound argument')
    role = argument['role']
    require(isinstance(role, str) and role, 'invalid role')
    return role, span(turns, argument['span'])


def frames(turns, items):
    for event in rows(items):
        predicate = span(turns, event['predicate'])
        if event.get('source_span') is not None:
            span(turns, event['source_span'])
        arguments = {binding(turns, argument, predicate) for argument in rows(event['arguments'])}
        yield predicate, arguments


def score(turns, row, result):
    target = anchor(turns, row['predicate'])
    expected = row['role'], anchor(turns, row['subject'])
    predicates, links = set(), set()
    for candidate in rows(result['candidates']):
        predicate = span(turns, candidate['predicate'])
        if 'span' in candidate:
            require(span(turns, candidate['span']) == predicate, 'inconsistent candidate spans')
        predicates.add(predicate)
    for argument in rows(result['argument_candidates']):
        predicate = span(turns, argument['predicate'])
        links.add((predicate, binding(turns, argument, predicate)))
    selected = False
    subjects = set()
    for predicate, arguments in frames(turns, result['events']):
        if predicate == target:
            selected = True
            subjects.update(pair for pair in arguments if pair[0] in ('actor', 'experiencer'))
    proposed, bound = target in predicates, (target, expected) in links
    counts = dict(dialogues=1, predicate_candidate=proposed, argument_candidate=bound,
                  joint_reach=proposed and bound, selected=selected, exact_subject=expected in subjects,
                  singleton_subject=len(subjects) == 1, exact_singleton_subject=subjects == {expected},
                  competing_subjects=len(subjects) > 1, emotional=row['role'] == 'experiencer')
    for consumer, field in CONSUMERS.items():
        items = result['consumer_views'][consumer][field]
        predicted = target in {predicate for predicate, _ in frames(turns, items)}
        counts[consumer] = ('t' if predicted == row[consumer] else 'f') + ('p' if predicted else 'n')
    return counts


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def confusion(decisions):
    counts = Counter(decisions)
    tp, fp, tn, fn = (counts[key] for key in ('tp', 'fp', 'tn', 'fn'))
    total = tp + fp + tn + fn
    return dict(n=total, tp=tp, fp=fp, tn=tn, fn=fn, accuracy=ratio(tp + tn, total),
                precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn))


def aggregate(observations):
    counts = Counter()
    for item in observations:
        counts.update({key: value for key, value in item.items() if key not in CONSUMERS})
    summary = dict(counts)
    for consumer in CONSUMERS:
        summary[consumer] = {
            'all': confusion(item[consumer] for item in observations),
            'selected': confusion(item[consumer] for item in observations if item['selected']),
            'emotional': confusion(item[consumer] for item in observations if item['emotional']),
            'emotional_selected': confusion(item[consumer] for item in observations
                                            if item['emotional'] and item['selected']),
        }
    return summary


def audit(decode=None):
    frozen = load_freeze()
    if decode is None:
        from s90_lanes.integration import analyze_dialogue
        decode = analyze_dialogue
    scorer = sha256(SCRIPT.read_bytes()).hexdigest()
    version = None
    groups, population = {}, []
    for name, cases in frozen['groups'].items():
        observations = []
        for row in cases:
            turns = [dict(speaker=speaker, text=text) for speaker, text in row['turns']]
            inputs, config = [turn.copy() for turn in turns], CONFIG.copy()
            result = decode(inputs, config)
            require(inputs == turns and config == CONFIG, 'decoder mutated input')
            current = check_route(result)
            require(version in (None, current), 'engine version changed during replay')
            version = current
            observations.append(score(turns, row, result))
        groups[name] = aggregate(observations)
        population.extend(observations)
    load_freeze()
    require(sha256(SCRIPT.read_bytes()).hexdigest() == scorer, 'scorer drift')
    return dict(schema='perspective41.audit.dev.1', scope=frozen['scope'], freeze_sha256=PIN_SHA256,
                scorer_sha256=scorer, engine_version=version, config=CONFIG.copy(), stages=STAGES.copy(),
                groups=groups, totals=aggregate(population))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='aggregate JSON path or - for stdout')
    args = parser.parse_args()
    if args.output.resolve() in (PIN.resolve(), SCRIPT):
        parser.error('output collides with frozen data or scorer')
    try:
        report = audit()
        payload = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + '\n'
        if str(args.output) == '-':
            sys.stdout.write(payload)
        else:
            args.output.write_text(payload, encoding='utf-8')
    except Exception:
        parser.exit(1, 'PERSPECTIVE41 audit failed; no valid score\n')


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))
    main()
