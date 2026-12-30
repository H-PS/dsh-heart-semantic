"""Paired selector and consumer stress cases. No train, calibration or evaluation rows."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter_ns, process_time_ns

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import utf16_length, validate_result
from s90_lanes.integration.api import analyze_dialogue
from scripts.audit_consensus48 import BASE_CONFIG, checked_votes, compare_votes, distribution
from scripts.recount_selector45 import digest, frames, sets, triples

# Hold the last ten turns fixed except for the last sentence. Vary only the
# history pressure, including long stretches without any events.
DENSE = (
    '🎭我拿了外套，背上小包，去了剧院。', '先买了票，又在楼下喝了热茶？',
    '我在门口遇到了小周，她带了相机。', '演出结束后，你们拍照了吗？',
    '没拍照，我去书店买了笔记本。', '我听说附近还开了一家面包店。',
    '如果下雨，我就不去排队了。', '那我给你带本杂志，陪你等车。',
    '我刚下车，还得过桥，咱们门口见。', '记得带伞，风吹得店门一直响。',
)
QUIET = ('嗯。', '啊。', '🙂', '哦。', '嗯嗯。')
TAIL = ('嗯。', '我没买奶茶。', '她说：“我买了咖啡。”', '如果有空，我就买雨衣。',
        '我买了杂志。', '我买了毛巾。', '我订了红茶。', '我取消红茶。', '哦。')
EDITS = {
    'explicit': ('说错了', True), 'pause': ('啊不对', True), 'correction': ('更正一下', True),
    'addition': ('另外', False), 'denied': ('我没说错', False),
}
ROUTES = {'types': 's90-engine-types', 'vote': 's90-engine-consensus'}
COLLECTIONS = ('events', 'triples', 'entities', 'argument_candidates', 'candidates')
FILES = ('s90_lanes/integration/api.py', 's90_lanes/integration/views.py', 's90_integrated/decoder.py',
         's90_lanes/predicate/api.py', 's90_lanes/predicate/consensus.py', 's90_lanes/joint/api.py',
         's90_lanes/crossturn/repairs.py', 'scripts/audit_consensus48.py', 'scripts/stress_selector49.py')


def scenario(length, dense, edit):
    marker, withdraw = EDITS[edit]
    if length not in (20, 50):
        raise ValueError('unknown history')
    prefix = DENSE if dense else QUIET
    turns = [dict(speaker=('user', 'other')[i % 2], text=prefix[i % len(prefix)])
             for i in range(length - 10)]
    turns += [dict(speaker='other' if i in (0, 4, 8) else 'user', text=t) for i, t in enumerate(TAIL)]
    turns.append(dict(speaker='user', text=f'🪭我买了毛笔。{marker}，我买了画布。'))
    anchors = {}
    for offset, verb, name, expected in (
            (1, '买', 'negation', 'negated'), (2, '买', 'report', 'quoted'),
            (3, '买', 'condition', 'hypothetical'), (4, '买', 'other', 'other'),
            (5, '买', 'self', 'personal'), (6, '订', 'order', 'cancelled'),
            (9, '买', 'original', 'retracted' if withdraw else 'personal'),
            (9, '买', 'replacement', 'personal')):
        i = length - 10 + offset
        text = turns[i]['text']
        at = text.rindex(verb) if name == 'replacement' else text.index(verb)
        start = utf16_length(text[:at])
        anchors[name] = ((i, start, start + utf16_length(verb)), expected)
    return turns, anchors


def structure(turns, result):
    validate_result(result, turns)
    proposals = result['candidates']
    pool = {tuple(c['predicate']) for c in proposals}
    widths = Counter(key[0] for key in pool)
    if (len(pool) != len(proposals) or len(pool) > min(192, max(48, len(turns)*4))
            or max(widths.values(), default=0) > 8):
        raise ValueError('predicate budget or uniqueness')
    arguments = triples(result['argument_candidates'], turns, pool)
    links = triples(result['triples'], turns, pool)
    slots = Counter((p, r) for p, r, _ in arguments)
    active = {tuple(c['predicate']) for c in proposals if 'fusion:alternative' not in c['evidence']}
    decoded = sets(frames(result['events']))
    if (max(slots.values(), default=0) > 4 or not links <= arguments
            or decoded['role'] != links or not decoded['predicate'] <= active):
        raise ValueError('invalid event or argument projection')
    if result['consumer_views']['core']['events'] != result['events']:
        raise ValueError('Core event drift')
    return dict(pool=len(pool), max_turn=max(widths.values(), default=0), active=len(active),
                arguments=len(arguments), max_slot=max(slots.values(), default=0), events=len(result['events']),
                silence_events=sum(e['predicate'][0] in (len(turns)-10, len(turns)-2) for e in result['events']))


def observations(anchors, result):
    offered = {tuple(c['predicate']) for c in result['candidates']}
    events = {tuple(e['predicate']): e for e in result['events']}
    life = {tuple(e['predicate']) for e in result['consumer_views']['life']['events']}
    reports = {tuple(e['predicate']) for e in result['consumer_views']['emotion']['self_reports']}
    if not reports <= life:
        raise ValueError('self report without personal evidence')
    seen = {}
    for name, (key, expected) in anchors.items():
        e = events.get(key, {})
        if expected in ('personal', 'other'):
            correct = (e.get('factuality') == 'asserted' and (key in life) == (expected == 'personal'))
        else:
            correct = (e.get(expected) is True and e.get('factuality') == 'not_asserted'
                       and e.get('memory_eligible') is False and key not in life)
        seen[name] = dict(expected=expected, span=key, offered=key in offered, selected=key in events,
                          correct=correct, life=key in life, eligible=e.get('memory_eligible'),
                          factuality=e.get('factuality'), status=e.get('status'))
    return seen


def compare_wrapper(wrapped, raw, route):
    """Check upstream provenance on every record, including arguments, before comparing."""
    origin = wrapped.pop('provenance')
    if (origin['route'], origin['artifact'], origin['mode']) != (route, raw['engine_version'], 'primary'):
        raise ValueError('wrong route')
    for key in COLLECTIONS:
        for item in wrapped[key]:
            for record in (item, *item.get('arguments', ())):
                if record['provenance'] != origin:
                    raise ValueError('unbound provenance')
                record['provenance'] = record.pop('upstream_provenance')
    diag = wrapped['diagnostics']
    if diag['route'] != route or diag['mode'] != 'primary':
        raise ValueError('wrapper diagnostics')
    diag['route'] = diag.pop('upstream_route')
    if digest(wrapped) != digest(raw):
        raise ValueError('wrapper drift')


def compare_shadow(stable, shadow, voted):
    report = shadow['diagnostics'].pop('shadow')
    if (report['status'] != 'RUN' or report['shadow_event_count'] != len(voted['events'])
            or report['primary_event_count'] != len(stable['events'])
            or report['segment_consensus'] != voted['diagnostics']['segment_consensus']
            or shadow['engine_version'] != voted['engine_version']
            or shadow['diagnostics']['route_mode'] != 'shadow' or stable['diagnostics']['errors']):
        raise ValueError('degraded shadow')
    shadow['diagnostics']['route_mode'] = 'baseline'
    shadow['engine_version'] = stable['engine_version']
    if digest(shadow) != digest(stable):
        raise ValueError('shadow changed primary')


def call(function, turns, **kw):
    supplied = deepcopy(turns)
    cpu, wall = process_time_ns(), perf_counter_ns()
    result = function(supplied, **kw)
    elapsed = process_time_ns() - cpu, perf_counter_ns() - wall
    if supplied != turns or result['diagnostics']['errors']:
        raise ValueError('degraded or mutating call')
    result.pop('elapsed_ms', None)
    return result, elapsed


def run_case(length, dense, edit, reverse, samples):
    turns, anchors = scenario(length, dense, edit)
    outputs = {}
    result = dict(input_sha256=digest(turns), length=length, dense=dense, edit=edit, arms={})
    for arm in (reversed(ROUTES) if reverse else ROUTES):
        enabled = arm == 'vote'
        config = dict(BASE_CONFIG, segment_consensus=True) if enabled else dict(BASE_CONFIG)
        out, elapsed = call(analyze_dialogue, turns, config=config)
        samples[length, dense, arm].append(elapsed)
        votes = checked_votes(out, enabled)
        result['arms'][arm] = dict(**structure(turns, out), votes=votes, output_sha256=digest(out),
                                    observations=observations(anchors, out))
        wrapped, _ = call(decode_dialogue, turns, route=ROUTES[arm])
        compare_wrapper(wrapped, out, ROUTES[arm])
        outputs[arm] = out
    base, voted = (outputs[k] for k in ROUTES)
    if compare_votes(base['candidates'], voted['candidates']) != result['arms']['vote']['votes']:
        raise ValueError('vote drift')
    stable, _ = call(analyze_dialogue, turns)
    shadow, _ = call(analyze_dialogue, turns, config=dict(BASE_CONFIG, mode='shadow', segment_consensus=True))
    compare_shadow(stable, shadow, voted)
    restored, _ = call(analyze_dialogue, turns, config=dict(BASE_CONFIG, segment_consensus=False))
    if digest(restored) != digest(base):
        raise ValueError('switch did not restore baseline')
    return result


def main():
    samples = defaultdict(list)
    cases = []
    for length in (20, 50):
        for dense in (False, True):
            for edit in EDITS:
                cases.append(run_case(length, dense, edit, len(cases) % 2, samples))
    root = Path(__file__).resolve().parents[1]
    return dict(synthetic_only=True, public_calls=7 * len(cases), generated=0, cases=cases,
                source_sha256={p: sha256((root / p).read_bytes()).hexdigest() for p in FILES},
                python=platform.python_version(), timings={f'{l}-{d}-{arm}': distribution(data)
                                                         for (l, d, arm), data in samples.items()},
                peak_kib=next(int(line.split()[1]) for line in Path('/proc/self/status').read_text().splitlines()
                             if line.startswith('VmHWM:')))


if __name__ == '__main__':
    print(json.dumps(main(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
