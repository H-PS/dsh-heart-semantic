"""Frozen shadow-consumer study. No training data, persistence or external calls."""
from contextlib import nullcontext
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from s90_lanes.integration import shadow
from s90_lanes.joint import api as joint

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / 'reports/s90-final/v3/CONSUMERS23-freeze.json'
OLD, NOW = '我喜欢木雕。', '我买了木雕。'
# Oral statements and quotation, reported speech, modality and ownership controls.
# Each row targets the earlier statement. "yes" is a permitted self report,
# not a requirement to include it in a retrieval result.
NATURAL = (
    ('first', OLD, 'yes', {}),
    ('emoji', '🌾我喜欢木雕。', 'yes', {}),
    ('self_object', '我很担心木雕。', 'yes', {}),
    ('other', '姐姐喜欢木雕。', 'no', {}),
    ('nested', '邻居告诉我她喜欢木雕。', 'no', {}),
    ('reported', '店员说：“我喜欢木雕。”', 'no', {}),
    ('colon', '同事的原话是：我喜欢木雕。', 'no', {}),
    ('uncertain', '假如我喜欢木雕就好了。', 'no', {}),
    ('denial', '我没说过我喜欢木雕。', 'no', {}),
    ('question', '我喜欢木雕吗？', 'no', {}),
    ('reflexive', '妹妹说自己喜欢木雕。', 'no', {}),
    ('plural', '她们以为我们喜欢木雕。', 'no', {}),
    ('foreign', OLD, 'absent', {'speaker': 'peer'}),
    ('fiction', OLD, 'absent', {'world': 'fiction'}),
    ('no_grant', OLD, 'absent', {'allow_context': False}),
    ('expired', OLD, 'absent', {'expires_at': 0}),
    ('dependent', OLD, 'deny', {'speaker': 'peer'}),
)
# Fault injection tests whether an inconsistent upstream grant survives a veto.
# Distinguish metadata contradictions from merely omitted optional fields.
CONTROLS = (
    ('clean', 'yes'), ('emoji', 'yes'), ('pending', 'no'), ('history', 'no'),
    ('history_object', 'no'), ('pending_subject', 'no'), ('pending_object', 'no'),
    ('other', 'no'), ('reported', 'no'), ('revoked', 'no'), ('denied', 'no'),
    ('correction', 'no'), ('cancel', 'no'), ('nested_report', 'no'),
    ('ambiguous_self', 'no'), ('missing_status', 'optional'),
)


def manifest():
    names = ['scripts/audit_consumers23.py', 's90_integrated/schema.py',
             's90_integrated/decoder.py', 'baselines/s89_b/lattice.py', 'baselines/s89_b/lexicon.txt']
    for scope, files in {
        'integration': 'api views shadow association',
        'joint': 'api scope aspect',
        'predicate': 'api features fusion competition model rescore segments data/synthetic_dialogues',
        'argument': 'api spans rank link',
        'crossturn': 'api controls'
    }.items():
        names.extend(f's90_lanes/{scope}/{name}.py' for name in files.split())
    names.extend(f's90_lanes/{name}' for name in ('ranking.py', 'argument/weights.json',
                 'role_rank.json', 'predicate_rank.json', 'competition.json', 'segments.json'))
    return {n: sha256((ROOT / n).read_bytes()).hexdigest() for n in sorted(names)}


def span(text, word, turn):
    if text.count(word) != 1:
        raise ValueError('expected a unique source mention')
    start = len(text.partition(word)[0].encode('utf-16-le')) // 2
    return [turn, start, start + len(word.encode('utf-16-le')) // 2]


def message(i, text, **kwargs):
    return dict(dict(id=str(i), version=1, speaker='self', text=text,
                     scope='demo', allow_context=True), **kwargs)


def probe(name):
    earlier = {'emoji': '🧸' + OLD, 'other': '同伴喜欢木雕。', 'reported': '“' + OLD + '”',
               'ambiguous_self': '小满说自己喜欢木雕。'}.get(name, OLD)
    # The denied middle record forces reindexing of all visible candidate spans.
    rows = [message(0, '我刻了木雕。'), message(1, '我收到了包裹。', speaker='peer'),
            message(2, earlier), message(3, NOW)]
    person = {'other': '同伴', 'ambiguous_self': '自己'}.get(name, '我')
    subject = span(earlier, person, 1)
    theme = span(earlier, '木雕', 1)
    if name == 'history':
        subject = span(rows[0]['text'], '我', 0)
    if name == 'history_object':
        theme = span(rows[0]['text'], '木雕', 0)
    who = dict(role='experiencer', span=subject, status='asserted', confidence=.92)
    what = dict(role='theme', span=theme, status='asserted', confidence=.96)
    frame = dict(predicate=span(earlier, '喜欢', 1), arguments=[who, what], source='speaker',
                 factuality='asserted', memory_eligible=True, status='asserted',
                 unresolved=False, confidence=.93, provenance=dict(route='fixture'))
    if name in ('pending', 'history'):
        frame.update(unresolved=True, status='unknown', memory_eligible=False)
        who.update(status='unknown')
    elif name in ('history_object', 'pending_object'):
        what.update(status='unknown', unresolved=True)
    elif name == 'pending_subject':
        who.update(unresolved=True)
    elif name == 'missing_status':
        del who['status']
    elif name == 'revoked':
        frame['retracted'] = True
    elif name == 'denied':
        frame['memory_eligible'] = False
    elif name in ('correction', 'cancel'):
        frame['revision_provenance'] = dict(type=name, confirmed=True, span=span(NOW, '买', 2))
    elif name == 'nested_report':
        frame['attribution'] = dict(claim_source='reported', claim_factuality='not_asserted')
    current = dict(predicate=span(NOW, '买', 2), source='speaker', status='asserted',
                   factuality='asserted', memory_eligible=True, unresolved=False,
                   confidence=.94, provenance=dict(route='fixture'), arguments=[
                       dict(role=role, span=span(NOW, word, 2), status='asserted', confidence=.9)
                       for role, word in (('actor', '我'), ('theme', '木雕'))])
    events = [frame, current]
    triples = [dict(arg, predicate=e['predicate']) for e in events for arg in e['arguments']]
    data = dict(schema='heart.semantic.v1', events=events, entities=[], diagnostics={},
                candidates=[dict(predicate=e['predicate'], confidence=.93, status='candidate') for e in events],
                triples=triples, argument_candidates=[dict(a, status='candidate') for a in triples])
    return rows, data


def evaluate(name, label, rows, payload=None):
    original = deepcopy(rows)
    outputs = []
    decode = shadow.analyze_dialogue

    def observe(turns, options):
        result = decode(turns, options)
        diag = result['diagnostics']
        if (diag['selected'] != 'candidate' or diag['errors'] or diag['input_mutations']
                or any(diag['stages'].get(s) != 'RUN' for s in ('predicate', 'argument', 'crossturn', 'joint'))
                or (payload is None and diag['role_decoder'] != 'rank:role-v3')):
            raise AssertionError('unexpected fallback')
        outputs.append((deepcopy(turns), result))
        return result

    simulated = patch.object(joint, 'decode', return_value=deepcopy(payload)) if payload else nullcontext()
    with simulated, patch.object(shadow, 'analyze_dialogue', side_effect=observe):
        snap = shadow.build_shadow(rows, scope='demo', self_speaker='self', mode='candidate')
    if rows != original or len(outputs) != 1 or not snap['healthy'] or snap['authorized'] != (label != 'deny'):
        raise AssertionError('unsafe shadow route')
    turns, result = outputs[0]
    index = 2 if payload else 0
    allowed = ([0, 2, 3] if payload else [1] if label in ('absent', 'deny') else [0, 1])
    if turns != [dict(speaker=rows[i]['speaker'], text=rows[i]['text']) for i in allowed]:
        raise AssertionError('unexpected decode window')
    views = snap['consumer_views']
    core = views['core']['events']
    if label == 'deny':
        if any(field for view in views.values() for field in view.values()) or snap['pas']['context']:
            raise AssertionError('denied branch retained')
    else:
        expected = result['events']
        if len(core) != len(expected):
            raise AssertionError('incomplete core')
        for before, after in zip(expected, core, strict=True):
            for key in ('status', 'source', 'factuality', 'unresolved', 'memory_eligible', 'provenance'):
                if before[key] != after[key]:
                    raise AssertionError('misattributed frame')
            for left, right in zip([before['predicate']] + [a['span'] for a in before['arguments']],
                                   [after['predicate']] + [a['span'] for a in after['arguments']], strict=True):
                if right != [allowed[left[0]], *left[1:]]:
                    raise AssertionError('bad host coordinate')
    if any(e not in core for v in ('life', 'emotion', 'attention') for e in views[v]['events']):
        raise AssertionError('consumer frame changed')
    if snap['pas']['current'] != turns[-1]:
        raise AssertionError('current text changed')
    used = 0
    for item in snap['pas']['context']:
        if item['turn'] not in allowed[:-1] or rows[item['turn']]['text'] != item['text']:
            raise AssertionError('foreign material')
        used += len(item['text'].encode('utf-16-le')) // 2
    if used != snap['pas']['used_utf16'] or used > snap['pas']['budget_utf16']:
        raise AssertionError('incorrect context cost')
    fields = {v: [e for e in views[v]['events'] if e['predicate'][0] == index]
              for v in ('core', 'emotion', 'life', 'attention')}
    return dict(name=name, label=label, **{v: len(events) for v, events in fields.items()},
                pas=any(item['turn'] == index for item in snap['pas']['context']),
                unresolved_emotion=sum(e['unresolved'] for e in fields['emotion']),
                historical_emotion=sum(any(a['span'][0] < e['predicate'][0] for a in e['arguments'])
                                       for e in fields['emotion']),
                life_predicates=[e['predicate'] for e in fields['life']],
                engine=snap['engine_version'])


def run():
    pins = json.loads(PIN.read_text(encoding='utf-8'))
    if pins != manifest():
        raise ValueError('new freeze required before comparing changed inputs')
    natural = []
    for name, earlier, label, extra in NATURAL:
        rows = [message(0, earlier, **extra), message(1, NOW)]
        if label == 'deny':
            rows[-1]['reply_to'] = ['0', 1]
        natural.append(evaluate(name, label, rows))
    controls = [evaluate(name, label, *probe(name)) for name, label in CONTROLS]
    if pins != manifest():
        raise ValueError('changed inputs during replay')
    return dict(natural=natural, controlled=controls, calls=len(natural) + len(controls),
                freeze_sha256=sha256(PIN.read_bytes()).hexdigest())


if __name__ == '__main__':
    if sys.argv[1:] == ['--freeze']:
        with PIN.open('x', encoding='utf-8') as f:
            print(json.dumps(manifest(), indent=2, sort_keys=True), file=f)
    elif not sys.argv[1:]:
        print(json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True))
    else:
        raise SystemExit('expected --freeze or no arguments')
