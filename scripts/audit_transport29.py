"""Independent transport checks over a filtered journal, using synthetic messages only."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/s90-final/v3'
SCOPE = 'transport'
SPEAKER = 'writer'
OPTIONS = dict(scope=SCOPE, self_speaker=SPEAKER, budget_utf16=40, mode='candidate')
SEEN = 'marker29'


def msg(key, text, **options):
    return dict(dict(id=key, text=text, scope=SCOPE, speaker=SPEAKER, version=1, allow_context=True),
                **options)


def utterances():
    return [msg('omit', '我摘了青梅。', speaker='peer'), msg('old', '🍏我买了青梅。'),
            msg('skip', '我吃了青梅。', allow_context=False), msg('now', '🍏我洗了青梅。')]


def cases():
    """Labels are expected IDs in PAS. Damaged inputs require no affected assertion or invalid trace."""
    peer, old, skipped, now = utterances()
    child = msg('child', '🍏我带了青梅。', reply_to=['old', 1])
    for key, change in [('peer', dict(speaker='peer')), ('blocked', dict(allow_context=False)),
                        ('fiction', dict(world='fiction')), ('expired', dict(expires_at=0))]:
        rows = [peer, dict(old, **change), child, skipped]
        yield dict(name=key, rows=rows+[now], expect=[], denied=False)
        yield dict(name=key+'-reply', rows=rows+[dict(now, reply_to=['child', 1])],
                   expect=[], denied=True)
    withdrawn = dict(scope=SCOPE, speaker=SPEAKER, id='old', version=2, withdrawn=True)
    for key, rows, expected in (
        ('clean', utterances(), ['old']),
        ('withdrawn', [peer, old, child, withdrawn, old, now], []),
        ('rebound', [old, child, dict(old, version=2), old, skipped, now], ['old']),
        ('side', [peer, dict(child, reply_to=['omit', 1]), old, skipped, now], ['old']),
    ):
        yield dict(name=key, rows=rows, expect=expected, denied=False)

    for label, span in [('ok', [0, 4, 5]), ('negative', [-1, 4, 5]), ('outside', [5, 4, 5]),
                        ('split', [0, 1, 2]), ('empty', [0, 4, 4]), ('bool', [False, 4, 5]),
                        ('future', [1, 4, 5]), ('end', [0, 4, 15])]:
        yield dict(name='aspect-'+label, rows=utterances(), expect=['old'] if label=='ok' else [],
                   kind='valid' if label == 'ok' else 'damaged',
                   extra=dict(attribution=dict(cues=dict(aspect='perfective'),
                                               evidence=dict(aspect=[span]))))
    for key, value in (('date', [2025, 4, 2]), ('rgb', [0, 9, 8]), ('code', [1, 2, 3])):
        yield dict(name='opaque-'+key, rows=utterances(), expect=['old'], kind='opaque',
                   extra=dict(extension={key:value}))
    for variant in ('valid', 'mention', 'original', 'span'):
        revision = dict(type='cancel', confirmed=True, span=[1, 2, 7],
                        target=dict(original=[0, 5, 7], mention=[1, 5, 7]))
        if variant in ('original', 'mention'):
            revision['target'][variant] = [-1, 5, 7] if variant == 'original' else [1, 1, 2]
        if variant == 'span':
            revision['span'] = [9, 2, 7]
        rows = [peer, old, skipped, msg('cancel', '🍏我取消青梅。'), now]
        yield dict(name='revision-'+variant, rows=rows, expect=[],
                   kind='revision' if variant == 'valid' else 'damaged',
                   extra=dict(revision_provenance=revision))


def frame(t, **fields):
    return dict(id=SEEN+str(t), predicate=[t, 3, 4], source='speaker', confidence=.55,
                status='asserted', factuality='asserted', memory_eligible=True, unresolved=False,
                arguments=[dict(role='actor', span=[t, 2, 3], status='asserted'),
                           dict(role='theme', span=[t, 5, 7], status='asserted')], **fields)


def protocol():
    return dict(scorer=sha256(Path(__file__).read_bytes()).hexdigest(),
                cases=sha256(json.dumps(list(cases()), sort_keys=True).encode()).hexdigest())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def inspect(snap, case):
    """Score the original surface, source revisions, span transport and authority separately."""
    rows = case['rows']
    current = rows[-1]
    require(snap['pas']['current'] == dict(speaker=SPEAKER, text=current['text']), 'changed-current')
    require(snap['authorized'] != case.get('denied', False), 'authorization')
    sources = snap['sources']
    materials = snap['pas']['context']
    require(len(materials) == len(snap['association']), 'count')
    ids = []
    cost = 0
    for item, link in zip(materials, snap['association'], strict=True):
        i = item['turn']
        source = sources[i]
        original = next(row for row in reversed(rows)
                        if row['id'] == source['id'] and row['version'] == source['version'])
        require(original['speaker'] == source['speaker'] == SPEAKER and original['allow_context'],
                'authority')
        require(item['text'] == original['text'], 'changed-source')
        require(link['earlier'][0] == i and link['now'][0] == len(sources)-1, 'misbound')
        for key, message in [('earlier', original), ('now', current)]:
            _, start, end = link[key]
            raw = message['text'].encode('utf-16-le')
            require(raw[start*2:end*2].decode('utf-16-le') == '青梅', 'wrong-object')
        ids.append(source['id'])
        cost += len(original['text'].encode('utf-16-le'))//2
    require(cost == snap['pas']['used_utf16'] <= OPTIONS['budget_utf16'], 'cost')
    require(sorted(ids) == case['expect'], 'material')
    return ids


def check_views(snap, case):
    views = snap['consumer_views']
    kind = case.get('kind', 'natural')
    if case.get('denied'):
        require(not snap['pco']['pending'] and not any(any(v.values()) for v in views.values()),
                'derived-on-denial')
    if kind == 'natural':
        require(snap['healthy'], 'degraded')
        for e in [*views['core']['events'], *views['attention']['events']]:
            i = e['predicate'][0]
            src = snap['sources'][i]
            require(src['speaker'] == SPEAKER and src['id'] in {'old', 'now'}, 'wrong-event')
            if src['id'] == 'old':
                require(case['expect'] and src['version'] == (2 if case['name']=='rebound' else 1),
                        'stale-event')
        return
    target = SEEN+'0'
    for view in ('core', 'attention', 'life'):
        selected = [e for e in views[view]['events'] if e.get('id') == target]
        if kind == 'damaged':
            require(not selected, 'damaged-'+view)
            continue
        require(snap['healthy'], 'degraded')
        if kind == 'revision' and view == 'life':
            require(not selected, 'granted-cancelled')
            continue
        require(len(selected) == 1 and selected[0]['predicate'] == [1, 3, 4], 'missing-event')
        e = selected[0]
        if kind == 'opaque':
            require(e['extension'] == case['extra']['extension'], 'changed-extension')
        elif kind == 'revision':
            rev = e['revision_provenance']
            require(rev['span'] == [3, 2, 7] and rev['target'] == dict(original=[1, 5, 7],
                    mention=[3, 5, 7]), 'wrong-revision')
        else:
            require(e['attribution']['evidence']['aspect'] == [[1, 4, 5]], 'wrong-aspect')


def observe(case):
    from s90_lanes.integration import focus, shadow
    from s90_lanes.joint import api
    from contextlib import nullcontext
    kind = case.get('kind', 'natural')
    rows = deepcopy(case['rows'])
    context = nullcontext()
    if kind != 'natural':
        def decode(turns, *args, **kwargs):
            events = [frame(0, **deepcopy(case['extra'])), frame(len(turns)-1)]
            return dict(schema='heart.semantic.v1', events=events, candidates=[], argument_candidates=[],
                        entities=[], diagnostics={}, triples=[])
        context = patch.object(api, 'decode', decode)

    def focused():
        session = focus.FocusSession(clock=lambda: 30., **OPTIONS)
        root = session.begin(rows)
        if session.claim_recall(root):
            refs = [dict(scope=SCOPE, speaker=SPEAKER, id=row['id'], version=row['version'])
                    for row in rows[:-1] if row['speaker']==SPEAKER]
            session.merge(root, refs)
        return session.snapshot(root)

    result = dict(name=case['name'], kind=kind, expected=case['expect'])
    with context:
        for route, run in [('shadow', lambda: shadow.build_shadow(rows, **OPTIONS)), ('focus', focused)]:
            row = result[route] = dict(errors=[])
            try:
                snap = run()
            except Exception as exc:
                row['errors'].append('exception-'+type(exc).__name__)
                continue
            if snap is None:
                row['no_root'] = True
                if route != 'focus' or case['name'] != 'expired-reply':
                    row['errors'].append('missing-root')
                continue
            row.update(healthy=snap['healthy'], materials=len(snap['pas']['context']))
            if route == 'shadow':
                row['assertions'] = sum(e.get('id') == SEEN+'0'
                                        for e in snap['consumer_views']['life']['events'])
            for check in (inspect, check_views) if route == 'shadow' else (inspect,):
                try:
                    check(snap, case)
                except ValueError as exc:
                    row['errors'].append(str(exc))
    require(rows == case['rows'], 'journal mutation')
    return result


def pin():
    paths = sorted((ROOT/'s90_lanes/integration').glob('*.py'))
    return {str(path.relative_to(ROOT)):sha256(path.read_bytes()).hexdigest() for path in paths}


def audit():
    frozen = json.loads((OUT/'TRANSPORT29-freeze.json').read_bytes())
    require(protocol() == frozen['protocol'], 'changed protocol')
    before = pin()
    rows = [observe(case) for case in cases()]
    require(before == pin() and protocol() == frozen['protocol'], 'input drift')
    return dict(protocol=protocol(), changed={k:v for k,v in before.items() if frozen['pin'].get(k)!=v},
                rows=rows)


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2, sort_keys=True))
