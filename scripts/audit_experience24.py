"""Paired, independently annotated read-only probes of candidate Life and PAS."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import sys
from time import perf_counter, process_time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'reports/s90-final/v3/EXPERIENCE24-cases.json'
TAG = re.compile(r'\[([+-])([^\[\]]+)\]')
SCOPE, SELF = 'study', 'me'


def manifest():
    """Pin the scoring protocol as well as the local candidate route before scoring."""
    files = {Path(__file__).resolve(), DATA, ROOT / 'baselines/s89_b/lexicon.txt',
             ROOT / 'baselines/s89_b/lattice.py', ROOT / 's90_integrated/schema.py',
             ROOT / 's90_integrated/decoder.py', ROOT / 's90_lanes/ranking.py',
             ROOT / 's90_lanes/argument/weights.json'}
    files.update((ROOT / 's90_lanes').glob('*.json'))
    for folder in ('', 'argument', 'crossturn', 'predicate', 'predicate/data', 'integration',
                   'joint', 'research'):
        files.update(f for f in (ROOT / 's90_lanes' / folder).glob('*.py')
                     if not f.name.startswith('test_'))
    for name in ('s90_integrated', 'baselines', 'baselines/s89_b'):
        files.update((ROOT / name).glob('__init__.py'))
    return {str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in sorted(files)}


def units(s):
    return len(s.encode('utf-16-le')) // 2


def targets(tagged, turn):
    """Mark occurrences, so repeated surface predicates can have opposite labels."""
    out, anchors, end = '', [], 0
    for m in TAG.finditer(tagged):
        out += tagged[end:m.start()]
        begin = units(out)
        out += m[2]
        anchors.append(dict(personal=m[1] == '+', predicate=[turn, begin, units(out)]))
        end = m.end()
    out += tagged[end:]
    if not anchors or '[' in out or ']' in out:
        raise ValueError('invalid predicate annotation')
    return out, anchors


def message(key, text, **kwargs):
    return dict(dict(scope=SCOPE, id=key, version=1, text=text, speaker=SELF,
                     allow_context=True), **kwargs)


def cases():
    for family, current, rows in json.loads(DATA.read_text(encoding='utf-8')):
        for index, (kind, old, *replace) in enumerate(rows):
            name = f'{family}-{index}'
            dropped = kind in ('withdrawn', 'branch')
            if bool(replace) != (kind == 'corrected') or len(replace) > 1:
                raise ValueError('bad revision')
            # A foreign utterance is visible to the host only. The old utterance
            # occupies index 1 there but index 0 in the semantic decoder.
            peer = message('visitor', '收到。', speaker='someone')
            first, anchors = targets(old, 1)
            previous = message('prior', first)
            journal = [peer, previous]
            if replace:
                revised, anchors = targets(replace[0], 1)
                previous = message('prior', revised, version=2)
                journal.append(previous)
            if kind == 'branch':
                journal.append(message('child', '我还留着呢。', reply_to=['prior', 1]))
            if dropped:
                journal.append(dict(scope=SCOPE, id='prior', version=2, speaker=SELF, withdrawn=True))
                anchors = []
            latest = message('current', current)
            journal.append(latest)
            active = [peer, latest] if dropped else [peer, previous, latest]
            expected = {a['personal'] for a in anchors}
            group = ('removed' if dropped else 'mixed' if len(expected) == 2 else
                     'self' if expected == {True} else 'nonself')
            yield name, kind, group, journal, active, anchors


def source(active, span):
    if len(span) != 3 or not all(type(v) is int for v in span):
        raise AssertionError('malformed source')
    turn, begin, end = span
    if not 1 <= turn < len(active) or not 0 <= begin < end <= units(active[turn]['text']):
        raise AssertionError('out-of-range or foreign source')
    return active[turn]['text'].encode('utf-16-le')[2 * begin:2 * end].decode('utf-16-le')


def observe(shadow, case):
    name, kind, group, journal, active, anchors = case
    before = deepcopy(journal)
    clean = [dict(speaker=SELF, text=m['text']) for m in active[1:]]
    calls = []
    decode = shadow.analyze_dialogue

    def checked(turns, config):
        if turns != clean or config != dict(mode='candidate', self_speaker=SELF):
            raise AssertionError('wrong input window')
        result = decode(turns, config)
        diag = result['diagnostics']
        if (diag['selected'] != 'candidate' or diag['input_mutations'] or diag['errors']
                or diag['role_decoder'] != 'rank:role-v3'
                or any(diag['stages'].get(s) != 'RUN' for s in ('predicate', 'argument', 'crossturn', 'joint'))):
            raise AssertionError('degraded route')
        calls.append(result['events'])
        return result

    with patch.object(shadow, 'analyze_dialogue', side_effect=checked):
        snap = shadow.build_shadow(journal, scope=SCOPE, self_speaker=SELF, mode='candidate')
    expected = [{k: m[k] for k in ('id', 'version', 'speaker')} for m in active]
    if (len(calls) != 1 or journal != before or not snap['healthy'] or not snap['authorized']
            or snap['selected'] != 'candidate' or snap['sources'] != expected):
        raise AssertionError('source or route drift')

    views = snap['consumer_views']
    core, life = views['core']['events'], views['life']['events']
    reports = views['emotion'].get('self_reports')
    if any(e not in core for e in [*life, *(reports or [])]):
        raise AssertionError('consumer invented a frame')
    for e, raw in zip(core, calls[0], strict=True):
        spans = lambda event: [event['predicate'], *[a['span'] for a in event['arguments']]]
        for s, original in zip(spans(e), spans(raw), strict=True):
            source(active, s)
            if s != [1 + original[0], *original[1:]]:
                raise AssertionError('host span remapping')

    pas, links = snap['pas'], snap['association']
    if pas['current'] != clean[-1] or len(pas['context']) > len(clean) - 1:
        raise AssertionError('changed original or leaked context')
    visible = bool(pas['context'])
    if visible and pas['context'] != [dict(turn=1, text=active[1]['text'])]:
        raise AssertionError('wrong PAS provenance')
    paid = units(active[1]['text']) if visible else 0
    if paid != pas['used_utf16'] or paid > pas['budget_utf16'] or len(links) != int(visible):
        raise AssertionError('PAS cost or association drift')
    earlier = None
    if visible:
        earlier, now = links[0]['earlier'], links[0]['now']
        if earlier[0] != 1 or now[0] != 2 or source(active, earlier) != source(active, now):
            raise AssertionError('theme not grounded')

    def coordinates(events):
        return [e['predicate'] for e in events if e['predicate'][0] < len(active) - 1]

    linked = coordinates(e for e in life if any(
        a['role'] == 'theme' and a['span'] == earlier for a in e['arguments']))
    return snap['engine_version'], dict(id=name, kind=kind, group=group, anchors=anchors,
                                        core=coordinates(core), life=coordinates(life),
                                        self_reports=coordinates(reports) if reports is not None else None,
                                        pas=visible, linked=linked, earlier=earlier, used_utf16=paid)


def summarize(rows):
    """Keep whole-message transport separate from predicate-specific evidence."""
    out = {}
    for group in ('self', 'nonself', 'mixed', 'removed'):
        part = [r for r in rows if r['group'] == group]
        counts = Counter(messages=len(part))
        for r in part:
            for k in ('core', 'life', 'pas'):
                counts[k] += bool(r[k])
            expected = [a['predicate'] for a in r['anchors']]
            counts['unmarked_life'] += sum(p not in expected for p in r['life'])
            for a in r['anchors']:
                prefix = 'allow' if a['personal'] else 'deny'
                counts[prefix] += 1
                for k in ('core', 'life', 'linked', 'self_reports'):
                    if r[k] is not None:
                        counts[prefix + '_' + k] += a['predicate'] in r[k]
        out[group] = dict(counts)
    return out


def run(pin):
    if manifest() != pin:
        raise ValueError('input drift before scoring')
    from s90_lanes.integration import shadow
    versions, rows = zip(*(observe(shadow, case) for case in cases()), strict=True)
    if len(set(versions)) != 1 or len({r['id'] for r in rows}) != len(rows):
        raise AssertionError('mixed engines or duplicate input')
    for name, module in tuple(sys.modules.items()):
        if name.split('.')[0] in ('s90_lanes', 's90_integrated', 'baselines') and getattr(module, '__file__', None):
            if str(Path(module.__file__).resolve().relative_to(ROOT)) not in pin:
                raise ValueError('unfrozen local module')
    if manifest() != pin:
        raise ValueError('input drift after scoring')
    return dict(engine=versions[0], python=platform.python_version(), summary=summarize(rows),
                runs=len(rows), rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pin', type=Path, help='verify against this pin and score, omit to create pin')
    args = parser.parse_args()
    wall, cpu = perf_counter(), process_time()
    result = run(json.loads(args.pin.read_text())) if args.pin else manifest()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    if args.pin:
        print(f'wall_s={perf_counter()-wall:.4f} cpu_s={process_time()-cpu:.4f}', file=sys.stderr)
