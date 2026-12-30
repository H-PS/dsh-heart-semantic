"""Independent, offline recount of paired, pinned experience audits without engine imports."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'reports/s90-final/v3'
BEFORE_PIN = '57f4e41b7bc3c374051a1f30be639bcccbdac21172cdf8e1981ebdeb6ad7f83b'
CASES = DIR / 'EXPERIENCE24-cases.json'
SCORER = ROOT / 'scripts/audit_experience24.py'


def require(condition, why):
    if not condition:
        raise ValueError(why)


def parse(text):
    """Read the signs one code point at a time and record half-open UTF-16 boundaries."""
    result, labels = [], []
    start, position = None, 0
    chars = iter(text)
    for char in chars:
        if char == '[':
            sign = next(chars, None)
            require(start is None and sign in ('+', '-'), 'invalid label')
            start = position
        elif char == ']':
            require(start is not None and start < position, 'empty or stray label')
            labels.append(dict(predicate=[1, start, position], personal=sign == '+'))
            start = None
        else:
            result.append(char)
            position += 1 + (ord(char) > 0xffff)
    require(labels and start is None, 'no labels or incomplete label')
    return ''.join(result), labels


def expected(cases):
    rows = {}
    for family, current, contrasts in cases:
        for index, (kind, *versions) in enumerate(contrasts):
            key = f'{family}-{index}'
            require(key not in rows and len(versions) == 1 + (kind == 'corrected'), 'bad journal')
            old, targets = parse(versions[-1])
            if kind in {'withdrawn', 'branch'}:
                old, targets = '', []
            signs = {a['personal'] for a in targets}
            group = ('removed' if not signs else 'mixed' if len(signs) > 1 else
                     'self' if True in signs else 'nonself')
            rows[key] = kind, group, old, current, targets
    return rows


def slice_text(text, span):
    require(isinstance(span, list) and len(span) == 3 and all(type(n) is int for n in span),
            'invalid coordinate')
    turn, begin, end = span
    data = text.encode('utf-16-le')
    require(turn == 1 and 0 <= begin < end <= len(data) // 2, 'invalid span')
    return data[2 * begin:2 * end].decode('utf-16-le')


def recount(result, reference):
    rows = {r['id']: r for r in result['rows']}
    require(rows.keys() == reference.keys() and result['runs'] == len(result['rows']) == len(rows),
            'unexpected or repeated row')
    reports = {row['self_reports'] is not None for row in rows.values()}
    require(len(reports) == 1, 'inconsistent self_reports availability')
    fields = ('core', 'life', 'linked') + (('self_reports',) if True in reports else ())
    totals = {}
    for key, (kind, group, old, current, targets) in reference.items():
        r = rows[key]
        require((r['kind'], r['group'], r['anchors']) == (kind, group, targets), 'label drift')
        for field in fields:
            for coord in r[field]:
                slice_text(old, coord)
                require(coord in r['core'], 'frame missing in Core')
        require(all(coord in r['life'] for coord in r['self_reports'] or ()), 'unverified self report')
        require(type(r['pas']) is bool and r['pas'] == (r['earlier'] is not None), 'PAS metadata')
        require(all(r['pas'] and coord in r['life'] for coord in r['linked']), 'ungrounded link')
        if r['pas']:
            require(slice_text(old, r['earlier']) in current, 'theme missing in current')
        require(r['used_utf16'] == (len(old.encode('utf-16-le')) // 2 if r['pas'] else 0), 'PAS cost')
        counts = totals.setdefault(group, Counter())
        counts['messages'] += 1
        counts['core'] += int(bool(r['core']))
        counts['life'] += int(bool(r['life']))
        counts['pas'] += int(r['pas'])
        counts['unmarked_life'] += sum(all(c != a['predicate'] for a in targets) for c in r['life'])
        for target in targets:
            sign = 'allow' if target['personal'] else 'deny'
            counts[sign] += 1
            for field in fields:
                counts[f'{sign}_{field}'] += int(target['predicate'] in r[field])
    require({g: dict(counts) for g, counts in totals.items()} == result['summary'], 'summary mismatch')
    return rows


def paired(reference, before, after):
    """A hit means an observed output. Hits on a deny target are errors."""
    changes = {}
    for key, (_, group, _, _, targets) in reference.items():
        def record(metric, left, right):
            cell = ('retained' if right else 'lost') if left else ('gained' if right else 'absent')
            changes.setdefault(group, {}).setdefault(metric, Counter())[cell] += 1

        left, right = before[key], after[key]
        record('pas', left['pas'], right['pas'])
        for a in targets:
            sign = 'allow' if a['personal'] else 'deny'
            for field in ('core', 'life', 'linked'):
                record(f'{sign}_{field}', a['predicate'] in left[field], a['predicate'] in right[field])
    return changes


def main():
    original = (DIR / 'EXPERIENCE24-before-pin.json').read_bytes()
    require(sha256(original).hexdigest() == BEFORE_PIN, 'baseline manifest drift')
    before_pin = json.loads(original)
    after_pin = json.loads((DIR / 'EXPERIENCE25-after-pin.json').read_bytes())
    for path in (CASES, SCORER):
        name = path.relative_to(ROOT).as_posix()
        require(sha256(path.read_bytes()).hexdigest() == before_pin[name] == after_pin[name],
                'scoring protocol changed')
    reference = expected(json.loads(CASES.read_bytes()))
    before, after = [recount(json.loads((DIR / f'EXPERIENCE25-{stage}.json').read_bytes()), reference)
                     for stage in ('before', 'after')]
    return dict(changed=sorted(k for k in before_pin.keys() | after_pin.keys()
                               if before_pin.get(k) != after_pin.get(k)),
                pairs=len(reference), transitions=paired(reference, before, after))


if __name__ == '__main__':
    print(json.dumps(main(), sort_keys=True, indent=2))
