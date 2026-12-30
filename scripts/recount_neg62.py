"""Verify the retired paired experiment, without importing model or scorer."""
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'reports/s90-final/v3/neg60-independent'


def check(ok, field):
    if not ok:
        raise ValueError('neg60 recount mismatch: ' + field)


def digest(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
    return sha256(text.encode()).hexdigest()


def parse(line, t):
    """Accumulate UTF-16 units directly, without regex tokenization."""
    length = start = 0
    end = None
    plain, labels, cues = [], [], []
    for char in line:
        if end == char:
            check(start < length, 'empty annotation')
            (cues if end == ']' else labels).append([t, start, length])
            end = None
        elif char in '*[]':
            check(not end and char != ']', 'nesting')
            end, start = ('*' if char == '*' else ']'), length
        else:
            length += 1 + (ord(char) > 0xffff)
            plain.append(char)
    check(len(labels) == 1 and not end, 'target')
    return ''.join(plain), labels[0], cues


def rows(pairs, source):
    # The common background is a tuple literal in the pinned evaluation script.
    tree = ast.parse(source)
    background, = (ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and isinstance(n.targets[0], ast.Name) and n.targets[0].id == 'BACKGROUND')
    groups = Counter()
    result = []
    distinct = set()
    for i, (group, prompt, negative, positive) in enumerate(pairs):
        n = (2, 20, 50)[i % 3]
        groups[group, n] += 1
        targets = set()
        family_texts = [prompt]
        for reply, denied in ((negative, True), (positive, False)):
            text, pred, cues = parse(reply, n - 1)
            family_texts.append(text)
            targets.add(text.encode('utf-16-le')[2*pred[1]:2*pred[2]])
            check((len(cues) % 2 == 1) == denied, 'polarity')
            lines = [*background[:n-2], prompt, text]
            check(len(lines) == n, 'background length')
            turns = [dict(text=s, speaker=('peer', 'user')[j % 2]) for j, s in enumerate(lines)]
            result.append(dict(family=i, group=group, predicate=pred, cues=cues, turns=turns,
                               flags=[denied, group == 'quote', group == 'condition']))
        check(len(targets) == 1, 'different targets')
        for text in family_texts:
            key = ''.join(c for c in normalize('NFKC', text).casefold() if c.isalnum())
            check(key and key not in distinct, 'repeated text')
            distinct.add(key)
    categories = ('focus', 'modifier', 'reverse', 'boundary', 'quote', 'condition')
    check(groups == Counter({(g, n): 2 for g in categories for n in (2, 20, 50)}), 'paired strata')
    return result


def inspect(row, obs):
    turns = row['turns']
    check(digest(turns) == obs['turns'], 'dialogue order')
    raw = turns[-1]['text'].encode('utf-16-le')

    def span(s):
        check(type(s) is list and len(s) == 3 and all(type(i) is int for i in s)
              and s[0] == len(turns)-1 and 0 <= 2*s[1] < 2*s[2] <= len(raw), 'span')
        raw[2*s[1]:2*s[2]].decode('utf-16-le')
        return tuple(s)

    def frame(h):
        check(type(h) is str and re.fullmatch('[a-f0-9]{64}', h), 'frame')
        return h

    writable = Counter(map(frame, obs['writable']))
    proposals = set(map(span, obs['proposals']))
    check(len(proposals) == len(obs['proposals']), 'duplicate proposal')
    emitted = {}
    seen_frames = set()
    for event in obs['events']:
        pred = span(event['predicate'])
        check(pred in proposals and pred not in emitted, 'selection')
        check(len(event['flags']) == 3 and all(type(b) is bool for b in
              [*event['flags'], event['eligible'], event['life']]), 'boolean')
        check((frame(event['frame']) in writable) == event['eligible']
              and (event['eligible'] or not event['life']), 'eligibility')
        check(event['frame'] not in seen_frames, 'duplicate event digest')
        seen_frames.add(event['frame'])
        for cue in event['cues']:
            span(cue)
        emitted[pred] = event

    p = span(row['predicate'])
    denied, quoted, conditional = row['flags']
    risky = denied or quoted or conditional
    e = emitted.get(p, {})
    neg = e.get('flags', [None])[0]
    correct = neg is denied
    exact_cue = correct and row['cues'] == e['cues']
    exact = (exact_cue and e['flags'] == row['flags']
             and e['source'] == ('reported' if quoted else 'speaker')
             and e['factuality'] == ('not_asserted' if risky else 'asserted')
             and not (risky and e['eligible']))
    return dict(rows=1, offered=p in proposals, selected=p in emitted, gold=denied, risk=risky,
                predicted=neg is True, tp=neg is True and denied, fp=neg is True and not denied,
                polarity=correct, exact_cue=exact_cue, exact=exact,
                risk_asserted=risky and e.get('factuality') == 'asserted',
                risk_eligible=risky and e.get('eligible', False), risk_life=risky and e.get('life', False),
                eligible=e.get('eligible', False), writable=writable.total())


def metrics(data, observations, reference):
    groups, paired = defaultdict(Counter), defaultdict(list)
    for row, obs, base in zip(data, observations, reference, strict=True):
        now, old = inspect(row, obs), inspect(row, base)
        # Count changes in the full-dialogue multiset, including repeated frames.
        delta = Counter(obs['writable'])
        delta.subtract(base['writable'])
        now.update(gains=now['exact'] > old['exact'], losses=now['exact'] < old['exact'],
                   new_writable=(+delta).total(), lost_writable=(-delta).total())
        paired[row['family']].append(now)
        for name in (row['group'], str(len(row['turns'])), 'denied' if now['gold'] else 'affirmed', 'all'):
            for k, value in now.items():
                groups[name][k] += int(value)
    check(paired and all([r['gold'] for r in v] == [True, False] for v in paired.values()), 'pair order')
    groups['all'].update(pairs=len(paired),
                         pair_exact=sum(a['exact'] and b['exact'] for a, b in paired.values()),
                         pair_polarity=sum(a['polarity'] and b['polarity'] for a, b in paired.values()))
    for g in groups.values():
        tp, fp, fn = g['tp'], g['fp'], g['gold'] - g['tp']
        for k, numer, denom in (('precision', tp, tp+fp), ('recall', tp, tp+fn), ('f1', 2*tp, 2*tp+fp+fn)):
            g[k] = round(numer/denom, 6) if denom else None
    return dict(groups)


def compare(data, base, trial):
    """Post hoc counts only. Do not credit changes to unannotated propositions."""
    changes, prior_turns, families = Counter(), Counter(), defaultdict(list)
    for row, old, new in zip(data, base, trial, strict=True):
        before, after = inspect(row, old), inspect(row, new)
        families[row['family']].append((before, after))
        changes['proposal_rows_changed'] += old['proposals'] != new['proposals']
        frames = [{tuple(e['predicate']): e for e in o['events']} for o in (old, new)]
        left, right = frames
        changes['selection_rows_changed'] += list(left) != list(right)
        # Remove one occurrence per eligible last-turn event before comparing the rest.
        remaining = [Counter(o['writable']) - Counter(e['frame'] for e in o['events'] if e['eligible'])
                     for o in (old, new)]
        prior_turns['lost_writable'] += (remaining[0] - remaining[1]).total()
        prior_turns['new_writable'] += (remaining[1] - remaining[0]).total()
        for p in left.keys() | right.keys():
            label = 'target' if p == tuple(row['predicate']) else 'unlabeled'
            a, b = left.get(p, {}), right.get(p, {})
            changes[label + '_last_turn_changed'] += a != b
            changes[label + '_eligibility_lost'] += a.get('eligible', False) > b.get('eligible', False)
            changes[label + '_eligibility_gained'] += a.get('eligible', False) < b.get('eligible', False)

    paired = Counter()
    for family in families.values():
        check(len(family) == 2 and family[0][0]['gold'] and not family[1][0]['gold'], 'comparison pairs')
        old_pair, new_pair = zip(*family, strict=True)
        prior, current = (all(r['exact'] for r in pair) for pair in (old_pair, new_pair))
        paired['gained'] += current and not prior
        paired['lost'] += prior and not current
        paired['both_passed'] += prior and current
        paired['both_failed'] += not prior and not current
        for name, records in (('base', old_pair), ('trial', new_pair)):
            for stage in ('offered', 'selected'):
                paired[name + '_' + stage] += all(r[stage] for r in records)
    return dict(last_turn=changes, prior_turns=prior_turns, pairs=paired)


def timings(ns):
    check(len(ns) == 72 and all(type(v) is int and v > 0 for v in ns), 'timings')
    ranked = sorted(ns)
    # Ranks 36, 69, 72 for the registered sample size of 72.
    return dict(ms=[round(ranked[j]/1e6, 3) for j in (35, 68, 71)],
                first_ms=round(ns[0]/1e6, 3), per_cpu_s=round(72e9/sum(ns), 3))


def recount(data, report):
    arms = report['arms']
    check(len(data) == 72 and set(arms) == {'base', 'trial'} and
          all(type(report[k]) is int for k in ('generated', 'calls', 'peak_kib')) and report['generated'] == 0 and
          report['calls'] == 144 and report['peak_kib'] > 0, 'coverage')
    base = arms['base']['observations']
    results = {}
    for name, arm in arms.items():
        observations = arm['observations']
        check(digest(observations) == arm['digest'], 'records')
        check(digest(timings(arm['ns'])) == digest(arm['cpu']), 'CPU')
        grouped = metrics(data, observations, base)
        check(digest(grouped) == digest(arm['metrics']), 'metrics')
        results[name] = dict(cells=sum(map(len, grouped.values())), totals=grouped['all'], cpu=arm['cpu'],
                             strata={k: v for k, v in grouped.items() if k != 'all'})
    results['posthoc'] = compare(data, base, arms['trial']['observations'])
    results['archive'] = {k: report[k] for k in ('generated', 'calls', 'peak_kib', 'pin', 'tree')}
    return results


def verify():
    hashes = {
        'freeze.json': '7734aa01a0b704b918a6acff24dd929f064e43f72227d3dea0318b476a22d91d',
        'model.json': 'ebd615a9d39cfa6ef9212ebfbb3ae34ba54e93bd0566fd98eb30d0788d59abfe',
        'results.json': '80a204800e6e0a45fff07a23b8e96f17b8e371e3be226b20fd12908b76ceb32e',
        'supplement.sha256': '9e0b93b938841b901227b19212bbd967055bfbaede0abd51cd6b4def59acfe14',
    }
    bundle = {}
    for name, expected in hashes.items():
        content = (DIR/name).read_bytes()
        check(sha256(content).hexdigest() == expected, name)
        if name.endswith('.json'):
            bundle[name] = json.loads(content)
    pin, report = bundle['freeze.json'], bundle['results.json']
    check(report['pin'] == digest(pin) and report['tree'] == digest(bundle['model.json']), 'manifests')
    for path, expected in pin['files'].items():
        check(sha256((ROOT/path).read_bytes()).hexdigest() == expected, 'evaluation file')
    data = rows(json.loads((DIR/'pairs.json').read_bytes()), (ROOT/'scripts/independent_neg60.py').read_bytes())
    check(digest(data) == pin['rows'], 'annotation')
    results = recount(data, report)
    results['archive']['files'] = hashes
    return results


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2, sort_keys=True, allow_nan=False))
