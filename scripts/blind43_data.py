"""Independent annotation integrity and train/dev overlap checks. No inference."""
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
import re
from unicodedata import normalize

from scripts.audit_perspective41 import anchor, load_freeze, require, span


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'reports/s90-final/v3'
DATA = FOLDER / 'blind43/scenes.txt'
SOURCES = {'self', 'other', 'quote', 'reported', 'negative', 'hypothetical', 'question', 'plan'}
ROLES = {'A': 'actor', 'E': 'experiencer'}
MARKS = str.maketrans('', '', '[]{}')


def units(text):
    return sum(1 + (ord(c) > 0xffff) for c in text)


def parse(line, group):
    role, source, script = line.split(' ', 2)
    require(role in ROLES and source in SOURCES and script.strip() == script, 'invalid declaration')
    require(all(script.count(c) == 1 for c in '[]{}'), 'nonunique annotation')
    turns, labels = [], {}
    for i, fragment in enumerate(script.split('|')):
        guest = fragment.startswith('+')
        raw = fragment[1:] if guest else fragment
        text = raw.translate(MARKS)
        require(text.strip() and '+' not in text, 'invalid turn')
        turns.append(dict(speaker='guest' if guest else 'user', text=text))
        for key, pattern in (('subject', r'\[([^\[\]{}]+)\]'), ('predicate', r'\{([^\[\]{}]+)\}')):
            found = re.search(pattern, raw)
            if found:
                prefix = raw[:found.start()].translate(MARKS)
                literal = found[1]
                # Count even overlapping occurrences before this exact mark. Cross-check
                # codepoint arithmetic against the independent UTF-16 byte anchor.
                occ = sum(text.startswith(literal, j) for j in range(len(prefix)))
                labels[key] = [i, literal, occ]
                direct = span(turns, [i, units(prefix), units(prefix + literal)])
                require(anchor(turns, labels[key]) == direct, 'UTF-16 anchor disagreement')
    require(set(labels) == {'subject', 'predicate'}, 'malformed annotations')
    p, a = (anchor(turns, labels[key]) for key in ('predicate', 'subject'))
    require(p[0] == len(turns)-1 and (a[0], a[2]) <= (p[0], p[1]), 'invalid temporal order')
    own = source == 'self'
    if own:
        require(labels['subject'][1] == '我' and turns[p[0]]['speaker'] == turns[a[0]]['speaker'] == 'user',
                'invalid first-person assertion')
    return dict(group=group, source=source, role=ROLES[role], life=own, emotion=own and role == 'E',
                history=a[0] < p[0], turns=turns, **labels)


def load():
    rows, groups = [], []
    for line in DATA.read_text(encoding='utf-8').splitlines():
        if line.startswith('# '):
            require(line[2:] and line[2:] not in groups, 'duplicate or blank group')
            groups.append(line[2:])
        else:
            require(groups, 'missing group')
            rows.append(parse(line, groups[-1]))
    require(len(rows) == len({row['turns'][-1]['text'] for row in rows}) == 100, 'incomplete population')
    return rows


def inventory(rows):
    return dict(scenes=len(rows), turns=sum(len(r['turns']) for r in rows),
                groups=dict(Counter(r['group'] for r in rows)), sources=dict(Counter(r['source'] for r in rows)),
                roles=dict(Counter(r['role'] for r in rows)), history=sum(r['history'] for r in rows),
                multiturn=sum(len(r['turns']) > 1 for r in rows),
                long=sorted(len(r['turns']) for r in rows if len(r['turns']) >= 20),
                life=sum(r['life'] for r in rows), emotion=sum(r['emotion'] for r in rows))


def trigrams(text):
    s = ''.join(c for c in normalize('NFKC', text).casefold() if c.isalnum())
    return set(zip(s, s[1:], s[2:]))


def overlap(rows):
    """Only the named development sources. No gold needed for comparison."""
    prior = [trigrams(turn['text']) for split in ('train', 'dev')
             for line in (ROOT / 's90_lanes/eval/data' / split / 'rows.jsonl').read_bytes().splitlines()
             for turn in json.loads(line)['turns']]
    prior.extend(trigrams(r['turns'][-1][1]) for group in load_freeze()['groups'].values() for r in group)
    new = [trigrams(r['turns'][-1]['text']) for r in rows]
    require(all(new), 'insufficient text')

    def maximum(pairs):
        return round(max(len(a & b)/len(a | b) for a, b in pairs), 6)
    return dict(reference_texts=len(prior), max_within=maximum(combinations(new, 2)),
                max_against_prior=maximum(product(new, prior)))


if __name__ == '__main__':
    population = load()
    print(json.dumps(dict(counts=inventory(population), overlap=overlap(population)), indent=2))
