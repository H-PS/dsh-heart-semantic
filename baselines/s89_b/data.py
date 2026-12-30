"""Compile the small original synthetic corpus. No model imports or inference."""

import hashlib
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
ROLES = ('actor', 'theme', 'experiencer', 'time', 'result')


def span_for(turns, token, default):
    prefix, separator, value = token.partition(':')
    turn = int(prefix) if separator else default
    if not 0 <= turn <= default:
        raise ValueError('invalid or future annotation')
    surface, _, occurrence = (value if separator else token).partition('#')
    text = turns[turn]['text']
    matches = list(re.finditer(re.escape(surface), text))
    if not surface or not matches or (len(matches) != 1 and not occurrence):
        raise ValueError(f'absent or ambiguous {token} in {text}')
    match = matches[int(occurrence or '1') - 1]
    return [turn] + [len(text[:offset].encode('utf-16-le')) // 2 for offset in match.span()]


def parse(line):
    head, *frames = line.strip().split('|')
    family, domain, *utterances = head.split()
    if domain not in ('chat', 'memory', 'qa', 'task') or len(utterances) < 2:
        raise ValueError(head)
    turns = [dict(zip(('speaker', 'text'), item.split(':', 1), strict=True)) for item in utterances]
    events = []
    for frame in frames:
        word, actor, theme, *tags = frame.split()
        predicate = span_for(turns, word, len(turns) - 1)
        options = dict(tag.split('=', 1) for tag in tags)
        flags = set(options.pop('f', ''))
        lemma = options.pop('i', None)
        if flags - set('nqhup') or options.keys() - {'e', 't', 'r'}:
            raise ValueError(frame)
        values = [actor, theme] + [options.get(short, '-') for short in ('e', 't', 'r')]
        roles = {role: span_for(turns, token, predicate[0])
                 for role, token in zip(ROLES, values) if token != '-'}
        status = ('not_asserted' if flags & set('nqh') else 'unknown' if 'u' in flags
                  else 'possible' if 'p' in flags else 'asserted')
        events.append(dict(predicate=predicate, roles=roles, negated='n' in flags,
                           quoted='q' in flags, hypothetical='h' in flags,
                           factuality=status, implicit=bool(lemma), lemma=lemma))
    if len({tuple(event['predicate']) for event in events}) != len(events):
        raise ValueError('duplicate predicate')
    return dict(family=family, domain=domain, turns=turns, events=events)


def load(split):
    if split == 'train':
        from .synthetic import examples
        lines = examples()
    elif split in ('dev', 'holdout'):
        path = DATA / f'{split}.txt'
        if split == 'holdout' and hashlib.sha256(path.read_bytes()).hexdigest() != (DATA / 'holdout.sha256').read_text().strip():
            raise ValueError('holdout changed')
        lines = path.read_text(encoding='utf-8').splitlines()
    else:
        raise ValueError(split)
    rows = [parse(line) for line in lines if line.strip()]
    if split != 'train' and any(event['predicate'][0] != len(row['turns']) - 1
                                for row in rows for event in row['events']):
        raise ValueError('evaluation only labels the final turn')
    return rows


def check_splits(*splits):
    owners = {}
    dialogues = set()
    for split in splits:
        rows = load(split)
        for row in rows:
            texts = tuple(re.sub(r'\W', '', turn['text']).casefold() for turn in row['turns'])
            if texts in dialogues:
                raise ValueError('duplicate dialogue')
            dialogues.add(texts)
            for key in [row['family'], *zip(texts, texts[1:])]:
                if owners.setdefault(key, split) != split:
                    raise ValueError(f'overlap: {key}')
        print(split, len(rows), 'dialogues', len({row['family'] for row in rows}), 'families',
              sum(len(row['events']) for row in rows), 'events')


if __name__ == '__main__':
    check_splits('train', 'dev', 'holdout')
