"""Fit subject type models from existing train partitions and original contrast pairs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

from baselines.s89_b.data import load as external
from s90_integrated.schema import utf16_offsets
from s90_lanes.argument.corpus import load
from s90_lanes.argument.subject_type import features, window
from s90_lanes.eval.dataset import read_rows
from s90_lanes.ranking import fit, probability
from scripts.study_state42 import payload


def contrasts():
    # Position-matched positives and agentive distractors. Each row marks one predicate only.
    pairs = (
        ('发烧', '发信'), ('心酸', '用心'), ('牙痛', '拔牙'), ('发冷', '冷藏'),
        ('头晕', '摇头'), ('恐慌', '恐吓'), ('内疚', '道歉'), ('疲劳', '劳动'),
        ('心烦', '谈心'), ('心疼', '开门'), ('忧虑', '讨论'), ('委屈', '弯腰'),
        ('困倦', '围困'), ('过敏', '经过'), ('焦急', '催促'), ('口渴', '漱口'),
        ('难堪', '为难'), ('伤感', '划伤'), ('发愁', '发言'), ('激动', '移动'),
        ('怀念', '念书'), ('想家', '搬家'), ('心慌', '慌忙出发'), ('疲倦', '回家'),
        ('眩晕', '转身'), ('烦躁', '跑步'), ('沮丧', '离开'), ('发热', '发车'),
        ('发怵', '发问'), ('寒心', '鼓掌'), ('失落', '降落'), ('失望', '眺望'),
        ('欣慰', '安慰'), ('酸痛', '揉肩'), ('憋屈', '练拳'), ('背痛', '背书'),
    )
    degree = set('心酸 内疚 疲劳 心疼 忧虑 委屈 困倦 焦急 口渴 难堪 伤感 激动 怀念 想家 疲倦 烦躁 沮丧 寒心 失落 失望 欣慰 憋屈'.split())
    for pair in pairs:
        for word, label in zip(pair, (1, 0), strict=True):
            for prefix, suffix in (('店员', '了'), ('我后来', ''), ('阿周', '吗')):
                yield word, prefix, suffix, label
            if label and word in degree:
                yield word, '她格外', '', label


def examples(source):
    for row in source:
        for event in row.get('gold', row)['events']:
            if event.get('implicit'):
                continue
            roles = set(event.get('roles', {})) | {a['role'] for a in event.get('arguments', [])}
            if len(roles & {'actor', 'experiencer'}) != 1:
                continue
            turn, start, end = event['predicate']
            text = row['turns'][turn]['text']
            yield *window(text, utf16_offsets(text), start, end), int('experiencer' in roles)


def samples(*, use_b=True, extend=True):
    rows = list(examples(read_rows('train') + load('train')))
    if use_b:
        rows.extend(examples(external('train')))
    if extend:
        rows.extend(contrasts())
    # Give repeated templates with identical training signals just one vote.
    seen = set()
    for word, left, right, label in rows:
        vector = features(word, left, right)
        key = tuple(sorted(vector.items())), label
        if key not in seen:
            yield word, vector, label
            seen.add(key)


def estimate(rows, mode='full'):
    vectors, labels = [], []
    for _, vector, label in rows:
        if mode == 'lexical':
            vector = {k: v for k, v in vector.items() if k.startswith('word:')}
        elif mode == 'structure':
            vector = {k: v for k, v in vector.items() if ':' not in k}
        elif mode == 'subword':
            vector = {k: v for k, v in vector.items() if ':' in k}
        elif mode != 'full':
            raise ValueError('unknown experiment')
        vectors.append(vector)
        labels.append(label)
    return fit(vectors, labels, positive_cost=1.)


def crossfit(rows, mode):
    # All occurrences and contexts of a word are withheld in its test fold.
    fold = {word: int(sha256(word.encode()).hexdigest(), 16) % 5 for word, _, _ in rows}
    counts = Counter()
    for i in range(5):
        model = estimate([r for r in rows if fold[r[0]] != i], mode)
        for word, vector, expected in rows:
            if fold[word] == i:
                predicted = probability(model, vector) > .5
                counts[('t' if predicted == expected else 'f') + ('p' if predicted else 'n')] += 1
    return dict(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='new file for the full model')
    args = parser.parse_args()
    rows = list(samples())
    print(len(rows), len({x[0] for x in rows}), sum(r[2] for r in rows))
    for mode in ('structure', 'lexical', 'subword', 'full'):
        model = estimate(rows, mode)
        print(mode, crossfit(rows, mode), len(payload(model)), sha256(payload(model)).hexdigest())
        if mode == 'full' and args.output:
            with args.output.open('xb') as handle:
                handle.write(payload(model))
