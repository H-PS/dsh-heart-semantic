"""Rebuild route B and the two original discriminative baselines on train only."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from .data import ROOT, load
from .engine import Engine, decode_path, triples_for
from .lattice import propose
from .memory import State, Utterance
from .ranker import MODELS, dot, pair_features, span_features


def fit(examples, epochs=8):
    """Averaged passive-aggressive updates against the highest loss-augmented rival."""
    weights, totals, changed = Counter(), Counter(), Counter()
    rng = random.Random(89)
    step = 0
    for _ in range(epochs):
        rng.shuffle(examples)
        for positive, rivals in examples:
            step += 1
            negative = max(rivals, key=lambda features: dot(weights, features))
            loss = 1 - dot(weights, positive) + dot(weights, negative)
            if loss <= 0:
                continue
            delta = Counter(positive)
            delta.subtract(negative)
            size = sum(value ** 2 for value in delta.values())
            if not size:
                continue
            rate = min(0.1, loss / size)
            for key, count in delta.items():
                totals[key] += weights[key] * (step - changed[key])
                changed[key] = step
                weights[key] += rate * count
    average = {key: round((totals[key] + weight * (step + 1 - changed[key])) / step, 7)
               for key, weight in weights.items()}
    return {key: weight for key, weight in average.items() if weight}


def train_joint(rows, out):
    spans, frames = [], []
    for row in rows:
        truth = {tuple(event['predicate']): event['roles'] for event in row['events']}
        state = State()

        def collect(cue, pred, slots, candidates, context, turn):
            gold = truth[pred]
            positive, negatives = None, []
            for _, subject, obj in candidates:
                features = pair_features(cue, slots, subject, obj, context, turn)
                if all((list(option.ref.span) if option.ref else None) == gold.get(role)
                       for option, role in ((subject, slots.principal), (obj, 'theme'))):
                    positive = features
                else:
                    negatives.append(features)
            if positive and negatives:
                frames.append((positive, negatives))

        for turn, item in enumerate(row['turns']):
            utterance = Utterance(turn, item)
            path = []
            for cue in propose(utterance.text, state.last, explore=True):
                features = span_features(utterance.text, cue)
                if cue.span(turn, utterance.offsets) in truth:
                    spans.append((features, [()]))
                    path.append(cue)
                else:
                    spans.append(((), [features]))
            _, state, _, _ = decode_path(state, utterance, path, collect=collect)
    model = {'version': 's89-pa-1', 'spans': fit(spans), 'frames': fit(frames),
             'train_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()}
    print(f'B: {len(rows)} dialogues, {len(spans)} spans, {len(frames)} frame competitions', flush=True)
    (out / 'B.json').write_text(json.dumps(model, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8')


def train_legacy(rows, out):
    env = dict(os.environ, PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        data = {'input': [], 'base': [], 'gold': []}
        frontend = Engine(raw=True)
        for row in rows:
            data['input'].append({'turns': row['turns']})
            data['base'].append({'triples': frontend.run(row['turns'])[0]['triples']})
            gold = [dict(event, confidence=1) for event in row['events']]
            data['gold'].append({'triples': triples_for(gold, legacy=True)})
        args = []
        for name, items in data.items():
            path = directory / f'{name}.jsonl'
            path.write_text(''.join(json.dumps(item, ensure_ascii=False) + '\n' for item in items), encoding='utf-8')
            args.extend(['--' + name, path])
        for script, options in [('link87', ['--out', out / 'S87.json']),
                                ('fit88', ['--base-model', out / 'S87.json', '--model-out', out / 'S88.json',
                                           '--diagnostics-out', directory / 'diag.json'])]:
            subprocess.run([sys.executable, '-B', ROOT.parent / script / 'train.py', *args, *options],
                           check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=MODELS)
    parser.add_argument('--legacy', action='store_true', help='also rebuild S87 and S88 (NumPy + sklearn)')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load('train')
    train_joint(rows, args.out)
    if args.legacy:
        train_legacy(rows, args.out)


if __name__ == '__main__':
    main()
