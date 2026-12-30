"""Post-selection analysis of immutable JSONL outputs; no model loading or fitting."""

import json
import random
from collections import Counter

from link87.core import surface

from .data import ROOT, load
from .metrics import equal_frame, ratio, triples


def read_frames(rows, path):
    saved = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    if [row['family'] for row in rows] != [row['family'] for row in saved]:
        raise ValueError('unaligned families')
    return saved


def frame_map(row):
    return {tuple(event['predicate']): event for event in row['events']}


def resample(rows, batches):
    if len(rows) != len({row['family'] for row in rows}):
        raise ValueError('bootstrap expects one holdout dialogue per family')
    counts = []
    for index, row in enumerate(rows):
        truth = triples(frame_map(row))
        pair = []
        for batch in batches:
            predicted = triples(frame_map(batch[index]))
            pair.extend((2 * len(predicted & truth), len(truth) + len(predicted)))
        counts.append(pair)
    rng = random.Random(89)
    deltas = []
    for _ in range(10000):
        sample = rng.choices(counts, k=len(counts))
        hits_a, total_a, hits_b, total_b = map(sum, zip(*sample))
        deltas.append(hits_b / total_b - hits_a / total_a)
    deltas.sort()
    return [round(deltas[point], 6) for point in (249, 9749)]


def diagnose():
    directory = ROOT / 'results'
    rows = load('holdout')
    known = {surface(row['turns'], event['predicate']) for row in load('train') for event in row['events']}
    batches = [read_frames(rows, directory / f'{route}.jsonl') for route in ('A', 'B')]
    stats = json.loads((directory / 'scores.json').read_text())['routes']['B']['metrics']['all']
    counts = stats['role']['breakdown']
    possible = counts['misranked'] + counts['hit']
    gold = sum(counts.values())
    groups = {'seen': Counter(), 'unseen': Counter()}
    memory = Counter()
    for row, output in zip(rows, batches[1], strict=True):
        truth, predicted = frame_map(row), frame_map(output)
        candidates = {tuple(item['predicate']) for item in output['candidates']}
        for pred, event in truth.items():
            group = groups['seen' if surface(row['turns'], pred) in known else 'unseen']
            group['events'] += 1
            group['candidates'] += int(pred in candidates)
            group['selected'] += int(pred in predicted)
            group['complete'] += int(pred in predicted and equal_frame(event, predicted[pred]))
        for pred, event in predicted.items():
            if event['memory_eligible']:
                memory['eligible'] += 1
                memory['complete'] += int(pred in truth and equal_frame(truth[pred], event))
    return dict(paired_B_minus_A_95=resample(rows, batches), B_by_train_predicate=groups,
                B_eligible_frames=memory, B_fixed_pool_max_tp=possible,
                B_fixed_pool_f1_bound=ratio(2 * possible, possible + gold))


if __name__ == '__main__':
    print(json.dumps(diagnose(), ensure_ascii=False, indent=2))
