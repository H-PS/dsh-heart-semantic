"""Benchmark isolated CPU workers with raw input, then score and probe oracle pools."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .data import ROOT, check_splits, load
from .engine import Engine
from .lattice import LEXICON
from .metrics import measure, summary
from .ranker import MODELS, Ranker


ROUTES = ('S87', 'S88', 'A', 'B', 'S87-empty', 'S88-empty', 'A-local')


def runner(route):
    if route.startswith('S'):
        from .legacy import Legacy
        return Legacy(route)
    return Engine(Ranker.load() if route == 'B' else None, raw=route == 'A-local')


def percentiles(times):
    ordered = sorted(times)
    return {f'p{level}_ms': round(ordered[math.ceil(level * len(times) / 100) - 1] / 1e6, 5)
            for level in (50, 95)} if times else {}


def worker(route, repeats):
    dialogues = json.load(sys.stdin)
    model = runner(route)
    for turns in dialogues[:5]:
        model.run(turns)
    times, wall = [], []
    predictions = []
    for repeat in range(repeats):
        for index, turns in enumerate(dialogues):
            start = time.perf_counter_ns()
            cpu = time.process_time_ns()
            result, _ = model.run(turns)
            times.append(time.process_time_ns() - cpu)
            wall.append(time.perf_counter_ns() - start)
            if repeat == 0:
                predictions.append(result)
            elif result != predictions[index]:
                raise ValueError('non-deterministic inference')
    status = Path('/proc/self/status').read_text().splitlines()
    peak_kib = int(next(line for line in status if line.startswith('VmHWM:')).split()[1])
    weights = MODELS / (route.split('-')[0] + '.json')
    resources = dict(cpu=percentiles(times), wall=percentiles(wall), peak_kib=peak_kib,
                     weights_bytes=weights.stat().st_size if weights.is_file() else 0,
                     lexicon_bytes=0 if route.endswith('empty') else LEXICON.stat().st_size)
    print(json.dumps({'resources': resources, 'predictions': predictions}, ensure_ascii=False))


def score(route, rows, predictions):
    model = runner(route)
    by_domain = defaultdict(Counter)
    oracle_times = []
    for row, prediction in zip(rows, predictions, strict=True):
        oracle = {}
        for event in row['events']:
            predicate = tuple(event['predicate'])
            start = time.process_time_ns()
            oracle[predicate] = model.run(row['turns'], oracle=predicate)
            oracle_times.append(time.process_time_ns() - start)
        counts = measure(row, prediction, oracle)
        by_domain['all'].update(counts)
        by_domain[row['domain']].update(counts)
    return {key: summary(value) for key, value in by_domain.items()}, percentiles(oracle_times)


def verify(split, out):
    rows = load(split)
    report = json.loads((out / 'scores.json').read_text(encoding='utf-8'))
    if report['dataset'] != 'synthetic-' + split:
        raise ValueError('wrong split')
    for route in ROUTES:
        path = out / f'{route}.jsonl'
        predictions = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        if [item['family'] for item in predictions] != [row['family'] for row in rows]:
            raise ValueError('unaligned predictions')
        metrics, _ = score(route, rows, predictions)
        if metrics != report['routes'][route]['metrics']:
            raise ValueError(f'cannot reproduce {route} scores')
    print('Re-scored all saved predictions:', split, 'OK')


def evaluate(split, repeats, out):
    check_splits('train', 'dev', *(['holdout'] if split == 'holdout' else []))
    rows = load(split)
    input_json = json.dumps([row['turns'] for row in rows], ensure_ascii=False)
    out.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    report = dict(dataset='synthetic-' + split, repeats=repeats, machine=platform.machine(),
                  python=platform.python_version(), core=min(os.sched_getaffinity(0)),
                  input_sha256=hashlib.sha256(input_json.encode()).hexdigest(), routes={})
    batches = {}
    for route in ROUTES:
        raw = subprocess.check_output([sys.executable, '-B', '-m', 's89.bench', '--worker', route,
                                      '--repeat', str(repeats)], text=True, cwd=ROOT.parent, env=env, input=input_json)
        batches[route] = json.loads(raw)
    for route, batch in batches.items():
        predictions = batch.pop('predictions')
        batch['metrics'], batch['resources']['oracle_cpu'] = score(route, rows, predictions)
        report['routes'][route] = batch
        metrics = batch['metrics']['all']
        print(route, 'candidate recall', metrics['candidate']['recall'], 'F1', metrics['role']['f1'],
              'history recall', metrics['history']['recall'], 'complete', metrics['complete_accuracy'])
        with (out / f'{route}.jsonl').open('w', encoding='utf-8') as stream:
            for row, output in zip(rows, predictions, strict=True):
                final = len(row['turns']) - 1
                result = {name: [item for item in output[name] if item['predicate'][0] == final]
                          for name in ('events', 'candidates')}
                print(json.dumps(dict(family=row['family'], **result), ensure_ascii=False), file=stream)
    def selection(route):
        result = report['routes'][route]['metrics']['all']
        error = result['wrong_history']
        return result['role']['f1'], result['complete_accuracy'], -(error if error is not None else 1)
    report['selected'] = max(('A', 'B'), key=selection)
    (out / 'scores.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'holdout'], default='dev')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--verify', action='store_true', help='re-score existing JSONL instead of benchmarking')
    parser.add_argument('--worker', choices=ROUTES, help=argparse.SUPPRESS)
    parser.add_argument('--out', type=Path, default=Path('runs'))
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('positive repeat count required')
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    if args.worker:
        worker(args.worker, args.repeat)
    elif args.verify:
        verify(args.split, args.out)
    else:
        evaluate(args.split, args.repeat, args.out)
