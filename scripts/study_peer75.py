"""Compare four terminal reply policies on synthetic, public development probes.

Run in a disposable process: isolating the single branch decision uses a
scoped mock. No host, semantic benchmark families or real messages required.
"""
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import platform
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from threadpoolctl import threadpool_limits

from s90_lanes.integration import peer_journal as engine


def all_turns(window):
    return list(range(len(window)))


def path(window):
    """Follow all explicit edges. This ablation ignores omitted controls."""
    positions = {(r['id'], r['version']): i for i, r in enumerate(window)}
    result, i = [], len(window) - 1
    while i >= 0:
        result.append(i)
        i = positions[window[i]['reply_to']] if 'reply_to' in window[i] else i - 1
    return result[::-1]


def adjacent(window):
    lineage = path(window)
    return lineage if len(lineage) == len(window) else []


def msg(identity, text, speaker='A', parent=None):
    item = dict(scope='R', speaker=speaker, version=1, id=identity, text=text, allow_context=True)
    if parent:
        item['reply_to'] = [parent, 1]
    return item


def trial(rows):
    declaration = dict(scope='R', binding_version=1, members=['A', 'B'])
    return [dict(r, seq=i) for i, r in enumerate([declaration, *rows], 1)]


def probes():
    # Goal: predicate UTF-16 interval, exact source ID and interval for
    # newly attached terminal actor only. All source versions here are 1.
    myself = msg('p', '🧤我洗了床单。')
    other = msg('p', '她洗了床单。')
    interrupt = msg('i', '我洗了毛毯。')
    reply = msg('r', '晒了吗？', 'B', 'p')
    goal = (0, 1, 'p', 1, 2, 3)
    question = msg('q', '你拿了箱子？')
    answer = msg('a', '拿了。', 'B', 'q')
    request = msg('u', '请放下。', 'A', 'a')
    actor = (1, 3, 'q', 1, 0, 1)
    yield 'direct', trial([myself, reply]), goal
    yield 'implicit', trial([other, interrupt, msg('r', '晒了吗？', 'B')]), (0, 1, 'i', 1, 0, 1)
    yield 'third', trial([other, reply]), None
    yield 'nested', trial([question, answer, request]), actor
    yield 'sibling', trial([question, answer, dict(request, reply_to=['q', 1])]), None
    yield 'new', trial([myself, msg('bad', '更正。'), reply, question, answer, request]), actor
    for width in (4, 8, 20, 50):
        padding = [msg(str(i), '嗯。', 'B') for i in range(width-3)]
        yield f'positive-{width}', trial([myself, *padding, interrupt, reply]), goal
        yield f'negative-{width}', trial([other, *padding, interrupt, reply]), None
        yield f'parent-{width}', trial([question, *padding, answer, request]), actor
        yield f'terminal-{width}', trial([question, answer, *padding, request]), actor
        for index, cue in enumerate(('收回上一句。', '更正，我没洗。', '他说的。', '取消。')):
            yield f'control-{index}-{width}', trial([myself, msg('c', cue), *padding, reply]), None


def forks():
    """A retracted topic and a fresh conversation with interleaved replies."""
    old = msg('old', '我取了书。')
    control = msg('stop', '收回上一句。')
    fresh = msg('p', '🧤我洗了床单。')
    stale = msg('late', '嗯。', 'B', 'old')
    child = msg('nested', '嗯。', 'B', 'late')
    reply = msg('r', '晒了吗？', 'B', 'p')
    goal = (0, 1, 'p', 1, 2, 3)
    for width in (6, 20, 50):
        def emit(name, tail, target=None):
            padding = [msg(str(i), '嗯。', 'B') for i in range(width-2-len(tail))]
            return f'{name}-{width}', trial([old, control, *padding, *tail]), target

        yield emit('paired', [fresh, reply], goal)
        yield emit('sibling', [fresh, stale, reply], goal)
        yield emit('descendant', [fresh, stale, child, reply], goal)
        yield emit('edit', [fresh, dict(stale, text='更正。'), reply])
        yield emit('nested-edit', [fresh, stale, dict(child, text='记错了。'), reply])
        yield emit('indirect', [fresh, dict(stale, text='他说的。'), reply])
        yield emit('invalid-target', [fresh, stale, dict(reply, reply_to=['late', 1])])
        yield emit('implicit-gap', [fresh, stale, msg('r', '晒了吗？', 'B')])


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def observed(records, snapshot):
    if (snapshot['scope'] != 'R' or snapshot['binding_version'] != 1
            or snapshot['outcome'] not in ('reviewed', 'unavailable')
            or snapshot['cursor'] != len(records) or snapshot['read_only'] is not True
            or bool(snapshot['changes']) != bool(snapshot['sources'])
            or snapshot['outcome'] == 'unavailable' and snapshot['changes']):
        raise ValueError('invalid projection')
    rows = []
    for source in snapshot['sources']:
        seq = source['seq']
        if (type(seq) is not int or not 1 < seq <= len(records)
                or rows and seq <= rows[-1]['seq']):
            raise ValueError('invalid source sequence')
        row = records[seq - 1]
        if (type(source['version']) is not int or not row['allow_context']
                or any(source[key] != row[key] for key in ('id', 'version', 'speaker'))):
            raise ValueError('incorrect source reference')
        rows.append(row)

    def check(span):
        i, a, b = span
        if any(type(v) is not int for v in span) or not 0 <= i < len(rows):
            raise ValueError('invalid coordinates')
        raw = rows[i]['text'].encode('utf-16-le')
        if not 0 <= a < b <= len(raw) // 2:
            raise ValueError('invalid coordinates')
        raw[2*a:2*b].decode('utf-16-le')

    actual = set()
    for change in snapshot['changes']:
        if (change['memory_eligible'] is not False or change['status'] != 'unknown'
                or change['unresolved'] is not True or not change['witnesses']):
            raise ValueError('assertive role change')
        for span in [change['predicate'], change['before'], change['after'], *change['witnesses']]:
            if span is not None:
                check(span)
        t, a, b = change['predicate']
        if rows[t]['seq'] != len(records):
            raise ValueError('changed a prior decision')
        if change['role'] == 'actor' and change['after'] is not None:
            i, left, right = change['after']
            key = (a, b, rows[i]['id'], rows[i]['version'], left, right)
            if i >= t or change['before'] is not None or key in actual:
                raise ValueError('invalid historical actor')
            actual.add(key)
    return actual


def rates(samples):
    values = sorted(samples)
    n = len(values)
    return [round(values[ceil(n*q)-1]/1e6, 4) for q in (.5, .95, .99)] + [round(n*1e9/sum(values), 2)]


def summarize(data, observations):
    totals, differences = {}, {}
    for key, predictions in observations.items():
        totals[key], differences[key] = Counter(), []
        for (name, records, goal), sample in zip(data, predictions, strict=True):
            if sample['id'] != name:
                raise ValueError('unmatched observation')
            prediction = sample['snapshot']
            actual = observed(records, prediction)
            truth = set() if goal is None else {goal}
            if sample['calls'] != int(prediction['outcome'] == 'reviewed'):
                raise ValueError('unexpected decode count')
            totals[key].update(rows=1, positives=len(truth), calls=sample['calls'],
                               hit=len(actual & truth), fp=len(actual - truth), fn=len(truth - actual))
            if actual != truth:
                differences[key].append(name)
    return dict(totals=totals, differences=differences, timing={
        name: {clock: rates([p[clock] for p in samples]) for clock in ('cpu', 'wall')}
        for name, samples in observations.items()})


def compare(data):
    arms = [all_turns, adjacent, path, engine._branch]
    observations = {arm.__name__: [] for arm in arms}
    before = digest(data)
    engine.review(next(probes())[1], scope='R')
    for i, (name, records, _) in enumerate(data):
        step = i % len(arms)
        for arm in arms[step:] + arms[:step]:
            with patch.object(engine, '_branch', arm), patch.object(
                    engine.api, 'analyze_dialogue', wraps=engine.api.analyze_dialogue) as decode:
                t0, u0 = process_time_ns(), perf_counter_ns()
                prediction = engine.review(records, scope='R')
                cpu, wall = process_time_ns()-t0, perf_counter_ns()-u0
            observations[arm.__name__].append(dict(id=name, calls=decode.call_count, cpu=cpu,
                                                    wall=wall, snapshot=prediction))
    if digest(data) != before:
        raise ValueError('changed inputs')
    return dict(inputs=before, observations=observations, **summarize(data, observations))


def run():
    return dict(probes=compare(list(probes())), forks=compare(list(forks())),
                python=platform.python_version(), generated=0, peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                files={path.name: sha256(path.read_bytes()).hexdigest()
                       for path in map(Path, (__file__, engine.__file__, engine.peer73.__file__))})


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(run(), sort_keys=True, allow_nan=False))
