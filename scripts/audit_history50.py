"""Independent 20/50-turn audit of selector and one-hop history changes. Synthetic inputs."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.eval.dataset import read_rows
from scripts import history49_slots as slots, stress_selector49 as stress
from scripts.recount_selector45 import digest, ROOT

STRESS = 'cd484033b52173871c564e0561c56a6411b84bc042eb111981a14b02e981c62f'
SLOTS = '64db72ec883f970e891b4bda2b882c00bb225cd719d1fb6fd50404835bc00893'
FILES = (*stress.FILES, 's90_lanes/crossturn/api.py', 's90_lanes/crossturn/controls.py',
         's90_lanes/argument/link.py', 'scripts/history49_slots.py', 'scripts/history48_probe.py',
         'scripts/research_slots16.py', 'scripts/audit_history50.py')
ARMS = ('types', 'base', 'active_root')


def require(criterion, reason):
    if not criterion:
        raise ValueError(reason)


def load(name, expected):
    raw = (ROOT / name).read_bytes()
    require(sha256(raw).hexdigest() == expected, 'input changed')
    return json.loads(raw)


def sources():
    return {f: sha256((ROOT.parents[2] / f).read_bytes()).hexdigest() for f in FILES}


def model():
    old = load('HISTORY49-slots-dev.json', SLOTS)
    rows = read_rows('train')
    require(digest(rows) == old['train'], 'training drift')
    start = process_time_ns()
    weights = slots.fit_slots(slots.fit_rows(rows)['active'], 'root')
    elapsed = round((process_time_ns()-start)/1e6, 3)
    require(digest(weights) == old['weights']['active_root'], 'weights drift')
    return weights, elapsed


def edges(out):
    return {(tuple(x['predicate']), x['role'], tuple(x['span'])) for x in out['triples']
            if x['span'][0] < x['predicate'][0]}


def inspect(turns, anchors, out):
    history = edges(out)
    life = {tuple(x['predicate']) for x in out['consumer_views']['life']['events']}
    events = {tuple(x['predicate']): x for x in out['events']}
    selected = {k for k, x in events.items() if x['memory_eligible']}
    correct = stress.observations(anchors, out)
    details = {}
    for name, (key, _) in anchors.items():
        event = events.get(key, {})
        if not correct[name]['correct']:
            details[name] = dict(reason=event.get('attribution', {}).get('reason'),
                                 revision=event.get('revision_provenance'),
                                 history=sorted(e for e in history if e[0] == key))
    return dict(output=digest(out), **stress.structure(turns, out), errors=details,
                anchors=correct, history=len(history), history_hash=digest(sorted(history)),
                cross=sum(turns[p[0]]['speaker'] != turns[s[0]]['speaker'] for p, _, s in history),
                attached_life=sum(p in life for p, _, _ in history),
                attached_eligible=sum(p in selected for p, _, _ in history))


def delta(before, after):
    def view(out, field):
        return {tuple(e['predicate']) for e in out['events'] if e[field]}
    def life(out):
        return {tuple(e['predicate']) for e in out['consumer_views']['life']['events']}
    def asserted(out):
        return {tuple(e['predicate']) for e in out['events'] if e['factuality'] == 'asserted'}
    changes = {}
    for name, fn in [('history', edges), ('life', life), ('asserted', asserted),
                     ('eligible', partial(view, field='memory_eligible'))]:
        a, b = fn(before), fn(after)
        changes[name] = dict(gained=sorted(b - a), lost=sorted(a - b))
    return changes


def run():
    src = sources()
    old = load('STRESS49-before.json', STRESS)
    weights, fit_ms = model()
    method = partial(slots.extend, weights=weights)
    samples, cases = defaultdict(list), []
    for i, previous in enumerate(old['cases']):
        length, dense, edit = (previous[x] for x in ['length', 'dense', 'edit'])
        turns, anchors = stress.scenario(length, dense, edit)
        require(digest(turns) == previous['input_sha256'], 'case changed')
        results, records = {}, {}
        for name in ARMS[i % 3:] + ARMS[:i % 3]:
            config = dict(stress.BASE_CONFIG, segment_consensus=True) if name != 'types' else stress.BASE_CONFIG.copy()
            refine = method if name == 'active_root' else slots.old.REFINE
            with patch.object(slots.link, 'refine', refine):
                out, elapsed = stress.call(stress.analyze_dialogue, turns, config=config)
            samples[length, dense, name].append(elapsed)
            votes = stress.checked_votes(out, name != 'types')
            records[name] = inspect(turns, anchors, out) | dict(votes=votes)
            if name != 'active_root':
                origin = previous['arms']['types' if name == 'types' else 'vote']
                records[name]['reproduced'] = origin['output_sha256'] == digest(out)
            results[name] = out
        require(stress.compare_votes(results['types']['candidates'], results['base']['candidates'])
                == records['base']['votes'], 'vote drift')
        require(not any(stress.compare_votes(results['base']['candidates'],
                                              results['active_root']['candidates']).values()), 'history drift')
        cases.append(dict(length=length, dense=dense, edit=edit, input=digest(turns), arms=records,
                          selector=delta(results['types'], results['base']),
                          transfer=delta(results['base'], results['active_root'])))
    require(src == sources(), 'changed sources')
    return dict(source_sha256=src, stress=STRESS, slots=SLOTS, train_cpu_ms=fit_ms, weights=digest(weights),
                python=platform.python_version(), peak_kib=slots.old.peak_rss_kib(), cases=cases, generated=0,
                calls=len(cases)*len(ARMS), timings={f'{n}-{d}-{k}': stress.distribution(v)
                                                    for (n, d, k), v in samples.items()})


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, allow_nan=False, ensure_ascii=False))
