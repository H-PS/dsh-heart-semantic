"""Frozen, isolated CPU evaluation of location inheritance on synthetic pairs."""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

from scripts import blind55, blind57_data as data, study_origin56 as study
from scripts.blind55 import digest, old, prior, require, surface

ROOT = Path(__file__).resolve().parents[1]
FOLDER = blind55.FOLDER
PIN = FOLDER / 'BLIND57-freeze.json'
RESULT = FOLDER / 'BLIND57-results.json'
ARMS = ('guard', 'shared', 'valency', 'postposition')


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest():
    _, train, dev = prior.manifest()
    rows = list(data.cases())
    checks = data.overlap(train, dev, rows)
    require(checks['repeated_reply_rows'] == 0, 'prior reply')
    files = study.origin.support.inventory()
    for target in (Path(__file__).resolve(), Path(data.__file__), Path(study.__file__),
                   Path(study.origin.__file__), Path(blind55.__file__), FOLDER / 'BLIND57-protocol.md',
                   ROOT / 'scripts' / 'test_blind57.py'):
        files[str(target.relative_to(ROOT))] = file_hash(target)
    require(ARMS == study.ARMS, 'method drift')
    return dict(arms=list(ARMS), files=files, inputs=digest(rows), checks=checks, cases=len(rows),
                reference=digest([r['turns'] for r in data.references()]), train=digest(train),
                dev=digest(dev), weights=blind55.MODEL, stems=digest(study.learn(train)))


def infer(inputs, method, guard):
    """Observe source proposals returned by the actual extraction function."""
    require(all(set(t) == {'speaker', 'text'} for r in inputs for t in r['turns'])
            and all(set(r) == {'id', 'turns'} and r['id'] == i for i, r in enumerate(inputs)), 'fields')
    batch = deepcopy(inputs)
    seen, pairs = [], []
    extract = study.origin.heads

    def trace(turns, *args, **kwargs):
        seen.append(turns)
        return method(turns, *args, **kwargs)

    def capture(turns, *args, **kwargs):
        require(len(seen) == len(pairs) + 1 and seen[-1] == turns, 'unexpected extraction')
        found = extract(turns, *args, **kwargs)
        pairs.append(sorted(key for key, _ in found.values()))
        return found

    with study.origin.support.guarded(True), patch.object(study.origin, 'heads', capture):
        outputs, perf = old.run(batch, trace)
    require(batch == inputs and list(outputs) == list(range(len(inputs))), 'batch drift')
    require(seen == [r['turns'] for r in inputs] and len(pairs) == (0 if guard else len(seen)),
            'method bypassed')
    return outputs, pairs or [[] for _ in inputs], perf


def projection(row, out, pairs):
    study.stress.structure(row['turns'], out)
    obs = blind55.project(row, out)
    index = len(row['turns']) - 1
    derived, active = [], []
    for item in out['argument_candidates']:
        p, role, s = old.key(item)
        if p[0] == index and study.origin.SOURCE in item['evidence']:
            require(role == 'location' and s[0] < index, 'unexpected origin tag')
            derived.append((p, s))
            if item['confidence'] > 0:
                require(study.origin.SHARED in item['evidence'], 'unmarked transfer')
                active.append((p, s))
    facts = [{key: e[key] for key in ('predicate', 'negated', 'quoted', 'factuality')}
             for e in out['events'] if e['predicate'][0] == index]
    writable = sorted(digest(e) for e in out['events'] if e['memory_eligible'])
    return dict(**obs, pairs=pairs, derived=derived, active=active, facts=facts, writable=writable)


def edges(values):
    result = {(tuple(p), tuple(s)) for p, s in values}
    require(len(result) == len(values), 'duplicate edge')
    return result


def measure(row, obs):
    stats = blind55.score(row, obs)
    turns = row['turns']
    pairs, derived, active, emitted, pool = (edges(obs[k]) for k in
                                             ('pairs', 'derived', 'active', 'emitted', 'pool'))
    require(active <= derived <= pool, 'bad derived edge')
    for s, obj in pairs:
        require(surface(turns, s) and surface(turns, obj) and s[0] == obj[0]
                and s[2] < obj[1], 'bad extraction')
    require(len({s[0] for s, _ in pairs}) == len(pairs), 'ambiguous extraction')
    require(all(s in {source for source, _ in pairs} for _, s in derived), 'missing extraction')
    p, s, obj = row['predicate'], row['source'], row['theme']
    match = (s, obj) in pairs
    stats.update(extractions=len(pairs), exact_pair=int(match),
                 derived_rows=int(bool(derived)), active_rows=int(bool(active)),
                 derived_edges=len(derived), active_edges=len(active),
                 derived_emitted=len(derived & emitted), source_derived=int((p, s) in derived),
                 source_active=int((p, s) in active), all_writable=len(obs['writable']),
                 exposed_active=int(match and (p, s) in active),
                 exposed_emitted=int(match and (p, s) in active & emitted))
    facts = {tuple(e['predicate']): e for e in obs['facts']}
    eligible = set(map(tuple, obs['eligible']))
    require(len(facts) == len(obs['facts']) and set(facts) == set(map(tuple, obs['events'])), 'fact drift')
    require(len(eligible) <= len(obs['writable']) and all(type(s) is str and len(s) == 64
            for s in obs['writable']), 'invalid evidence')
    if row['group'] in ('quote', 'denial'):
        target = facts.get(p)
        flag, fact = ('quoted', 'unknown') if row['group'] == 'quote' else ('negated', 'not_asserted')
        stats.update(risk_rows=1, target_eligible=int(p in eligible),
                     risk_correct=int(bool(target and target[flag] is True and target['factuality'] == fact
                                           and p not in eligible)))
    return stats


def recount(observations, original):
    groups = defaultdict(Counter)
    for row, obs, base in zip(data.cases(), observations, original, strict=True):
        stats = measure(row, obs)
        before, after = Counter(base['writable']), Counter(obs['writable'])
        prior_edges, current = edges(base['emitted']), edges(obs['emitted'])
        truth = {(row['predicate'], row['source'])} if row['positive'] else set()
        stats.update(writable_added=(after-before).total(), writable_lost=(before-after).total(),
                     new_hit=len((current-prior_edges) & truth), lost_hit=len((prior_edges-current) & truth),
                     new_wrong=len(current-prior_edges-truth), lost_wrong=len(prior_edges-current-truth))
        for key in ('all', row['length'], row['group'],
                    'positive' if row['positive'] else 'negative',
                    'same' if row['turns'][-1]['speaker'] == row['turns'][row['source'][0]]['speaker']
                    else 'other'):
            groups[key].update(stats)
    for i, row in enumerate(data.cases()):
        if row['positive']:
            exact = edges(observations[i]['emitted']) == {(row['predicate'], row['source'])}
            groups['all'].update(pair_exact=int(exact and not observations[i+1]['emitted']))
    return groups


def verify(result):
    require(result['freeze'] == file_hash(PIN) and manifest() == json.loads(PIN.read_bytes()), 'changed freeze')
    require(set(result['arms']) == set(ARMS) and result['calls'] == len(ARMS)*len(list(data.cases()))
            and result['generated'] == 0, 'coverage drift')
    baseline = result['arms']['guard']['observations']
    times = [result['training_cpu_ms'], result['peak_kib']]
    for arm in ARMS:
        report = result['arms'][arm]
        observations = report['observations']
        require(digest(observations) == report['sha256'], 'projection drift')
        require(digest(recount(observations, baseline)) == digest(report['metrics']), 'wrong counts')
        values = report['cpu_percentiles_ms']
        require(len(values) == 3 and values == sorted(values), 'bad percentiles')
        times.extend([*values, report['cpu_dialogues_s']])
        if arm == 'guard':
            require(not any(obs['pairs'] or obs['derived'] for obs in observations), 'guard contamination')
        else:
            require([obs['pairs'] for obs in observations] ==
                    [obs['pairs'] for obs in result['arms']['shared']['observations']], 'extraction drift')
    require(all(type(x) in (int, float) and isfinite(x) and x > 0 for x in times), 'bad measurement')
    return {arm: report['metrics']['all'] for arm, report in result['arms'].items()}


def experiment():
    frozen = manifest()
    require(frozen == json.loads(PIN.read_bytes()), 'not frozen')
    _, train, _ = prior.manifest()
    start = process_time_ns()
    weights = prior.fit_slots(prior.fit_rows(train)['active'], 'root')
    stems = study.learn(train)
    cpu = round((process_time_ns()-start)/1e6, 3)
    require(digest(weights) == frozen['weights'] and digest(stems) == frozen['stems'], 'weight drift')
    rows = list(data.cases())
    inputs = [dict(id=i, turns=r['turns']) for i, r in enumerate(rows)]
    methods = dict(guard=partial(prior.extend, weights=weights),
                   postposition=partial(study.transfer, weights=weights, stems=stems))
    arms = {}
    for arm in ARMS:
        method = methods.get(arm, partial(study.origin.strategy, arm=arm, weights=weights))
        outputs, traces, perf = infer(inputs, method, arm == 'guard')
        require(digest(weights) == frozen['weights'] and digest(stems) == frozen['stems'], 'model mutation')
        observations = [projection(r, o, t) for r, o, t in zip(rows, outputs.values(), traces, strict=True)]
        del outputs
        if arm == 'guard':
            baseline = observations
        arms[arm] = dict(**perf, observations=observations, sha256=digest(observations),
                         metrics=recount(observations, baseline))
    result = dict(freeze=file_hash(PIN), arms=arms, training_cpu_ms=cpu, generated=0,
                  calls=len(rows)*len(arms), peak_kib=old.peak_rss_kib())
    verify(json.loads(json.dumps(result, allow_nan=False)))
    return result


if __name__ == '__main__':
    print(json.dumps(experiment(), ensure_ascii=False, sort_keys=True, allow_nan=False))
