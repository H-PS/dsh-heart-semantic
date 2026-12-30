"""Paired one-target subject and self-report audit. Synthetic independent probe, not formal acceptance."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil, comb
from pathlib import Path
import re
from resource import getrusage, RUSAGE_SELF
from time import process_time_ns

from scripts import audit_perspective41 as base


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
FOLDER = ROOT / 'reports/s90-final/v3'
DATA = FOLDER / 'blind42/cases.json'
PIN = FOLDER / 'BLIND42-freeze.json'
HELPER = Path(base.__file__).resolve()
require = base.require


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    frozen = json.loads(PIN.read_bytes())
    for target, field in ((SCRIPT, 'scorer'), (HELPER, 'helper'), (path, 'data')):
        require(digest(target) == frozen[field + '_sha256'], field + ' drift')
    groups = json.loads(path.read_bytes())
    require(len(groups) == 8 and all(len(g) == 8 for g in groups.values()), 'incomplete population')
    for cases in groups.values():
        for row in cases:
            turns = [dict(speaker=s, text=t) for s, t in row['turns']]
            p, a = (base.anchor(turns, row[k]) for k in ('predicate', 'subject'))
            require(a[0] <= p[0] == len(turns) - 1, 'invalid target')
            require(row['role'] in ('actor', 'experiencer') and type(row['life']) is bool
                    and row['emotion'] is (row['life'] and row['role'] == 'experiencer'), 'invalid reference')
    return groups


def check(result, state, model):
    version = base.check_route(result)
    info = result['diagnostics']
    if state:
        marker = info['state_subjects']
        require(marker['status'] == 'RUN' and marker['model_sha256'] == model
                and marker['policy'] == 'rank:state-path-v2'
                and type(marker['rescored']) is int and marker['rescored'] >= 0, 'unexpected subject model')
        return version, marker['rescored']
    require('state_subjects' not in info, 'intervention leaked into baseline')
    return version, 0


def score(turns, row, result):
    target = base.anchor(turns, row['predicate'])
    outcome = base.score(turns, row, result)
    events = list(base.frames(turns, result['events']))
    indexed = dict(events)
    require(len(events) == len(indexed), 'duplicate frame')
    for consumer, field in base.CONSUMERS.items():
        for predicate, arguments in base.frames(turns, result['consumer_views'][consumer][field]):
            require(indexed.get(predicate) == arguments, 'unbound consumer frame')
    require(outcome['emotion'] not in ('tp', 'fp') or outcome['life'] in ('tp', 'fp'),
            'self report missing from Life')
    bindings = [(role, span) for role, span in indexed.get(target, set()) if role in ('actor', 'experiencer')]
    require(len(bindings) <= 1, 'non-exclusive subject')
    hit = outcome['exact_singleton_subject']
    outcome.update(wrong=bool(bindings) and not hit, empty=outcome['selected'] and not bindings,
                   missing=not outcome['selected'], reachable=outcome['selected'] and outcome['joint_reach'],
                   role_only_error=bool(bindings) and not hit and bindings[0][1] == base.anchor(turns, row['subject']),
                   history=row['subject'][0] < row['predicate'][0])
    return outcome


def arm(items):
    counts = base.aggregate(items)
    hit, wrong, n = counts['exact_singleton_subject'], counts['wrong'], counts['dialogues']
    require(hit + wrong + counts['missing'] + counts['empty'] == n, 'partition mismatch')
    counts['target_subject'] = dict(tp=hit, fp=wrong, fn=n - hit, precision=base.ratio(hit, hit + wrong),
                                    recall=base.ratio(hit, n), f1=base.ratio(2 * hit, hit + wrong + n))
    return counts


def paired(items):
    report = {label: arm([pair[index] for pair in items]) for index, label in enumerate(('candidate', 'state'))}
    delta = {}
    tests = {'exact': lambda x: x['exact_singleton_subject'], 'wrong': lambda x: x['wrong'],
             'life_tp': lambda x: x['life'] == 'tp', 'life_fp': lambda x: x['life'] == 'fp',
             'emotion_tp': lambda x: x['emotion'] == 'tp', 'emotion_fp': lambda x: x['emotion'] == 'fp'}
    for key, test in tests.items():
        added = sum(not test(before) and test(after) for before, after in items)
        dropped = sum(test(before) and not test(after) for before, after in items)
        delta[key] = dict(added=added, dropped=dropped)
        if key == 'exact':
            n = added + dropped
            tail = sum(comb(n, k) for k in range(min(added, dropped) + 1))
            delta[key]['exploratory_two_sided_sign_p'] = round(min(1., 2 * tail / 2**n), 8)
    return dict(**report, paired=delta)


def latency(values):
    ordered = sorted(values)
    return {f'p{q}_ms': round(ordered[ceil(len(values) * q / 100) - 1] / 1e6, 4) for q in (50, 95, 99)}


def audit(path, model, decode=None):
    require(re.fullmatch('[a-f0-9]{64}', model), 'invalid model digest')
    pin = digest(PIN)
    cases = load(path)
    if decode is None:
        from s90_lanes.integration import analyze_dialogue as decode
    groups, all_items = {}, []
    version, rescored = None, 0
    cpu = {'candidate': [], 'state': []}
    for name, rows in cases.items():
        observations = []
        for i, row in enumerate(rows):
            turns = [dict(speaker=s, text=t) for s, t in row['turns']]
            pair = [None, None]
            for flag in ((False, True) if i % 2 == 0 else (True, False)):
                inputs = [turn.copy() for turn in turns]
                expected = dict(base.CONFIG, **({'state_subjects': True} if flag else {}))
                config = expected.copy()
                start = process_time_ns()
                result = decode(inputs, config)
                cpu['state' if flag else 'candidate'].append(process_time_ns() - start)
                require(inputs == turns and config == expected, 'decoder mutated inputs')
                current, count = check(result, flag, model)
                require(version in (None, current), 'version drift')
                version = current
                rescored += count
                pair[flag] = score(turns, row, result)
            observations.append(pair)
        groups[name] = paired(observations)
        all_items.extend(observations)
    require(rescored > 0 and len(all_items) == 64, 'no intervention or missing population')
    require(digest(PIN) == pin and load(path) == cases, 'freeze drift')
    return dict(protocol='blind42.subject.1', freeze_sha256=pin, model_sha256=model, engine_version=version,
                rescored=rescored, cpu={k: latency(v) for k, v in cpu.items()},
                shared_peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, groups=groups, totals=paired(all_items),
                by_role={role: paired([pair for pair in all_items if pair[0]['emotional'] == (role == 'experiencer')])
                         for role in ('experiencer', 'actor')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=DATA)
    parser.add_argument('--model-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('refuse to overwrite output')
    result = audit(args.cases, args.model_sha256)
    with args.output.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(result, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
