"""Independently verify the BLIND43 aggregate, without loading cases, weights or the scorer."""
from collections import Counter
from hashlib import sha256
import json
from math import comb, isfinite
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
FOLDER = 'reports/s90-final/v3/blind43/'
REPORT = FOLDER + 'BLIND43-paired.json'
FREEZE = FOLDER + 'BLIND43-freeze.json'
PUBLIC = (FOLDER + 'BLIND43-protocol.md', 'scripts/blind43.py', 'scripts/blind43_data.py',
          'scripts/blind42.py', 'scripts/audit_perspective41.py')
PRE = '6e60a1dd4bd2f23350124e133daf01f2c1825334'
REVISION = '91d2985e29ecf2f88cce61c055278c97e7ab8e20'
FREEZE_SHA = '8c7abadaa18602aff2fbf0ebed04048513c62fefb02aaa079915304113746d4e'
REPORT_SHA = '90355d24c5d4738a32f7c6a4f4f1fa9b09600d95fd7ee9d14450a42c4d1fd7b2'
REPORTED_TYPES_SHA = '4399f5b234f6bcff3c8b2ea002141da32b3af43f32eafbf3e86cdeebf18b0c56'
MODEL_ENTRIES = {
    's90_lanes/argument/state_path.json': 'c975e0243acc0867949a6e4cc7bbb02d2ed0c633',
    's90_lanes/argument/subject_type.json': 'ae3f09e76e021a96385dd6632a27c56b039ce828',
}
ARMS = ('state', 'types')
VIEWS = ('life', 'emotion')
COUNTS = ('predicate_candidate', 'argument_candidate', 'joint_reach', 'selected', 'empty',
          'wrong', 'wrong_span', 'role_only_error', 'historical_prediction', 'historical_error',
          'life_unbound_tp', 'emotion_unbound_tp')
BUCKETS = ('hit', 'not_proposed', 'not_selected', 'no_subject_candidate', 'wrong_selection',
           'empty_selection')
SIGN = 'exploratory_two_sided_sign_p'


def require(condition, field):
    if not condition:
        raise ValueError('BLIND43 mismatch: ' + field)


def fields(obj, keys, path):
    require(isinstance(obj, dict) and obj.keys() == set(keys), path + ' fields')


def unique(items):
    result = dict(items)
    require(len(result) == len(items), 'duplicate JSON key')
    return result


def read_public(name):
    path = ROOT / name
    require(name in (*PUBLIC, FREEZE, REPORT) and path.resolve() == path, 'input path')
    return path.read_bytes()


def git(*args, data=None):
    return subprocess.check_output(['git', '--no-replace-objects', *args], cwd=ROOT,
                                   input=data, stderr=subprocess.PIPE).decode().strip()


def tree_entries(commit, names):
    entries = {}
    for line in git('ls-tree', commit, '--', *names).splitlines():
        mode, kind, digest, name = line.split()
        require((mode, kind) == ('100644', 'blob'), 'tree entry')
        entries[name] = digest
    return entries


def check_binding():
    raw = read_public(FREEZE)
    require(sha256(raw).hexdigest() == FREEZE_SHA, 'freeze digest')
    pin = json.loads(raw, object_pairs_hook=unique)
    require(git('cat-file', '-t', REVISION) == 'commit' and git('rev-parse', REVISION + '^') == PRE,
            'revision parent')
    git('merge-base', '--is-ancestor', pin['scene_revision'], PRE)
    blobs = {FREEZE: git('hash-object', '--stdin', data=raw)}
    for name in PUBLIC:
        content = read_public(name)
        require(sha256(content).hexdigest() == pin['files'][name], name)
        blobs[name] = git('hash-object', '--stdin', data=content)
    require(tree_entries(PRE, blobs) == blobs, 'preregistration tree')
    expected = {**blobs, **MODEL_ENTRIES}
    require(tree_entries(REVISION, expected) == expected, 'revision tree')
    return pin


def counts(obj, keys, size, path):
    for key in keys:
        require(type(obj[key]) is int and 0 <= obj[key] <= size, path + '/' + key)


def sign_p(added, dropped):
    trials = added + dropped
    masses = [comb(trials, index) for index in range(trials + 1)]
    return round(sum(mass for mass in masses if mass <= masses[added]) / (1 << trials), 8)


def metrics(obj, name, size, path):
    cells = ('tp', 'fp', 'fn')
    rates = ('precision', 'recall')
    if name != 'history':
        rates += ('f1',)
    if name in VIEWS:
        cells += ('tn', 'n')
        rates += ('accuracy',)
    fields(obj, cells + rates, path)
    counts(obj, cells, size, path)
    hit, extra, missed = obj['tp'], obj['fp'], obj['fn']
    positives = hit + missed
    require(max(positives, hit + extra) <= size, path + ' support')
    ratios = {'precision': (hit, hit + extra), 'recall': (hit, positives),
              'f1': (2 * hit, 2 * hit + extra + missed)}
    if name in VIEWS:
        require(positives + extra + obj['tn'] == obj['n'] == size, path + ' matrix')
        ratios['accuracy'] = (hit + obj['tn'], size)
    for key in rates:
        numerator, denominator = ratios[key]
        expected = round(numerator / denominator, 6) if denominator else None
        require(type(obj[key]) is type(expected) and obj[key] == expected, path + '/' + key)
    return positives


def check_arm(arm, size, path):
    fields(arm, (*COUNTS, 'buckets', 'subject', 'history', *VIEWS), path)
    counts(arm, COUNTS, size, path)
    support = {key: metrics(arm[key], key, size, path + '/' + key)
               for key in ('subject', 'history', *VIEWS)}
    hit, wrong, empty = arm['subject']['tp'], arm['wrong'], arm['empty']
    proposed, selected = arm['predicate_candidate'], arm['selected']
    require(support['subject'] == size and arm['subject']['fp'] == wrong
            and hit + wrong + empty == selected, path + ' subject partition')
    require(arm['wrong_span'] + arm['role_only_error'] == wrong, path + ' errors')
    buckets = arm['buckets']
    require(isinstance(buckets, dict) and buckets.keys() <= set(BUCKETS), path + ' bucket names')
    counts(buckets, buckets, size, path + '/buckets')
    losses = Counter(buckets)
    require(sum(losses.values()) == size and losses['hit'] == hit
            and losses['not_proposed'] == size - proposed and losses['not_selected'] == proposed - selected
            and losses['wrong_selection'] <= wrong and losses['empty_selection'] <= empty,
            path + ' loss partition')
    reachable = selected - losses['no_subject_candidate']
    joint, argument = arm['joint_reach'], arm['argument_candidate']
    require(reachable <= joint <= reachable + proposed - selected
            and joint <= argument <= joint + size - proposed, path + ' reach')
    history = arm['history']
    local_misses = size - hit - history['fn']
    require(history['tp'] + history['fp'] == arm['historical_prediction']
            and history['fp'] == arm['historical_error'] <= wrong and history['tp'] <= hit
            and local_misses >= 0
            and arm['role_only_error'] - local_misses <= history['fp'] <= arm['wrong_span'] + history['fn'],
            path + ' history')
    accepted, bound = {}, {}
    for view in VIEWS:
        matrix = arm[view]
        accepted[view] = matrix['tp'] + matrix['fp']
        unbound = arm[view + '_unbound_tp']
        bound[view] = matrix['tp'] - unbound
        require(0 <= bound[view] <= hit and unbound <= selected - hit, path + '/' + view + ' binding')
    require(support['emotion'] <= support['life'] and accepted['emotion'] <= accepted['life'] <= selected
            and arm['emotion']['fp'] <= arm['life']['fp'] + support['life'] - support['emotion']
            and bound['emotion'] <= bound['life'] and arm['emotion_unbound_tp'] <= arm['life_unbound_tp'],
            path + ' consumer subsets')
    return support


def check_pair(pair, size, path):
    fields(pair, ('scenes', *ARMS, 'paired'), path)
    require(type(pair['scenes']) is int and pair['scenes'] == size, path + ' size')
    before, after = pair['state'], pair['types']
    support = check_arm(before, size, path + '/state')
    require(check_arm(after, size, path + '/types') == support, path + ' reference support')
    proposed = before['predicate_candidate']
    require(proposed == after['predicate_candidate'], path + ' predicate drift')
    changes = pair['paired']
    endpoints = {'exact': ('subject', 'tp', proposed), 'wrong': ('subject', 'fp', proposed)}
    for view in VIEWS:
        endpoints[view + '_tp'] = (view, 'tp', min(proposed, support[view]))
        endpoints[view + '_fp'] = (view, 'fp', min(proposed, size - support[view]))
    fields(changes, endpoints, path + '/paired')
    for key, (metric, cell, limit) in endpoints.items():
        change = changes[key]
        label = path + '/paired/' + key
        fields(change, ('added', 'dropped', SIGN) if key == 'exact' else ('added', 'dropped'), label)
        counts(change, ('added', 'dropped'), limit, label)
        added, dropped = change['added'], change['dropped']
        start = before[metric][cell]
        require(dropped <= start <= limit - added and start + added - dropped == after[metric][cell], label)
        if key == 'exact':
            require(type(change[SIGN]) is float and change[SIGN] == sign_p(added, dropped), label + ' p')
    exact, wrong = changes['exact'], changes['wrong']
    newly_bound = max(0, exact['added'] - wrong['dropped']) + max(0, wrong['added'] - exact['dropped'])
    require(before['subject']['tp'] + before['wrong'] + newly_bound <= proposed, path + ' paired capacity')
    return support


def integers(mapping, prefix=''):
    for key, value in mapping.items():
        path = prefix + '/' + key
        if isinstance(value, dict):
            yield from integers(value, path)
        elif type(value) is int:
            yield path, value


def check_timing(timing, size):
    fields(timing, ARMS, 'timing')
    keys = ('p50_ms', 'p95_ms', 'p99_ms')
    ranks = [(size * percent + 99) // 100 for percent in (50, 95, 99)] + [size + 1]
    for label, data in timing.items():
        fields(data, ('calls', 'first_cpu_ms', 'per_second', 'cpu', 'wall'), label)
        require(type(data['calls']) is int and data['calls'] == size, label + ' calls')
        require(all(type(value) is float and isfinite(value) and value > 0
                    for value in (data['first_cpu_ms'], data['per_second'])), label + ' timing')
        for clock in ('cpu', 'wall'):
            fields(data[clock], keys, label + '/' + clock)
            values = [data[clock][key] for key in keys]
            require(all(type(value) is float and isfinite(value) and value > 0 for value in values)
                    and values == sorted(values), label + '/' + clock + ' quantiles')
        min_wall = sum((stop - start) * max(0, data['wall'][key] - .00005)
                       for key, start, stop in zip(keys, ranks, ranks[1:]))
        require(min_wall * (data['per_second'] - .0005) <= 1000 * size, label + ' throughput')


def verify(report, pin):
    ref = pin['counts']
    size, multi, long_count = ref['scenes'], ref['multiturn'], len(ref['long'])
    seen = pin['lexical']['seen']
    axes = {'by_role': ref['roles'], 'by_source': ref['sources'],
            'by_length': dict(single=size - multi, multi=multi - long_count, long=long_count),
            'by_subject_turn': dict(history=ref['history'], local=size - ref['history']),
            'by_vocabulary': dict(seen=seen, unseen=size - seen)}
    expected = dict(protocol=pin['protocol'], revision=REVISION, freeze_sha256=FREEZE_SHA,
                    state_sha256=pin['state_sha256'], types_sha256=REPORTED_TYPES_SHA,
                    engine_version='s90-engine/1.12.0')
    fields(report, (*expected, *axes, 'totals', 'timing', 'peak_shared_rss_kib', 'state_rescored',
                    'types_rescored'), 'report')
    for key, value in expected.items():
        require(report[key] == value, key)
    rescored = report['state_rescored']
    fields(rescored, ARMS, 'state_rescored')
    require(all(type(value) is int and value > 0 for value in (*rescored.values(), report['types_rescored'],
                                                              report['peak_shared_rss_kib']))
            and report['types_rescored'] <= rescored['types'], 'intervention or RSS')
    check_timing(report['timing'], size)
    total = report['totals']
    support = check_pair(total, size, 'totals')
    require(all(support[key] == ref[key] for key in ('history', *VIEWS)), 'frozen positives')
    inventory = dict(integers(total))
    for axis, groups in axes.items():
        fields(report[axis], groups, axis)
        summed = Counter()
        for name, count in groups.items():
            path = axis + '/' + name
            pair = report[axis][name]
            positives = check_pair(pair, count, path)
            if axis == 'by_source':
                require(all(positives[view] == (ref[view] if name == 'self' else 0) for view in VIEWS), path)
            if axis == 'by_role':
                emotional = name == 'experiencer'
                require(positives['emotion'] == (ref['emotion'] if emotional else 0)
                        and positives['life'] == (ref['emotion'] if emotional else ref['life'] - ref['emotion']), path)
            if axis == 'by_subject_turn':
                require(positives['history'] == (count if name == 'history' else 0), path)
            if path == 'by_length/single':
                require(not positives['history'] and not any(pair[arm]['historical_prediction'] for arm in ARMS), path)
            summed.update(dict(integers(pair)))
        for key, value in inventory.items():
            require(summed[key] == value, axis + key)
    return dict(scenes=size, strata=sum(map(len, axes.values())), additive_fields=len(inventory),
                subject_f1={arm: total[arm]['subject']['f1'] for arm in ARMS},
                paired_net={key: delta['added'] - delta['dropped'] for key, delta in total['paired'].items()},
                exact=total['paired']['exact'])


def review():
    pin = check_binding()
    raw = read_public(REPORT)
    result = verify(json.loads(raw, object_pairs_hook=unique), pin)
    digest = sha256(raw).hexdigest()
    require(digest == REPORT_SHA, 'reviewed snapshot')
    return dict(status='aggregate consistency only', revision=REVISION, sha256=digest, **result)


if __name__ == '__main__':
    try:
        print(json.dumps(review(), sort_keys=True))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
