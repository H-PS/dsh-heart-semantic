"""Frozen, paired BLIND43 subject experiment. See BLIND43-protocol.md for the scope."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re
from resource import RUSAGE_SELF, getrusage
import subprocess
from time import perf_counter_ns, process_time_ns

from scripts import audit_perspective41 as base, blind42 as prior, blind43_data as data
from scripts.audit_perspective41 import require


FOLDER = data.DATA.parent
PIN = FOLDER / 'BLIND43-freeze.json'
PROTOCOL = 'blind43.subject.1'
STATE = 'b8f22db7a75f9ef30d03a8859e478c9577fde34a82a380be0378c6ea6b7a8c4a'
STATE_MARKER = 'rank:state-path-v2'
TYPE_MARKER = 'rank:subject-type-v1'
ARM = ('state', 'types')
FILES = (Path(__file__).resolve(), Path(data.__file__).resolve(), prior.SCRIPT, base.SCRIPT, data.DATA,
         FOLDER / 'BLIND43-protocol.md')
ENGINE = ('s90_lanes/integration', 's90_lanes/predicate', 's90_lanes/argument', 's90_lanes/crossturn',
          's90_lanes/joint', 's90_integrated', 's90_lanes/research', 's90_lanes/__init__.py',
          's90_lanes/ranking.py', 's90_lanes/role_rank.json', 's90_lanes/competition.json',
          's90_lanes/segments.json', 's90_lanes/predicate_rank.json', 'baselines/s89_b/lattice.py',
          'baselines/s89_b/lexicon.txt', 'scripts/train_subject43.py', 'scripts/study_subject41.py',
          'scripts/study_state42.py', 's90_lanes/eval/data/train/rows.jsonl', 's90_lanes/eval/dataset.py',
          'baselines/s89_b/data.py', 'baselines/s89_b/synthetic.py')


def digests():
    return {str(p.relative_to(data.ROOT)): prior.digest(p) for p in FILES}


def vocabulary():
    # Read the training recipe only, without fitting or passing any target to it.
    from scripts.train_subject43 import samples
    return {word for word, _, _ in samples()}


def lexical_inventory(rows, words):
    payload = json.dumps(sorted(words), ensure_ascii=False).encode()
    return dict(vocabulary=len(words), sha256=sha256(payload).hexdigest(),
                seen=sum(row['predicate'][1] in words for row in rows))


def additional_overlap(rows):
    """Separate preflight only. No decoder and no fitting."""
    from itertools import chain
    from scripts.train_subject43 import contrasts, external
    from scripts.study_subject41 import supplemental, load
    from scripts.study_state42 import supplement, modifiers
    from s90_lanes.predicate.data import load_split

    earlier = chain(external('train'), load('train'), load('dev'), supplemental(), supplement(),
                    modifiers(), load_split('train'), load_split('dev'))
    prior_grams = [data.trigrams(t['text']) for r in earlier for t in r['turns']]
    prior_grams.extend(data.trigrams(l + w + r) for w, l, r, _ in contrasts())
    new = [data.trigrams(r['turns'][-1]['text']) for r in rows]
    return dict(texts=len(prior_grams), max_similarity=round(max(
        len(a & b) / len(a | b) for a in new for b in prior_grams), 6))


def frozen(pin):
    raw = PIN.read_bytes()
    require(sha256(raw).hexdigest() == pin, 'protocol drift')
    manifest = json.loads(raw)
    require(manifest['protocol'] == PROTOCOL, 'protocol id drift')
    require(manifest['files'] == digests() and manifest['state_sha256'] == STATE, 'frozen file drift')
    rows = data.load()
    require(data.inventory(rows) == manifest['counts'], 'inventory drift')
    words = vocabulary()
    require(lexical_inventory(rows, words) == manifest['lexical'], 'training vocabulary drift')
    return rows, words


def revision_check(revision, model):
    require(re.fullmatch('[a-f0-9]{40}', revision), 'full engine commit required')
    require(re.fullmatch('[a-f0-9]{64}', model) and model != STATE, 'invalid type model digest')
    for name, expected in (('state_path.json', STATE), ('subject_type.json', model)):
        require(prior.digest(data.ROOT / 's90_lanes/argument' / name) == expected, 'model file drift')
    # Require the commit object itself, not a tree or a tag with the same files.
    kind = subprocess.check_output(['git', 'cat-file', '-t', revision], cwd=data.ROOT)
    require(kind.strip() == b'commit', 'engine commit required')
    for args in (['diff', '--no-ext-diff', '--quiet', revision],
                 ['ls-files', '--others', '--exclude-standard']):
        raw = subprocess.check_output(['git', *args, '--', *ENGINE], cwd=data.ROOT)
        require(not raw, 'untracked engine files')


def check(result, types, model):
    version, state_count = prior.check(result, True, STATE)
    diagnostics = result['diagnostics']
    counts = Counter()
    for item in result['argument_candidates']:
        evidence = item['evidence']
        require(isinstance(evidence, list), 'invalid evidence list')
        local, typed = evidence.count(STATE_MARKER), evidence.count(TYPE_MARKER)
        require(typed <= local <= 1, 'invalid marker nesting')
        if local:
            require(item['role'] in data.ROLES.values() and item['span'][0] == item['predicate'][0]
                    and item['span'][2] <= item['predicate'][1], 'nonlocal intervention')
        counts.update(state=local, types=typed)
    require(counts['state'] == state_count, 'state count drift')
    if not types:
        require('subject_types' not in diagnostics and not counts['types'], 'type intervention in reference')
        return version, state_count, 0
    marker = diagnostics.get('subject_types')
    require(isinstance(marker, dict) and marker.get('policy') == TYPE_MARKER
            and marker.get('status') == 'RUN' and marker.get('model_sha256') == model
            and type(marker.get('rescored')) is int and marker['rescored'] == counts['types'],
            'type intervention drift')
    return version, state_count, marker['rescored']


def observe(turns, row, result):
    obs = prior.score(turns, row, result)
    # Cross-check the prior scorer against a separate extraction from uncollapsed
    # events. Duplicate subjects or consumer records must not disappear in a set.
    p = base.anchor(turns, row['predicate'])
    expected = base.anchor(turns, row['subject'])
    subjects = [(a['role'], tuple(a['span'])) for e in result['events'] if tuple(e['predicate']) == p
                for a in e['arguments'] if a['role'] in data.ROLES.values()]
    require(len(subjects) <= 1, 'duplicate subject')
    exact = subjects == [(row['role'], expected)]
    require(exact == obs['exact_singleton_subject'] and row['history'] == obs['history'], 'binding drift')
    for view, key in base.CONSUMERS.items():
        frames = result['consumer_views'][view][key]
        require(len(frames) == len({tuple(e['predicate']) for e in frames}), 'duplicate consumer event')
        require(all(len(e['arguments']) == len({base.binding(turns, a, tuple(e['predicate']))
                    for a in e['arguments']}) for e in frames), 'duplicate consumer role')
        present = any(tuple(e['predicate']) == p for e in frames)
        require(obs[view] == {True: {True: 'tp', False: 'fp'}, False: {True: 'fn', False: 'tn'}}
                [present][row[view]], 'consumer drift')
        obs[view + '_unbound_tp'] = obs[view] == 'tp' and not exact
    obs['historical_prediction'] = bool(subjects and subjects[0][1][0] < p[0])
    obs['historical_error'] = obs['historical_prediction'] and not exact
    obs['wrong_span'] = bool(subjects and subjects[0][1] != expected)
    return obs


def bucket(x):
    if x['exact_singleton_subject']:
        return 'hit'
    if not x['predicate_candidate']:
        return 'not_proposed'
    if not x['selected']:
        return 'not_selected'
    if not x['argument_candidate']:
        return 'no_subject_candidate'
    return 'wrong_selection' if x['wrong'] else 'empty_selection'


def paired(items):
    require(items, 'empty paired sample')
    report = prior.paired(items)
    out = {}
    for index, label in enumerate(ARM):
        arm = report[('candidate', 'state')[index]]
        obs = [pair[index] for pair in items]
        misses = Counter(map(bucket, obs))
        require(sum(misses.values()) == len(items) and misses['hit'] == arm['target_subject']['tp']
                and arm['wrong_span'] + arm['role_only_error'] == arm['wrong'], 'loss partition')
        history_tp = arm['historical_prediction'] - arm['historical_error']
        require(history_tp == sum(x['history'] and x['exact_singleton_subject'] for x in obs),
                'history arithmetic')
        history = dict(tp=history_tp, fp=arm['historical_error'], fn=arm['history'] - history_tp,
                       precision=base.ratio(history_tp, arm['historical_prediction']),
                       recall=base.ratio(history_tp, arm['history']))
        out[label] = dict(subject=arm['target_subject'], history=history, buckets=dict(misses),
                          **{k: arm[k] for k in ('predicate_candidate', 'argument_candidate', 'joint_reach',
                                               'selected', 'empty', 'wrong', 'wrong_span', 'role_only_error',
                                               'historical_prediction', 'historical_error',
                                               'life_unbound_tp', 'emotion_unbound_tp')},
                          **{key: arm[key]['all'] for key in base.CONSUMERS})
    transitions = Counter((a['exact_singleton_subject'], b['exact_singleton_subject']) for a, b in items)
    up, down = transitions[False, True], transitions[True, False]
    discordant = up + down
    extreme = sum(comb(discordant, k) for k in range(discordant+1)
                  if abs(discordant - 2*k) >= abs(up-down))
    require(report['paired']['exact'] == dict(added=up, dropped=down,
                                               exploratory_two_sided_sign_p=round(extreme / 2**discordant, 8)),
            'paired arithmetic')
    return dict(scenes=len(items), **out, paired=report['paired'])


def partition(rows, pairs, key):
    groups = {}
    for row, pair in zip(rows, pairs, strict=True):
        groups.setdefault(key(row), []).append(pair)
    return {k: paired(v) for k, v in groups.items()}


def evaluate(rows, words, model, decode):
    require(re.fullmatch('[a-f0-9]{64}', model) and model != STATE, 'invalid type model digest')
    cpu, wall = {k: [] for k in ARM}, {k: [] for k in ARM}
    state_counts = dict.fromkeys(ARM, 0)
    previous, rescored, pairs = None, 0, []
    for i, row in enumerate(rows):
        turns = row['turns']
        pair = [None, None]
        proposals = None
        for flag in ((False, True) if i % 2 == 0 else (True, False)):
            label = ARM[flag]
            inputs = [t.copy() for t in turns]
            expected = dict(base.CONFIG, state_subjects=True)
            if flag:
                expected['subject_types'] = True
            config = expected.copy()
            start_wall, start_cpu = perf_counter_ns(), process_time_ns()
            result = decode(inputs, config)
            cpu[label].append(process_time_ns() - start_cpu)
            wall[label].append(perf_counter_ns() - start_wall)
            require(inputs == turns and expected == config, 'decoder mutated inputs')
            version, state_n, type_n = check(result, flag, model)
            current = [tuple(c['predicate']) for c in result['candidates']]
            require(proposals is None or current == proposals, 'predicate proposal drift')
            proposals = current
            require(previous in (None, version), 'engine version drift')
            previous = version
            state_counts[label] += state_n
            rescored += type_n
            pair[flag] = observe(turns, row, result)
        pairs.append(pair)
    require(rescored > 0 and min(state_counts.values()) > 0, 'missing intervention')
    timing = {k: dict(cpu=prior.latency(cpu[k]), wall=prior.latency(wall[k]),
                      calls=len(cpu[k]), first_cpu_ms=round(cpu[k][0] / 1e6, 4),
                      per_second=round(1e9*len(wall[k])/sum(wall[k]), 3)) for k in ARM}
    return dict(engine_version=previous, state_rescored=state_counts, types_rescored=rescored,
                timing=timing, peak_shared_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                totals=paired(pairs), by_role=partition(rows, pairs, lambda r: r['role']),
                by_vocabulary=partition(rows, pairs, lambda r: 'seen' if r['predicate'][1] in words else 'unseen'),
                by_source=partition(rows, pairs, lambda r: r['source']),
                by_subject_turn=partition(rows, pairs, lambda r: 'history' if r['history'] else 'local'),
                by_length=partition(rows, pairs, lambda r: 'long' if len(r['turns']) >= 20 else
                                    'multi' if len(r['turns']) > 1 else 'single'))


def audit(pin, revision, model):
    revision_check(revision, model)
    rows, words = frozen(pin)
    from s90_lanes.integration import analyze_dialogue
    report = evaluate(rows, words, model, analyze_dialogue)
    require((rows, words) == frozen(pin), 'late freeze drift')
    revision_check(revision, model)
    return dict(protocol=PROTOCOL, revision=revision, freeze_sha256=pin,
                state_sha256=STATE, types_sha256=model, **report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('revision', 'freeze-sha256', 'types-sha256'):
        parser.add_argument('--' + field, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('refusing to overwrite')
    report = audit(args.freeze_sha256, args.revision, args.types_sha256)
    raw = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
    with args.output.open('x', encoding='utf-8') as handle:
        handle.write(raw + '\n')
