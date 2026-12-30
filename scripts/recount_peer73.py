"""Read-only PEER73 recount from frozen anchors and archived observations only."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple


FOLDER = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3'
CONTROL_SHA = 'fe79c30c612481c5bb5787715c993cc811596a83d3344f943eb20bcf4fb5398f'
RESULT_SHA = 'd2eafeb15fe59af7126551cb73dca2aa8e07f9388a6a7479428b29e02ec5c1ba'
SCRIPTS = {
    'audit_peer73.py': 'bf61a073f2824d3d27fae209a52e7806b4781324607345921eaaa896260c5a1b',
    'api.py': 'e8b154e330837764598656ad3c146c16b80ce378df6c876522807fefcf361fd3',
    'peer73.py': '03c33393d5e7a820bedadf6dc1e3f7f9a5c85e8c016ad3b4dc7790a21e5d5a25',
}
CONFIG = dict(mode='candidate', segment_consensus=True, state_subjects=True,
              subject_types=True, history_transfer='postposition',
              contrastive_negation=True, modality='scoped')
SLOTS = ('actor', 'theme')
ARMS = ('base', 'project', 'unbound')
VARIANTS = ('original', 'renamed', 'appended')
MISSES = ('no_candidate', 'rejected', 'no_argument', 'wrong_choice')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(filename, checksum):
    raw = (FOLDER / filename).read_bytes()
    require(sha256(raw).hexdigest() == checksum, filename + ' SHA-256')
    return json.loads(raw)


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def boundaries(line):
    offsets = [0]
    for char in line:
        offsets.append(offsets[-1] + (2 if ord(char) > 65535 else 1))
    return offsets


def targets(lines, word, roles, offsets):
    def anchor(turn, text):
        line = lines[turn]
        start = line.find(text)
        require(text and start >= 0 and start == line.rfind(text), 'ambiguous anchor')
        return turn, offsets[turn][start], offsets[turn][start + len(text)]

    last = len(lines) - 1
    predicate = anchor(last, word) if word is not None else None
    truth = set()
    for slot, (turn, text) in roles.items():
        require(predicate and slot in SLOTS and type(turn) is int and 0 <= turn < last, 'gold role')
        truth.add((predicate, slot, anchor(turn, text)))
    return predicate, truth


class Terminal(NamedTuple):
    candidates: set
    predicates: set
    offered: set
    selected: set


def terminal(obs, offsets, baseline=None):
    last = len(offsets) - 1

    def span(raw):
        require(len(raw) == 3 and all(type(value) is int for value in raw), 'span type')
        turn, start, end = raw
        require(0 <= turn <= last and start < end and start in offsets[turn]
                and end in offsets[turn], 'UTF-16 boundary')
        return tuple(raw)

    def links(items, allowed, history):
        edges = set()
        for raw, slot, source in items:
            pred, arg = span(raw), span(source)
            require(pred in allowed and 0 <= pred[0] - arg[0] <= 4, 'edge support')
            if history:
                require(slot in SLOTS and arg[0] < last, 'not a historical role')
            edges.add((pred, slot, arg))
        require(len(edges) == len(items), 'duplicate edge')
        return edges

    candidates = {span(raw) for raw in obs['candidates']}
    predicates = {span(raw) for raw in obs['predicates']}
    require(len(candidates) == len(obs['candidates']) and len(predicates) == len(obs['predicates'])
            and all(pred[0] == last for pred in candidates) and predicates <= candidates, 'predicates')
    offered = links(obs['offered'], candidates, True)
    selected = links(obs['selected'], predicates, True)
    require(selected <= offered, 'unsupported selection')
    require(max(Counter(edge[:2] for edge in offered).values(), default=0) <= 4, 'pool width')
    if baseline is None:
        require(not obs['edits'], 'baseline edits')
    else:
        require(candidates == baseline.candidates, 'candidate drift')
        replay = baseline.selected.copy()
        events = baseline.predicates.copy()
        changed = set()
        for raw, before, after in obs['edits']:
            pred = span(raw)
            require(pred not in changed and before != after, 'invalid edit')
            changed.add(pred)
            old = links(before or [], {pred}, False)
            new = links(after, {pred}, False)
            if pred[0] != last:
                continue
            require((before is None) == (pred not in events), 'prior predicate')
            events.add(pred)
            prior = {edge for edge in replay if edge[0] == pred}
            require(prior == {edge for edge in old if edge[1] in SLOTS and edge[2][0] < last},
                    'prior links')
            replay -= prior
            replay.update(edge for edge in new if edge[1] in SLOTS and edge[2][0] < last)
        require((events, replay) == (predicates, selected), 'edit replay')
    return Terminal(candidates, predicates, offered, selected)


def score(predicate, truth, reading):
    correct = truth & reading.selected
    counts = Counter(rows=1, negative=int(not truth), negative_fp=int(not truth and bool(reading.selected)),
                     predicate_gold=int(predicate is not None), candidate_predicted=len(reading.candidates),
                     candidate_hit=int(predicate in reading.candidates), predicate_predicted=len(reading.predicates),
                     predicate_hit=int(predicate in reading.predicates), oracle_hit=len(reading.offered & truth))
    for key, edges in [('gold', truth), ('hit', correct), ('predicted', reading.selected)]:
        counts[key] = len(edges)
        for slot in SLOTS:
            counts[slot + '_' + key] = sum(role == slot for _, role, _ in edges)
    counts.update(dict.fromkeys(MISSES, 0))
    for edge in truth - correct:
        checks = (predicate in reading.candidates, predicate in reading.predicates,
                  edge in reading.offered, edge in reading.selected)
        counts[MISSES[checks.index(False)]] += 1
    return counts


def rates(counts):
    hit, total, output = counts['hit'], counts['gold'], counts['predicted']
    counts['precision'] = round(hit / output, 6) if output else 0
    counts['recall'] = round(hit / total, 6) if total else 0
    counts['f1'] = round(2 * hit / (output + total), 6) if output + total else 0


def timing(samples):
    size = len(samples)
    stats = {'calls': size}
    for clock in ('cpu', 'wall'):
        values = sorted(sample[clock] for sample in samples)
        require(all(type(value) is int and value > 0 for value in values), 'clock')
        stats[clock + '_ms'] = [round(values[(rank * size - 1) // 100] / 1_000_000, 4)
                                for rank in (50, 95, 99)]
        stats[clock + '_per_sec'] = round(size * 1_000_000_000 / sum(values), 2)
    return stats


def compare_pair(changes, name, arm, edits, truth, before, after):
    if edits:
        changes[arm + '/edited'].append(name)
    for hit_key, fp_key, delta in [('gain', 'new_fp', after - before),
                                   ('loss', 'removed_fp', before - after)]:
        changes[arm + '/' + hit_key].extend([name] * len(delta & truth))
        changes[arm + '/' + fp_key].extend([name] * len(delta - truth))


def record_failures(failures, index, counts, predicate, roles, false_positives):
    for bucket in MISSES:
        failures[bucket].extend([index] * counts[bucket])
    for pred, slot, _ in sorted(false_positives):
        if not roles:
            cause = 'negative'
        elif pred != predicate:
            cause = 'predicate'
        else:
            cause = 'slot' if slot not in roles else 'source'
        failures['fp_' + cause].append(index)


def recount(controls, archive):
    require(archive['frozen'] == CONTROL_SHA and archive['scripts'] == SCRIPTS
            and canonical(archive['config']) == canonical(CONFIG) and archive['generated'] == 0, 'freeze')
    rows = archive['rows']
    require(sha256(canonical(rows)).hexdigest() == archive['digest'], 'rows digest')
    indices = {row[0]: index for index, row in enumerate(controls, 1)}
    require(len(indices) == len(controls) and indices.keys() == rows.keys(), 'scene coverage')
    groups, slices = defaultdict(Counter), defaultdict(Counter)
    samples, changes, failures = defaultdict(list), defaultdict(list), defaultdict(list)
    for name, group, people, lines, word, roles in controls:
        trace = rows[name]
        require(trace.keys() == set(VARIANTS) and len(people) == len(lines), 'variant coverage')
        offsets = [boundaries(line) for line in lines]
        predicate, truth = targets(lines, word, roles, offsets)
        multi = 'C' in people
        original = trace['original']
        if multi:
            require(original['project'] == original['unbound'], 'group reuse')
        for variant in VARIANTS:
            arms = ARMS if variant == 'original' else ARMS[:2]
            require(trace[variant].keys() == set(arms), 'arm coverage')
            baseline = None
            for arm in arms:
                obs = trace[variant][arm]
                reading = terminal(obs, offsets, baseline)
                if arm == 'base':
                    baseline = reading
                else:
                    same = obs['decisions'] == trace[variant]['base']['decisions']
                    require(same == (not obs['edits']), 'decision/edit mismatch')
                if arm != 'unbound' or not multi:
                    samples[arm].append(obs['time'])
                if variant != 'original':
                    for field in ('decisions', 'edits'):
                        if obs[field] != original[arm][field]:
                            changes[f'{variant}/{arm}/{field}'].append(name)
                    continue
                counts = score(predicate, truth, reading)
                for label in ('all', group):
                    groups[f'{label}/{arm}'].update(counts)
                slices[('multi/' if multi else 'dyad/') + arm].update(counts)
                if arm != 'base':
                    compare_pair(changes, name, arm, obs['edits'], truth, baseline.selected, reading.selected)
                if arm == 'project':
                    record_failures(failures, indices[name], counts, predicate, roles, reading.selected - truth)
    for counts in [*groups.values(), *slices.values()]:
        rates(counts)
    summary = dict(groups=groups, changes=changes, timing={arm: timing(samples[arm]) for arm in ARMS})
    require(canonical(summary) == canonical(archive['summary']), 'summary mismatch')
    indexed = {key: [indices[name] for name in names] for key, names in changes.items()}
    return dict(groups=groups, changes=indexed, timing=summary['timing'], slices=slices, failures=failures)


def verify():
    controls = load('PEER73-controls.json', CONTROL_SHA)
    archive = load('PEER73-results.json', RESULT_SHA)
    return recount(controls, archive)


if __name__ == '__main__':
    print(json.dumps(verify(), sort_keys=True, indent=2))
