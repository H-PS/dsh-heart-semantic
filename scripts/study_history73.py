"""Compare causal participant checks on synthetic histories and public dev only.

Only actor offers from history65 are measured. There are no consumer views,
write operations, fitted parameters or changes to a decoder.
"""
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import accumulate
import json
from math import ceil
import platform
import resource
from time import process_time_ns

from threadpoolctl import threadpool_limits

from scripts import history65 as h
from s90_lanes.eval.dataset import DATA, read_rows
from s90_lanes.integration.api import analyze_dialogue

PAIR = frozenset(('A', 'B'))
ARMS = ('empty', 'local', 'window', 'observed', 'sticky', 'versioned')
DEV = 'e3eae4c6eee5803fb1cdbdc7fa255bc7958d272e9a9406e24647f89d511f6c72'


@dataclass(frozen=True)
class Binding:
    version: int
    pair: frozenset | None

    def __post_init__(self):
        if type(self.version) is not int or self.version < 1:
            raise ValueError('invalid revision')
        if self.pair is not None and (type(self.pair) is not frozenset or len(self.pair) != 2 or
                                      any(type(k) is not str or not k.strip() for k in self.pair)):
            raise ValueError('invalid participants')


@dataclass(frozen=True)
class State:
    last: Binding | None = None
    start: int | None = None

    def step(self, index, speaker, update=None):
        """A newer host binding starts a new interval, never backdating a witness."""
        if type(index) is not int or index < 0 or type(speaker) is not str or not speaker.strip():
            raise ValueError('invalid delivery')
        if update is not None and type(update) is not Binding:
            raise ValueError('invalid update')
        last, start = self.last, self.start
        if update is not None:
            if last is None or update.version > last.version:
                last, start = update, index if update.pair else None
            elif update.version == last.version and update != last:
                start = None
        if start is not None and speaker not in last.pair:
            start = None
        return State(last, start)


def allowed(speakers, updates, first, target, arm):
    """Admit a single prevalidated local edge between two distinct speakers."""
    if not 0 <= first < target < len(speakers) or target - first > 2:
        raise ValueError('nonlocal edge')
    if speakers[target] == speakers[target-1]:
        return False
    if arm == 'empty':
        return False
    pair = updates[0].pair if 0 in updates else None
    if arm == 'local':
        return pair == frozenset(speakers[first:target+1])
    if arm == 'window':
        return pair == frozenset(speakers)
    if arm == 'observed':
        return len(set(speakers[:target+1])) == 2
    if arm == 'sticky':
        if not pair:
            return False
        violations = (speaker not in pair for speaker in speakers[:target+1])
        return not any(accumulate(violations, max))
    if arm != 'versioned':
        raise ValueError('unknown arm')
    state = State()
    for i in range(target+1):
        state = state.step(i, speakers[i], updates.get(i))
    return state.start is not None and first >= state.start


def controls():
    """Hand-labelled intervention schedules. The intervening messages carry no roles."""
    bound = Binding(1, PAIR)
    renew = Binding(2, PAIR)
    revoked = Binding(2, None)
    for size in (20, 50):
        for support in ('AB', 'ABA'):
            target = size - 4
            first = target - len(support) + 1
            for name, changes, updates, valid in (
                ('stable', {}, {0: bound}, True),
                ('suffix', {size-1: 'C'}, {0: bound}, True),
                ('unbound', {}, {}, False),
                ('wrong_pair', {}, {0: Binding(1, frozenset('AC'))}, False),
                ('expired_outside_tail', {1: 'C'}, {0: bound}, False),
                ('new_pair_before', {1: 'C'}, {0: bound, first: renew}, True),
                ('new_pair_midspan', {}, {0: bound, target: renew}, False),
                ('late_binding', {}, {target+1: bound}, False),
                ('revoked', {}, {0: bound, first: revoked}, False),
                ('replayed_earlier', {}, {0: bound, 1: revoked, first: bound}, False),
                ('repeat_after_outsider', {1: 'C'}, {0: bound, first: bound}, False),
                ('conflicting_repeat', {}, {0: bound, first: Binding(1, None)}, False),
                ('reopened', {}, {0: bound, 1: revoked, first: Binding(3, PAIR)}, True),
                ('repeat_inside', {}, {0: bound, target: bound}, True),
                ('different_people', {}, {0: bound, 1: Binding(2, frozenset('AC'))}, False),
                ('nonretroactive', {}, {0: bound, target+1: revoked}, True),
            ):
                speakers = ['A'] * size
                speakers[first:target+1] = support
                for index, who in changes.items():
                    speakers[index] = who
                yield name, (speakers, updates, first, target), valid


def synthetic():
    entries = list(controls())
    stats = {arm: Counter() for arm in ARMS}
    for _, args, goal in entries:
        people, changes, first, end = args
        for arm in ARMS:
            predicted = allowed(*args, arm)
            prefix = allowed(people[:end+1], changes, first, end, arm)
            stats[arm][('T' if predicted == goal else 'F') + ('P' if predicted else 'N')] += 1
            stats[arm]['prefix_change'] += int(prefix != predicted)
    timings = {key: [] for key in ARMS}
    for j in range(210):
        k = j % len(ARMS)
        for arm in ARMS[k:]+ARMS[:k]:
            start = process_time_ns()
            for _, args, _ in entries:
                allowed(*args, arm)
            if j >= 10:
                timings[arm].append((process_time_ns()-start)/1e6)
    for arm, ts in timings.items():
        stats[arm]['batch_ms'] = [round(sorted(ts)[ceil(q*len(ts))-1], 6) for q in (.5, .95, .99)]
        stats[arm]['per_cpu_second'] = round(len(entries)*len(ts)*1000/sum(ts))
    return dict(rows=len(entries), arms=stats)


def actor_edges(turns, out, causal):
    """Static-pair specialization. Ignore the suffix starting at the first outsider.

    Only the participant eligibility of new actor links is tested. The original
    decoder still processes all turns, including any later corrections.
    """
    if causal:
        stop = next((i for i, t in enumerate(turns) if t['speaker'] not in PAIR), len(turns))
        turns = turns[:stop]
        out = {k: [x for x in out[k] if x['predicate'][0] < stop]
               for k in ('events', 'candidates', 'triples', 'argument_candidates')}
    choices = h.proposals(turns, out, dyad=PAIR)
    return {edge for edge in h.decide(choices, 'fusion') if edge[1] == 'actor'}


def development():
    path = DATA / 'dev' / 'rows.jsonl'
    if sha256(path.read_bytes()).hexdigest() != DEV:
        raise ValueError('development input drift')
    rows = read_rows('dev')
    totals = Counter()
    cfg = dict(mode='candidate', segment_consensus=True, state_subjects=True, subject_types=True,
               history_transfer='postposition', contrastive_negation=True, modality='scoped')
    for row in rows:
        turns = row['turns']
        previous = None
        for label, suffix in (('original', []), ('suffix', [dict(speaker='C', text='嗯。')])):
            text = turns + suffix
            result = analyze_dialogue(text, cfg.copy())
            totals['calls'] += 1
            diag = result['diagnostics']
            if (result['engine_version'] != 's90-engine/1.16.0' or diag['selected'] != 'candidate'
                    or diag['errors'] or diag['missing_modules'] or diag['input_mutations']):
                raise ValueError('degraded route')
            current = {arm: actor_edges(text, result, arm == 'sticky') for arm in ('window', 'sticky')}
            gold = h.base.gold(row)
            for arm, edges in current.items():
                totals[label+'_'+arm+'_predicted'] += len(edges)
                totals[label+'_'+arm+'_hit'] += len(edges & gold)
                if previous is not None:
                    totals[arm+'_changed_dialogues'] += int(edges != previous[arm])
            previous = current
    return dict(rows=len(rows), counts=totals, dev=DEV, route=cfg)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        result = dict(synthetic=synthetic(), development=development(),
                      python=platform.python_version(), generated=0,
                      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
