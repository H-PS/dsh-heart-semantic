"""Fixed-frame rescore of local vs historical vs NULL links, train/dev only.

Serial research adapter. The base engine owns frame selection, proposed
boundaries, source restrictions, scope, edits and candidate confidences.
"""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from unittest.mock import patch

from scripts import history51_support as support
from scripts.history51_support import joint, old, prior
from s90_lanes.argument import link
from s90_lanes.argument.spans import animate, predicate_kind
from s90_lanes.predicate.competition import vectors

REFERENCE = prior.REFERENCE.parent / 'HISTORY52-dev.json'
SHA = 'e7cb1bfd24ce643417b15f3be3415406681e4b723fb6a29e5cd55b50e370a436'
ARMS = ('guard', 'score', 'all', 'conditional', 'keep', 'fill', 'agree')


def index(turns, candidates, pool):
    """Index non-recursive mention evidence and predicate geometry once per call."""
    raw = [turn['text'].encode('utf-16-le') for turn in turns]

    def read(s):
        i, l, r = s
        return raw[i][l*2:r*2].decode('utf-16-le')

    shape = {tuple(c['span']): x for c, x in zip(candidates, vectors(turns, candidates), strict=True)}
    active = defaultdict(list)
    for c in candidates:
        if 'fusion:alternative' not in c['evidence']:
            active[c['span'][0]].append(tuple(c['span']))
    mention, exact, salience = Counter(), Counter(), Counter()
    for item in pool:
        p, role, s = old.key(item)
        if s[0] == p[0]:
            mention[s] = max(mention[s], item['confidence'])
            exact[role, s] = max(exact[role, s], item['confidence'])
            if p in active[p[0]]:
                salience[s] = max(salience[s], item['confidence'])

    def describe(item, group, selected):
        p, role, s = old.key(item)
        i, l, r = s
        t, start, _ = p
        if not 0 <= t - i <= link._WINDOW:
            raise ValueError('out-of-window source')
        kind = predicate_kind(read(p))
        word = read(s)
        history = int(t != i)
        rivals = [x for x in group if x is not item]
        score = dict(edge=item['confidence'], seed=shape[p]['seed'], history=history,
                     rival=max((x['confidence'] for x in rivals), default=0.),
                     local=max((x['confidence'] for x in rivals if x['span'][0] == t), default=0.))
        nested = [x['span'] for x in rivals if x['span'][0] == i and x['span'][1] < r and l < x['span'][2]]
        relation = {
            'role:' + role: 1, 'type:' + kind: 1, 'slot:' + kind + ':' + role: 1,
            'same': int(turns[t]['speaker'] == turns[i]['speaker']), 'distance': t-i,
            'width': min(len(word), 8), 'human': int(animate(word)), 'personal': int(word in link._PERSONAL),
            'target_question': int(turns[t]['text'].endswith(('?', '？'))),
            'source_question': int(turns[i]['text'].endswith(('?', '？'))),
            'source_events': min(len(active[i]), 4), 'target_events': min(len(active[t]), 4),
            'left': int(l == 0), 'initial': int(start == 0), 'mention': mention[s] * history,
            'exact': exact[role, s] * history, 'salient': salience[s] * history,
            'one_hop': int(prior.MARK in item['evidence']),
            'longer': int(any(lo >= l and hi <= r and (l, r) != (lo, hi) for _, lo, hi in nested)),
            'shorter': int(any(lo <= l and hi >= r and (l, r) != (lo, hi) for _, lo, hi in nested)),
            'contains_action': int(any(l <= a and b <= r for _, a, b in active[i])),
            'before_action': int(any(a == r for _, a, _ in active[i])),
            'after_action': int(any(b == l for _, _, b in active[i])),
            'active_time': int(bool(link.TIME.search(word))), 'head': int(bool(link._QUANTITY.search(word))),
        }
        for other in selected:
            if prior.slot(other) != prior.slot(item):
                relation[('past:' if other['span'][0] < t else 'here:') + other['role']] = 1
        return score, score | relation | shape[p]

    return describe


def groups(options, selected, describe):
    """Do not disturb an overt winner or permit overlap with another slot."""
    by_slot = defaultdict(list)
    for item in options:
        by_slot[prior.slot(item)].append(item)
    for (p, slot), group in by_slot.items():
        if all(x['span'][0] == p[0] for x in group):
            continue
        chosen = [x for x in selected if prior.slot(x)[1] == slot]
        if chosen and chosen[0]['span'][0] == p[0]:
            continue
        taken = [x['span'] for x in selected if prior.slot(x)[1] != slot]
        group = [x for x in group if not old.audit.overlaps(x['span'], taken)]
        if not any(x['span'][0] < p[0] for x in group):
            continue
        yield (p, slot), [(x, describe(x, group, selected)) for x in group]


def vote(model, group, field):
    """A tied top choice or one failing to beat NULL is not an affirmative vote."""
    scores = prior.posterior(model, [v[field] for _, v in group])
    best = max(range(len(group)), key=scores.__getitem__)
    if scores[best] <= max([1-sum(scores)] + [v for i, v in enumerate(scores) if i != best]) + 1e-12:
        return None
    return dict(group[best][0], joint_score=round(scores[best], 6))


def choose(arm, models, group, current):
    if arm == 'fill' and current:
        return current
    if arm in ('score', 'all', 'conditional'):
        return vote(models[arm], group, int(arm != 'score'))
    if arm in ('keep', 'fill', 'agree'):
        candidate = vote(models['conditional'], group, 1)
        if arm == 'agree':
            other = vote(models['all'], group, 1)
            if candidate is None or other is None or old.key(other) != old.key(candidate):
                return current
        return candidate or current
    raise ValueError('unexpected rescore method')


def revise(selected, options, describe, arm, models):
    """Apply a simultaneous proposal. Incompatible winners retain their inputs."""
    choices = {prior.slot(x): x for x in selected}
    changes = {}
    for k, group in groups(options, selected, describe):
        current = choices.get(k)
        winner = choose(arm, models, group, current)
        if winner is None or not current or old.key(winner) != old.key(current):
            changes[k] = winner
    for k, winner in changes.items():
        if winner is None:
            choices.pop(k, None)
        elif not old.audit.overlaps(winner['span'], [v['span'] for key, v in changes.items() if v and key != k]):
            choices[k] = winner
    return sorted(choices.values(), key=lambda x: x['role'])


def _run(rows, models, arm, collect=None):
    """Only revise roles after the frame and factuality tests have run."""
    if arm not in ARMS:
        raise ValueError('unexpected arm')
    strategy = partial(prior.extend, weights=models['slot'])
    if arm == 'guard' and collect is None:
        with support.guarded(True):
            return old.run(rows, strategy)

    original = joint._dialogue_policy
    describe = None
    options = None
    index_ = -1

    def trace(turns, candidates, arguments, context, **kwargs):
        nonlocal describe, index_
        pool = strategy(turns, candidates, arguments, context, **kwargs)
        describe = index(turns, candidates, pool)
        index_ += 1
        return pool

    def capture(predicate, items):
        nonlocal options
        options = items  # Joint has already filtered out superseded inline fragments.
        return select(predicate, items)

    def policy(turns, predicate, selected, factual, revision):
        original(turns, predicate, selected, factual, revision)
        if revision:
            return
        if options is None or any(item["predicate"] != predicate for item in options):
            raise ValueError("unpaired predicate options")
        if collect is not None:
            collect.extend((index_, k, group) for k, group in groups(options, selected, describe))
            return
        changed = revise(selected, options, describe, arm, models)
        if changed != selected:
            factual.update(unresolved=True, memory_eligible=False)
            selected[:] = changed

    with support.guarded(True):
        select = link.select_links
        with patch.object(link, 'select_links', capture), patch.object(joint, '_dialogue_policy', policy):
            result = old.run(rows, trace)
    if index_ + 1 != len(rows):
        raise ValueError('unpaired route')
    return result


def run(rows, models, arm):
    return _run(rows, models, arm)


def train(rows):
    """Only the fixed training families may supply labels."""
    snapshot = REFERENCE.read_bytes()
    if sha256(snapshot).hexdigest() != SHA:
        raise ValueError('history reference changed')
    if old.audit.digest(rows) != json.loads(snapshot)['train']:
        raise ValueError('unexpected training data')
    slot = prior.fit_slots(prior.fit_rows(rows)['active'], 'root')
    groups_ = []
    raw = [dict(id=r['id'], turns=r['turns']) for r in rows]
    _run(raw, dict(slot=slot), 'guard', groups_)
    samples = defaultdict(list)
    for i, k, group in groups_:
        truth = old.gold(rows[i])
        predicates = {tuple(e['predicate']) for e in rows[i]['gold']['events']}
        for item, (score, full) in group:
            hit = int(old.key(item) in truth)
            samples['score'].append(((i, k), score, hit))
            samples['all'].append(((i, k), full, hit))
            if k[0] in predicates:
                samples['conditional'].append(((i, k), full, hit))
    counts = {key: dict(rows=len(values), groups=len({s[0] for s in values}),
                       hits=sum(s[2] for s in values)) for key, values in samples.items()}
    return dict(slot=slot, **{k: prior.fit_slots(v, 'root') for k, v in samples.items()}), counts
