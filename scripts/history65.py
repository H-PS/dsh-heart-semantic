"""Train/dev experiments on speaker-relative ellipsis. Scoring projections only.

No adjustments to the runtime pool, model, user attribution, or consumer views.
The dyadic variants assume a synthetic two-party exchange, never a group chat.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
from time import process_time_ns

from threadpoolctl import threadpool_limits

from scripts import history62 as h, history63, research64
from scripts.history62 import base
from scripts.research58 import BASE
from s90_lanes.argument import link, spans, transfer57
from s90_lanes.joint import modality

ARMS = ('base', 'adjacent', 'directed', 'supported', 'reserve', 'aspect',
        'pivot', 'combined', 'guarded', 'swap', 'swap_combined', 'fusion')
WITH_SWAP = ('swap', 'swap_combined', 'fusion')
MAX_EVENTS = 8
_DIRECTIVE = re.compile(r'^(?:麻烦|劳驾|请|别|不要|千万别)')
_SPEECH = re.compile(r'说|转述|更正|口误|改口|撤回|改为|作废|取消|不是.+?是')
_MARKS = re.compile(r'["“”「」『』‘’＂]')


@dataclass(frozen=True)
class Offer:
    edge: tuple
    directed: bool
    supported: bool
    aspect: bool
    displaced: tuple | None = None
    interior: bool = False


def roles(event):
    return {a['role']: tuple(a['span']) for a in event['arguments']}


def _turn_blocked(text, events):
    return (len(events) > MAX_EVENTS or base.blocked(text)
            or bool(_SPEECH.search(text) or _MARKS.search(text) or modality._CUE.search(text))
            or any(base.veto(e) for e in events))


def _addressed(turns, p, local):
    """Require a subjectless question or directive in the target clause."""
    text = turns[p[0]]['text'].encode('utf-16-le')
    before = text[:2*p[1]].decode('utf-16-le')
    after = text[2*p[2]:].decode('utf-16-le')
    prefix = spans.PUNCT.split(before)[-1].strip()
    stop = spans.PUNCT.search(after)
    ending = (after[:stop.start()] if stop else after).rstrip()
    question = bool(stop and stop[0] in '？?') or ending.endswith(('吗', '么', '没'))
    command = _DIRECTIVE.match(prefix)
    if not question and not command:
        return False, False
    remainder = prefix[command.end():] if command else prefix
    directed = not remainder or bool(spans.MODAL.fullmatch(remainder) or spans.TIME.fullmatch(remainder))
    # A preverbal disposal construction can be explicit without a subject.
    obj = local.get('theme')
    if obj and obj[0] == p[0] and obj[2] == p[1] and command:
        directed |= remainder in ('把' + base.surface(turns, obj), '将' + base.surface(turns, obj))
    return directed, directed and bool(command or ending.startswith(('了', '过', '着')))


def _embedded(turns, p, events):
    """A pivot predicate takes this event as its complement, not as its theme."""
    for other in events:
        q = tuple(other['predicate'])
        recipient = roles(other).get('recipient')
        if (q[2] <= p[1] and recipient == p
                and spans.predicate_kind(base.surface(turns, q)) == 'pivot'):
            return True
    return False


def _actor(turns, p, previous, local):
    """Project the *previous speaker* into a possible addressee slot.

    A past 你 is usable only after that interlocutor has already adopted the
    same source offset in the unmodified decoder. No transitive generation.
    """
    if any(role in link._SUBJECT for role in local) or spans.PERSON.search(turns[p[0]]['text']):
        return
    directed, aspect = _addressed(turns, p, local)
    for origin in previous:
        earlier = roles(origin)
        s = earlier.get('actor')
        if not s or origin['negated']:
            continue
        t = p[0]
        who = base.surface(turns, s)
        speaker = turns[t-1]['speaker']
        if s[0] == t-1 and who == '我':
            repeated = False
        elif (s[0] == t-2 and who == '你' and turns[s[0]]['speaker'] == turns[t]['speaker']
              and speaker != turns[s[0]]['speaker']):
            repeated = True
        else:
            continue
        shared = any(r in local and local[r] == x for r, x in earlier.items()
                     if r in ('theme', 'location', 'instrument', 'recipient'))
        yield Offer((p, 'actor', s), directed, directed and (shared or repeated), aspect)


def _theme(turns, p, current, previous, local):
    if 'theme' in local:
        return
    embedded = _embedded(turns, p, current)
    for origin in previous:
        s = roles(origin).get('theme')
        if not s or origin['negated'] or s[0] != p[0]-1:
            continue
        word = base.surface(turns, s)
        if (word in base.state.ALL_PRONOUNS or spans.animate(word)
                or spans.PERSON.search(word) or spans.PUNCT.search(word)
                or any(base.overlap(s, q['predicate']) for q in previous)):
            continue
        yield Offer((p, 'theme', s), embedded, embedded, False)


def _expendable(rivals, edge):
    """A replacement must not evict local, learned transfer or location evidence."""
    weak = [(a['confidence'], base.key(a)) for a in rivals
            if base.key(a)[:2] == edge[:2] and a['confidence'] < .5
            and a['span'][0] < edge[0][0]
            and not {transfer57._SLOT, transfer57._LOCATION}.intersection(a['evidence'])]
    return min(weak)[1] if weak else None


def proposals(turns, out, *, dyad=None):
    """Only read original events. Cap origins, rivals and spans in every turn."""
    h.check_pool(turns, out)
    if dyad is not None and (type(dyad) is not frozenset or len(dyad) != 2
                             or any(type(x) is not str or not x.strip() for x in dyad)):
        raise ValueError('expected an explicit pair of distinct participants')
    if dyad != frozenset(t['speaker'] for t in turns):
        dyad = None
    events = defaultdict(list)
    for e in out['events']:
        events[e['predicate'][0]].append(e)
    denied = {t for t, row in enumerate(turns) if _turn_blocked(row['text'], events[t])}
    pool = {base.key(a) for a in out['argument_candidates']}
    slots = defaultdict(list)
    for a in out['argument_candidates']:
        slots[base.key(a)[:2]].append(a)
    if any(len(group) > link._LIMIT for group in slots.values()):
        raise ValueError('oversize original pool')
    result = {}
    for t in range(1, len(turns)):
        if (t in denied or t-1 in denied or not events[t-1]
                or turns[t]['speaker'] == turns[t-1]['speaker']):
            continue
        for e in events[t]:
            if e['memory_eligible']:
                continue
            p = tuple(e['predicate'])
            local = roles(e)
            offers = list(_theme(turns, p, events[t], events[t-1], local))
            if dyad:
                offers.extend(_actor(turns, p, events[t-1], local))
            for option in offers:
                edge = option.edge
                _, _, s = edge
                if s[0] in denied or any(base.overlap(s, x) for x in local.values()):
                    continue
                rivals = slots[edge[:2]]
                if edge not in pool and len(rivals) >= link._LIMIT:
                    weak = _expendable(rivals, edge)
                    if not weak:
                        continue
                    option = replace(option, displaced=weak)
                if s[0] < t-1 and not any(not w['negated'] and roles(w).get('actor') == s
                                          for w in events[s[0]]):
                    continue
                # An apparent action inside a sibling's argument may be a
                # fragment. A pivot's recipient can legitimately be a verb.
                if edge[1] == 'actor' and any(
                        q is not e and any(u == t and lo <= p[1] and p[2] <= hi
                                           for u, lo, hi in roles(q).values()) for q in events[t]):
                    option = replace(option, interior=True)
                if edge not in result or option.supported:
                    result[edge] = option
    return tuple(result[k] for k in sorted(result))


def decide(options, arm):
    """A tie between distinct source offsets resolves to NULL."""
    if arm not in ARMS:
        raise ValueError('unknown arm')
    slots = defaultdict(set)
    for option in options:
        p, role, s = option.edge
        if role not in ('actor', 'theme') or not 0 < p[0] - s[0] <= 2:
            raise ValueError('invalid offer')
        if arm in ('adjacent', 'directed', 'supported') and option.displaced:
            continue
        if arm in ('guarded', 'fusion') and option.interior:
            continue
        if (arm == 'adjacent' or arm == 'directed' and option.directed
                or arm in ('supported', 'reserve') and role == 'actor' and option.supported
                or arm in ('aspect', 'combined', 'guarded', 'swap_combined', 'fusion') and role == 'actor'
                and option.supported and option.aspect
                or arm in ('pivot', 'combined', 'guarded', 'swap_combined', 'fusion')
                and role == 'theme' and option.supported):
            slots[p, link._SLOTS[role]].add(option.edge)
    # Compare only within a predicate. Avoid quadratic work across a long session.
    picks = defaultdict(list)
    for (p, _), group in slots.items():
        if len(group) == 1:
            picks[p].append(next(iter(group)))
    return {edge for group in picks.values() for edge in group
            if all(edge == other or not base.overlap(edge[2], other[2]) for other in group)}


def project(out, options, picks):
    """Score non-assertive extra roles. Exclude consumer and trace objects."""
    events, triples = [], []
    eligible = {o.edge: o.displaced for o in options}
    if len(eligible) != len(options) or not picks <= eligible.keys():
        raise ValueError('unoffered fill')
    if any(eligible[k] is not None for k in picks):
        by_role = defaultdict(list)
        for item in out['argument_candidates']:
            by_role[base.key(item)[:2]].append(item)
        for k in picks:
            rivals = by_role[k[:2]]
            if eligible[k] is not None and (len(rivals) != link._LIMIT
                    or k in map(base.key, rivals) or eligible[k] != _expendable(rivals, k)):
                raise ValueError('invalid eviction')
    displaced = {eligible[k] for k in picks} - {None}
    pool = [a for a in out['argument_candidates'] if base.key(a) not in displaced]
    if len(pool) + len(displaced) != len(out['argument_candidates']):
        raise ValueError('missing displacement')
    prior = set(map(base.key, pool))
    consumed = set()
    by_pred = defaultdict(list)
    for p, role, s in sorted(picks):
        by_pred[p].append((role, s))
    for e in out['events']:
        p = tuple(e['predicate'])
        added = by_pred[p]
        args = [dict(role=a['role'], span=a['span']) for a in e['arguments']]
        for role, s in added:
            if (e['memory_eligible'] or base.veto(e) or not 0 < p[0]-s[0] <= 2
                    or role not in ('actor', 'theme')
                    or any(link._SLOTS[a['role']] == link._SLOTS[role]
                           or base.overlap(s, a['span']) for a in args)):
                raise ValueError('forbidden fill')
            edge = (p, role, s)
            item = dict(role=role, span=list(s))
            consumed.add(edge)
            args.append(item)
            if edge not in prior:
                pool.append(dict(item, predicate=list(p)))
        frame = {k: e[k] for k in ('predicate', 'factuality', 'status', 'negated', 'quoted',
                'hypothetical', 'source', 'source_span', 'memory_eligible', 'unresolved') if k in e}
        if added:
            frame.update(status='unknown', memory_eligible=False, unresolved=True)
        events.append(dict(frame, arguments=args))
        triples.extend(dict(a, predicate=list(p)) for a in args)
    if consumed != picks:
        raise ValueError('unknown predicate')
    if (max(Counter(base.key(a)[:2] for a in pool).values(), default=0) > link._LIMIT
            or not set(map(base.key, triples)) <= set(map(base.key, pool))):
        raise ValueError('invalid projected pool')
    return dict(events=events, triples=triples, candidates=out['candidates'], argument_candidates=pool)


def profile(rows, original, views):
    """Read gold only after every arm has made its predictions."""
    scores = base.score_all(rows, views)
    groups = defaultdict(Counter)
    changes = Counter()
    joint = Counter(before=0, after=0, gained=0, lost=0, changed_status=0)
    for row, old, view in zip(rows, original, views, strict=True):
        base.check_decisions(row['turns'], view)
        gold = base.gold(row)
        targets = {tuple(e['predicate']): e for e in row['gold']['events']}
        was, now = (set(map(base.key, result['triples'])) for result in (old, view))
        before, after = (set(map(base.key, result['argument_candidates'])) for result in (old, view))
        added, dropped = now-was, was-now
        if (not after-before <= added or base.history(added | dropped) != added | dropped
                or not now <= after or before.intersection(was) - after
                or view['candidates'] != old['candidates']):
            raise ValueError('invalid change of support')
        affected = {e[0] for e in added | dropped}
        for a, b in zip(old['events'], view['events'], strict=True):
            if any(a.get(k) != b.get(k) for k in ('predicate', 'source', 'source_span', 'quoted',
                     'negated', 'hypothetical', 'factuality', 'memory_eligible')):
                raise ValueError('changed claim')
            p = tuple(a['predicate'])
            if p in affected and (b['status'] != 'unknown' or not b['unresolved'] or b['memory_eligible']):
                raise ValueError('unprotected change')
            if p not in affected and (a['status'], a['unresolved']) != (b['status'], b['unresolved']):
                raise ValueError('unrelated status change')
            joint['changed_status'] += a['status'] != b['status']
            if p in targets:
                x, y = (research64.joint_match(event, targets[p]) for event in (a, b))
                joint.update(before=int(x), after=int(y), gained=int(y and not x), lost=int(x and not y))
        for e in added:
            reason = 'hit' if e in gold else 'bad_predicate' if e[0] not in targets else 'bad_role'
            changes[e[1] + '_' + reason] += 1
        groups[row['family']].update(
            predicted=len(was), gold=len(gold), hits=len(was & gold), added=len(added), removed=len(dropped),
            gained=len(added & gold), lost=len(dropped & gold), pool_added=len(after-before),
            pool_gained=len((after-before) & gold), evicted=len(before-after), pool_lost=len((before-after) & gold))
    counts = Counter()
    for g in groups.values():
        counts.update(g)
    if (counts['hits'] + counts['gained'] - counts['lost'] != scores['role_hit']
            or counts['predicted'] + counts['added'] - counts['removed'] != scores['role_predicted']):
        raise ValueError('inconsistent accounting')

    def gain(g):
        denom = g['predicted'] + g['gold']
        return (2 * (g['hits'] + g['gained'] - g['lost']) / max(1, denom + g['added'] - g['removed'])
                - 2 * g['hits'] / max(1, denom))
    omit = [gain(counts - g) for g in groups.values()]
    domains = scores.pop('by_domain')
    return dict(metrics=scores, domains={k: s['role_f1'] for k, s in domains.items()}, delta=counts,
                joint=joint, additions=changes, signature=base.signature(views),
                families_improved=sum(gain(g) > 0 for g in groups.values()),
                families_harmed=sum(gain(g) < 0 for g in groups.values()),
                omit_one_family_gain=[round(f(omit), 6) for f in (min, max)])


def study(rows, split):
    original, decode = h.infer([row['turns'] for row in rows], split)
    fingerprint = base.digest(original)
    setup, swap_setup = [], []
    trials, timings = defaultdict(list), defaultdict(list)
    offered = []
    for i, (row, out) in enumerate(zip(rows, original, strict=True)):
        turns = row['turns']
        start = process_time_ns()
        options = proposals(turns, out, dyad=frozenset(('A', 'B')))
        setup.append(process_time_ns()-start)
        offered.append({option.edge for option in options})
        start = process_time_ns()
        swaps = research64.describe(turns, out)[2]
        swap_setup.append(process_time_ns()-start)
        offset = i % len(ARMS)
        for arm in ARMS[offset:]+ARMS[:offset]:
            start = process_time_ns()
            picks = decide(options, arm)
            # Compute both policies on the original snapshot. Do not borrow a
            # new role as a witness for the other policy or subsequent turns.
            target = history63.project(out, swaps) if arm in WITH_SWAP else out
            trials[arm].append(project(target, options, picks))
            timings[arm].append(process_time_ns()-start)
    if (base.digest(original) != fingerprint or
            any(base.signature(results) != base.SIGNATURE[split] for results in (original, trials['base']))):
        raise ValueError('baseline drift')
    opportunities = Counter()
    for row, out, choices in zip(rows, original, offered, strict=True):
        truth = base.history(base.gold(row))
        pool = set(map(base.key, out['argument_candidates']))
        opportunities.update(offers=len(choices), true=len(choices & truth),
                             outside=len(choices-pool), new_true=len(choices & truth - pool))
    return dict(calls=len(rows), families=len({row['family'] for row in rows}), decode_cpu=decode,
                setup_cpu=base.cpu(setup), swap_setup_cpu=base.cpu(swap_setup),
                diagnosis=base.diagnose(rows, original), opportunities=opportunities,
                arms={a: dict(profile(rows, original, trials[a]), project_cpu=base.cpu(timings[a]))
                      for a in ARMS})


def run():
    data = base.datasets()
    research64.check_partitions(data)
    results = {split: study(rows, split) for split, rows in zip(('train', 'dev'), data, strict=True)}
    if base.digest(data) != base.INPUTS:
        raise ValueError('inputs changed')
    return dict(results, inputs=base.INPUTS, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                generated=0, peak_kib=base.peak_rss_kib(), python=platform.python_version(),
                engine='s90-engine/1.14.0', route=BASE)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(run(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
