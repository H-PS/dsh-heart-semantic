"""Independent train/dev bounds. Capture actual frames before predicate rejection.

Only inference, its training procedure and the frozen prediction digest are
shared. No gold reaches the decoder. The oracle counters do not produce events.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

from scripts import history51_support as study
from scripts.history51_support import prior, old
from s90_lanes.argument import link
from s90_lanes.argument.spans import THIRD, animate
from s90_lanes.eval.dataset import surface


REFERENCE = 'e7cb1bfd24ce643417b15f3be3415406681e4b723fb6a29e5cd55b50e370a436'
UPPER = '48312164acafdc015eceb30f0a3fdd2572b50000a69bec81885dd286b1a77ae0'
SUBJECT = {'actor', 'experiencer'}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def edge(item):
    return tuple(item['predicate']), item['role'], tuple(item['span'])


def history(items):
    return {e for e in items if e[2][0] < e[0][0]}


def cells(e):
    """Slots and individual UTF-16 units occupied by an edge, per predicate."""
    p, role, (turn, left, right) = e
    check(0 <= left < right and 0 <= turn <= p[0], 'invalid edge')
    return {(p, 'subject' if role in SUBJECT else role)} | {(p, turn, u) for u in range(left, right)}


def capacity(items, fixed=()):
    """Independent set by incremental state expansion. Inputs are gold-sized."""
    occupied = set()
    for e in fixed:
        footprint = cells(e)
        check(occupied.isdisjoint(footprint), 'incompatible reservations')
        occupied |= footprint
    groups = defaultdict(list)
    for e in items:
        footprint = cells(e)
        if occupied.isdisjoint(footprint):
            groups[e[0]].append(footprint)
    total = 0
    for group in groups.values():
        check(len(group) <= 9, 'excessive oracle group')
        states = [(set(), 0)]
        for footprint in group:
            states.extend([(used | footprint, n+1) for used, n in states if used.isdisjoint(footprint)])
        total += max(n for _, n in states)
    return total


def ceilings(covered, selected, emitted):
    chosen = {e for e in covered if e[0] in selected}
    return Counter(pool=len(covered), history_pool=len(history(covered)),
                   all_roles=capacity(covered), all_history=capacity(history(covered)),
                   selected_roles=capacity(chosen), selected_history=capacity(history(chosen)),
                   keep_local=capacity(history(chosen), emitted-history(emitted)))


def best_subsets(pairs, gold):
    """Exact micro optimum over arbitrary subsets of entire frozen frames.

    For each attainable true-positive count keep only the smallest number of
    predicted edges. O(number of frames * gold) time and O(gold) storage.
    Each objective may select different frames. No between-frame constraints.
    """
    frontier = {0: 0}
    for hits, size in pairs:
        check(0 <= hits <= size, 'bad frame counts')
        if not hits:
            continue
        for k, n in tuple(frontier.items()):
            frontier[k+hits] = min(frontier.get(k+hits, n+size), n+size)
    check(0 < gold and max(frontier) <= gold, 'bad gold count')
    def point(k):
        n = frontier[k]
        return dict(hit=k, predicted=n, gold=gold, f1=round(2*k/(gold+n), 6),
                    recall=round(k/gold, 6), precision=round(k/n, 6) if n else None)
    return dict(best_f1=point(max(frontier, key=lambda k: 2*k/(gold+frontier[k]))),
                best_recall=point(max(frontier)),
                best_recall_p80=point(max(k for k, n in frontier.items() if 5*k >= 4*n)))


def infer(rows, weights):
    """Read the decoder's masked arguments and decisions once, with no replay."""
    traces = []
    def refine(turns, candidates, args, context, **options):
        result = prior.extend(turns, candidates, args, context, weights=weights, **options)
        traces.append(dict(candidates=candidates, raw=args, context=context, choices={}, gates={}, options=set()))
        return result

    def observe(predicate, items):
        t = traces[-1]
        p = tuple(predicate['predicate'])
        check(p not in t['choices'], 'duplicate frame')
        chosen, rejected, conflicts = guarded_select(predicate, items)
        t['choices'][p] = {edge(a) for a in chosen}
        t['options'].update(map(edge, items))
        low = predicate['confidence'] < .5
        if chosen:
            support = sum(x['confidence'] for x in chosen) / len(chosen)
            conflicts_n = sum(x['confidence'] > .5 for x in rejected)
            score = .68*predicate['confidence'] + .32*support - min(.10, .02*conflicts_n)
        else:
            score = .82*predicate['confidence']
        if low or score < .5:
            t['gates'][p] = 'both' if low and score < .5 else 'predicate_only' if low else 'frame_only'
        return chosen, rejected, conflicts

    with study.guarded(True):
        guarded_select = link.select_links
        with patch.object(link, 'select_links', observe):
            outputs, cpu = old.run([dict(id=r['id'], turns=r['turns']) for r in rows], refine)
    check(len(traces) == len(rows) == len(outputs), 'unpaired inference')
    return traces, outputs, cpu


def veto(turns, t, e):
    """Check missing historical anchors directly, without inserting probe edges."""
    p, role, s = e
    ctx = t['context']
    i, j = s[0], p[0]
    if role in SUBJECT:
        for item in t['raw']:
            q, r, a = edge(item)
            if (p == q and r in SUBJECT and a[0] == j and a[2] <= p[1] and item['confidence'] >= .5
                    and animate(surface(turns, a)) and surface(turns, a) not in THIRD):
                return 'explicit_subject'
    if j-i > 4:
        return 'window'
    if ctx['segments'][i] != ctx['segments'][j]:
        return 'topic'
    if any(v['predicate'][0] == i for v in ctx['revisions']):
        return 'revision'
    if link._REPORTED.search(turns[i]['text']) or any(
            v['predicate'][0] == i and (v.get('status') == 'rejected' or
            v.get('source') in {'reported', 'hypothetical'}) for v in ctx['events']):
        return 'unsafe'
    word = surface(turns, s)
    same = turns[i]['speaker'] == turns[j]['speaker']
    if word == '你':
        if role not in SUBJECT or same or j-i != 1 or len({x['speaker'] for x in turns[:j+1]}) != 2:
            return 'addressee'
    elif word in THIRD | {'你们', '自己'}:
        return 'pronoun'
    elif not same and any(token in word for token in ('我', '你', '本人', '自己')):
        return 'cross_person'


def banks(t, output):
    base = [item for item in output['argument_candidates'] if prior.MARK not in item['evidence']]
    prior_scores = {tuple(x['span']): ('fusion:alternative' not in x['evidence'], x['score'])
                    for x in t['candidates']}
    ranking = defaultdict(dict)
    local, counts = set(), Counter()
    for item in base:
        p, r, s = edge(item)
        counts[p, r] += 1
        if p[0] == s[0]:
            local.add((r, s))
            if r in SUBJECT | {'theme', 'recipient', 'location'}:
                k = ranking[s[0]]
                k[r, s] = max(k.get((r, s), ()), (item['confidence'], *prior_scores[p]))
    top = set()
    for rank in ranking.values():
        top.update(sorted(rank, key=lambda k: (rank[k], k), reverse=True)[:8])
    return counts, dict(source8=top, local=local)


def failure(e, pool, emitted):
    p, role, s = e
    if e in emitted:
        return 'hit'
    if e in pool:
        rival = next((a for a in emitted if a[0] == p and (role == a[1] or {role, a[1]} <= SUBJECT)), None)
        if not rival:
            return 'reachable:vacant_overlap' if any(cells(a) & cells(e) for a in emitted) else 'reachable:vacant'
        if rival[2][0] == p[0]:
            return 'reachable:local'
        if rival[2][0] != s[0]:
            return 'reachable:history:wrong_turn'
        if rival[1] != role:
            return 'reachable:history:wrong_role'
        units = {(s[0], i) for i in range(*s[1:])}
        actual = {(s[0], i) for i in range(*rival[2][1:])}
        return 'reachable:history:' + ('disjoint' if not units & actual else
                                      'nested' if units < actual or actual < units else 'crossing')
    variants = [(r, a) for q, r, a in pool if q == p and a[0] == s[0]]
    if any(a == s for _, a in variants):
        return 'absent:wrong_role'
    common = {r for r, a in variants if max(a[1], s[1]) < min(a[2], s[2])}
    if common:
        return 'absent:boundary' if role in common else 'absent:boundary_and_role'
    return 'absent:disjoint' if variants else 'absent:no_origin'


def aggregate(rows, traces, outputs):
    groups = {name: defaultdict(Counter) for name in
              ('ceilings', 'stages', 'unselected_history', 'fixed_links', 'roles', 'speakers')}
    masks, bottlenecks, denominators = Counter(), Counter(), Counter()
    pairs = defaultdict(list)
    check(len(outputs) == len(rows) and outputs.keys() == {r['id'] for r in rows}, 'wrong ids')
    for row, t in zip(rows, traces, strict=True):
        out = outputs[row['id']]
        turns = row['turns']
        frame = t['choices']
        selected = {tuple(e['predicate']) for e in out['events']}
        emitted = {edge(item) for item in out['triples']}
        pool = {edge(item) for item in out['argument_candidates']}
        check(len(pool) == len(out['argument_candidates']) and len(emitted) == len(out['triples'])
              and len(selected) == len(out['events']), 'duplicate prediction')
        check(emitted == set().union(*(frame[p] for p in selected)), 'selected edges changed')
        check(emitted <= t['options'] <= pool, 'unpublished edge')
        check(frame.keys() == {tuple(c['predicate']) for c in out['candidates']}, 'missing frame')
        for item in out['diagnostics']['rejected_predicates']:
            p = tuple(item['predicate'])
            if item['reason'] == 'below_joint_threshold':
                check(p in t['gates'], 'gate drift')
            else:
                check(p not in t['gates'], 'unexpected rejection')
                t['gates'][p] = item['reason']
        check(t['gates'].keys() == frame.keys()-selected, 'missing decision')
        expected = {tuple(e['predicate']): {(tuple(e['predicate']), r, tuple(a))
                    for r, a in e['roles'].items()} for e in row['gold']['events']}
        gold = set().union(*expected.values())
        masks.update(removed=len(pool-t['options']), gold_removed=len(gold & (pool-t['options'])))
        counts, sources = banks(t, out)
        available = pool & gold
        extra = {e for e in history(gold-pool) if e[0] in frame}
        blocked = {e: veto(turns, t, e) for e in extra}
        eligible = {e for e in extra if not blocked[e]}
        offers = {e for e in eligible if e[1:] in sources['source8'] and counts[e[:2]] < 4}
        pools = dict(exported=available, before_slot_top1=available|offers,
                     any_eligible_history=available|eligible, ignore_history_veto=available|extra)
        for name, bank in sources.items():
            spans = {s for _, s in bank}
            pools[name+'_same_role'] = available|offers|{e for e in eligible if e[1:] in bank}
            pools[name+'_any_role'] = available|offers|{e for e in eligible if e[2] in spans}
        for name, covered in pools.items():
            groups['ceilings'][name].update(ceilings(covered, selected, emitted))
        for e in eligible:
            k = ('top1' if e in offers else 'full' if e[1:] in sources['source8'] else
                 'below8' if e[1:] in sources['local'] else 'source_missing')
            bottlenecks[k] += 1
        occupied = {(i, x) for i, a, b in selected for x in range(a, b)}
        overlap = {p for p in frame if any((p[0], x) in occupied for x in range(*p[1:]))}
        for e in history(gold):
            p, role, s = e
            stage = 'selected' if p in selected else 'unselected'
            if p not in frame:
                reason = 'no_predicate'
            elif e in pool and p not in selected:
                reason = 'reachable'
            elif blocked.get(e):
                reason = 'blocked:' + blocked[e]
            else:
                reason = failure(e, pool, emitted)
            groups['stages'][stage][reason] += 1
            label = stage+'/'+reason
            groups['roles'][label][role] += 1
            same = turns[p[0]]['speaker'] == turns[s[0]]['speaker']
            groups['speakers'][label]['same' if same else 'different'] += 1
            if p in t['gates']:
                category = ('overlap/' if p in overlap else 'disjoint/') + t['gates'][p]
                status = 'would_hit' if e in frame[p] else 'in_pool' if e in pool else 'absent'
                groups['unselected_history'][category][status] += 1
        activate = {p for p, gate in t['gates'].items()
                    if gate in ('predicate_only', 'both', 'frame_only') and history(frame[p])}
        arms = dict(guard=selected, history_any=selected|activate, history_without_overlap=selected|(activate-overlap),
                    history_and_frame=selected|{p for p in activate if t['gates'][p] == 'predicate_only'},
                    oracle_predicates=expected.keys() & frame.keys(), oracle_remove_false=expected.keys() & selected)
        for name, keep in arms.items():
            scoring = groups['fixed_links'][name]
            guess = set().union(*(frame[p] for p in keep))
            scoring.update(strict=sum(expected.get(p) == frame[p] for p in keep))
            for field, target, actual in (('predicate', expected.keys(), keep), ('role', gold, guess),
                                          ('historical_role', history(gold), history(guess))):
                scoring[field+'_hit'] += len(target & actual)
                scoring[field+'_gold'] += len(target)
                scoring[field+'_predicted'] += len(actual)
            if row['domain'] == 'daily':
                scoring.update(daily_role_hit=len(gold & guess), daily_total=len(gold)+len(guess))
        objectives = dict(role=gold, historical_role=history(gold))
        if row['domain'] == 'daily':
            objectives['daily'] = gold
        for objective, target in objectives.items():
            denominators[objective] += len(target)
            for p, predicted in frame.items():
                if objective == 'historical_role':
                    predicted = history(predicted)
                pair = len(predicted & target), len(predicted)
                pairs['all', objective].append(pair)
                if p in selected:
                    pairs['selected', objective].append(pair)
    optima = {scope+'/'+name: best_subsets(values, denominators[name]) for (scope, name), values in pairs.items()}
    return groups, dict(oracle_frame_subsets=optima, inline_mask=masks, eligible_missing=bottlenecks)


def experiment():
    def load(name, expected):
        raw = (study.SNAPSHOT.parent / name).read_bytes()
        check(sha256(raw).hexdigest() == expected, 'unexpected reference: '+name)
        return json.loads(raw)
    base = load('HISTORY52-dev.json', REFERENCE)
    inputs = study.inventory()
    check(inputs.items() <= base['files'].items(), 'route drift')
    _, train, dev = prior.manifest()
    start = process_time_ns()
    weights = prior.fit_slots(prior.fit_rows(train)['active'], 'root')
    fit = (process_time_ns()-start)/1e6
    traces, outputs, cpu = infer(dev, weights)
    signature = old.reference.signature(outputs.values())
    check(signature == base['arms']['guard']['signature'], 'guard drift')
    start = process_time_ns()
    groups, extra = aggregate(dev, traces, outputs)
    upper = load('UPPER53-dev.json', UPPER)
    check(upper['signature'] == signature and upper['reference'] == REFERENCE and
          upper['train'] == old.audit.digest(train) and upper['dev'] == old.audit.digest(dev)
          and upper['weights'] == old.audit.digest(weights), 'comparison drift')
    for name, observed in groups.items():
        check(dict(observed) == upper[name], 'recount mismatch: '+name)
    check(study.inventory() == inputs, 'input changed')
    return dict(**groups, **extra, **cpu, calls=len(dev), generated=0, reference=REFERENCE, upper=UPPER,
                train=upper['train'], dev=upper['dev'], signature=signature, model=upper['weights'],
                train_cpu_ms=round(fit, 3), recount_cpu_ms=round((process_time_ns()-start)/1e6, 3),
                peak_kib=old.peak_rss_kib(), script=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(experiment(), sort_keys=True, indent=2, allow_nan=False))
