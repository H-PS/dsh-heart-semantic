"""Estimate one-step theme agreement on train and dev. No runtime hooks or writes.

Each scorer-only projection can swap a selected historical theme for another
existing span. Projected events never become evidence for later decisions.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns

from scripts.research58 import (INPUTS, SIGNATURE, check_route, cpu, datasets, digest, gold,
                                key, peak_rss_kib, revised, score_all, signature, surface)
from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import validate_span
from s90_lanes.argument import link, transfer_audit
from s90_lanes.argument.spans import animate
from s90_lanes.crossturn import api as state
from s90_lanes.research.spans import COMPLEMENTS


ROUTE = 's90-engine-transfer'
ARMS = ('base', 'adjacent', 'exact', 'stem', 'positive', 'guard', 'resolved')


def stem(word):
    """Limit agreement to identical predicates or a marked potential complement."""
    if len(word) >= 3 and word[-2] in '得不' and word[-1] in COMPLEMENTS:
        return word[:-2]
    return word


def history(edges):
    return {x for x in edges if x[2][0] < x[0][0]}


def diagnose(rows, outputs):
    """Separate predicate, slot and ordering bottlenecks before any intervention."""
    missed, spurious, roles, bounds = Counter(), Counter(), defaultdict(Counter), Counter()
    for row, out in zip(rows, outputs, strict=True):
        truth = history(gold(row))
        found = history(map(key, out['triples']))
        pool = history(map(key, out['argument_candidates']))
        chosen = {tuple(e['predicate']) for e in out['events']}
        offered = {tuple(e['predicate']) for e in out['candidates']}
        labels = {tuple(e['predicate']): e['roles'] for e in row['gold']['events']}
        if not (chosen <= offered and found <= pool):
            raise ValueError('decision outside exported proposals')
        available = truth & pool
        reachable = {e for e in available if e[0] in chosen}
        occupied = {e[:2] for e in found if e[1] == 'theme'}
        bounds.update(truth=len(truth), pool=len(available), selected=len(reachable),
                      swaps=sum(e[:2] in occupied for e in reachable - found), hits=len(found & truth))
        for edge in truth - found:
            p, role, _ = edge
            error = ('no_proposal' if p not in offered else 'rejected_in' if p not in chosen and edge in pool
                     else 'rejected_out' if p not in chosen else 'no_link' if edge not in pool else 'ranking')
            missed[error] += 1
            roles[role][error] += 1
        for p, role, s in found - truth:
            error = ('wrong_predicate' if p not in labels else 'extra_role' if role not in labels[p]
                     else 'local_needed' if labels[p][role][0] == p[0]
                     else 'wrong_turn' if labels[p][role][0] != s[0] else 'wrong_span')
            spurious[error] += 1
            roles[role][error] += 1
    return dict(missed=missed, spurious=spurious, roles=roles, bounds=bounds)


def veto(event):
    return (revised(event) or event['source'] != 'speaker' or event['quoted']
            or event['hypothetical'] or event['status'] == 'rejected')


def blocked(text):
    return (state._indirect(text) or state._is_correction(text)
            or state._turn_has(text, state.SWITCH_CUES + state.CANCEL_CUES))


def overlap(a, b):
    return a[0] == b[0] and a[1] < b[2] and a[2] > b[1]


def check_decisions(turns, out):
    """Do not silently collapse duplicate slots or compare stale triples."""
    slots, edges, predicates = set(), [], set()
    for event in out['events']:
        p = tuple(validate_span(event['predicate'], turns))
        if p in predicates:
            raise ValueError('duplicate selected predicate')
        predicates.add(p)
        for a in event['arguments']:
            s = tuple(validate_span(a['span'], turns))
            slot = p, link._SLOTS[a['role']]
            if s[0] > p[0] or slot in slots:
                raise ValueError('future span or duplicate slot')
            slots.add(slot)
            edges.append((p, a['role'], s))
    if Counter(edges) != Counter(map(key, out['triples'])):
        raise ValueError('stale triples')


def proposed(turns, out, arm):
    """Require a single previous-turn witness and preserve all non-theme winners."""
    if arm not in ARMS:
        raise ValueError('unknown projection')
    if arm == 'base':
        return {}
    by_turn, pool = defaultdict(list), {}
    for item in out['argument_candidates']:
        p, role, s = key(item)
        if role != 'theme' or s[0] == p[0]:
            continue
        validate_span(s, turns)
        if (not 0 < p[0] - s[0] <= link._WINDOW or (p, s) in pool
                or not 0. <= item['confidence'] <= 1.):
            raise ValueError('invalid historical theme')
        pool[p, s] = item['confidence']
    for event in out['events']:
        if not veto(event):
            by_turn[event['predicate'][0]].append(event)
    changes = {}
    for t, group in by_turn.items():
        if not t or t-1 not in by_turn:
            continue
        for event in group:
            p = tuple(event['predicate'])
            themes = [tuple(a['span']) for a in event['arguments'] if a['role'] == 'theme']
            if not themes or themes[0][0] == t or event['memory_eligible']:
                continue
            word = surface(turns, p)
            witnesses = []
            for other in by_turn[t-1]:
                prior = surface(turns, other['predicate'])
                if (arm == 'adjacent' or word == prior
                        or arm != 'exact' and stem(word) == stem(prior)):
                    witnesses.append(other)
            if len(witnesses) != 1:
                continue
            supported = [tuple(a['span']) for a in witnesses[0]['arguments'] if a['role'] == 'theme']
            if len(supported) != 1 or supported == themes:
                continue
            s, = supported
            if pool.get((p, s), 0.) <= 0. or any(overlap(a['span'], s) for a in event['arguments']
                                                   if a['role'] != 'theme'):
                continue
            if arm == 'positive' and pool[p, s] <= .5:
                continue
            if arm == 'resolved' and (witnesses[0]['unresolved'] or witnesses[0]['negated']):
                continue
            if arm in ('guard', 'resolved'):
                # Require competing original offsets within one antecedent turn.
                # Neither a nearer witness nor surface similarity identifies a person.
                mention = surface(turns, s)
                if (s[0] != themes[0][0] or animate(mention) or mention in state.ALL_PRONOUNS
                        or any(blocked(turns[i]['text']) for i in range(s[0], t+1))
                        or len({turns[i]['speaker'] for i in range(s[0], t+1)}) > 2):
                    continue
            changes[p] = s
    return changes


def project(turns, out, arm):
    """Scoring inputs only. Do not attach consumer views or claim calibrated scores."""
    changes = proposed(turns, out, arm)
    events, triples = [], []
    for event in out['events']:
        p = tuple(event['predicate'])
        args = [dict(role=a['role'], span=list(changes[p]) if p in changes and a['role'] == 'theme'
                     else a['span']) for a in event['arguments']]
        projected = {k: event[k] for k in ('predicate', 'source', 'factuality', 'status', 'quoted', 'unresolved',
                                           'hypothetical', 'negated', 'memory_eligible', 'source_span') if k in event}
        if p in changes:
            projected.update(status='unknown', memory_eligible=False, unresolved=True)
        events.append(dict(projected, arguments=args))
        triples.extend(dict(a, predicate=list(p)) for a in args)
    return dict(events=events, triples=triples, candidates=out['candidates'],
                argument_candidates=out['argument_candidates'])


def compare(rows, outputs, reference):
    scores = score_all(rows, outputs)
    totals, by_family = Counter(), defaultdict(Counter)
    for row, out, old in zip(rows, outputs, reference, strict=True):
        check_decisions(row['turns'], old)
        check_decisions(row['turns'], out)
        prior, now = (set(map(key, x['triples'])) for x in (old, out))
        truth = gold(row)
        added, removed = now - prior, prior - now
        if (len(added) != len(removed) or not added <= set(map(key, old['argument_candidates']))
                or {e[:2] for e in added} != {e[:2] for e in removed}
                or any(e[1] != 'theme' or e[2][0] >= e[0][0] for e in added | removed)
                or any(e['memory_eligible'] != f['memory_eligible']
                       for e, f in zip(out['events'], old['events'], strict=True))):
            raise ValueError('invalid swap or eligibility change')
        counts = dict(swaps=len(added), gained=len(added & truth), lost=len(removed & truth),
                      new_fp=len(added - truth), removed_fp=len(removed - truth),
                      support=len(truth) + len(now))
        by_family[row['family']].update(counts)
        totals.update(counts)
    gains = [2 * (totals['gained']-totals['lost']-g['gained']+g['lost'])
             / (totals['support']-g['support']) for g in by_family.values()
             if totals['support'] > g['support']]
    keys = ('role_hit', 'role_predicted', 'role_gold', 'role_f1', 'historical_role_hit',
            'historical_role_predicted', 'historical_role_gold', 'historical_role_recall',
            'historical_role_precision', 'strict_complete_event_accuracy', 'factuality_accuracy',
            'argument_oracle_coverage', 'matched_status_accuracy')
    return dict(metrics={k: scores[k] for k in keys}, delta=totals,
                changed_families=sum(g['swaps'] > 0 for g in by_family.values()),
                leave_one_family_out=[round(fn(gains), 6) for fn in (min, max)] if gains else [],
                domains={k: m['role_f1'] for k, m in scores['by_domain'].items()},
                signature=signature(outputs))


def study(rows, split):
    outputs, times = [], []
    projections, timings = defaultdict(list), defaultdict(list)
    for n, row in enumerate(rows):
        turns = row['turns']
        start = process_time_ns()
        out = decode_dialogue(turns, route=ROUTE)
        times.append(process_time_ns() - start)
        check_route(out)
        check_decisions(turns, out)
        if (out['engine_version'] != 's90-engine/1.14.0' or out['provenance']['route'] != ROUTE
                or out['diagnostics']['history_transfer'] != transfer_audit.summary(
                    'postposition', out['argument_candidates'], out['events'])):
            raise ValueError('unexpected inference route')
        outputs.append(out)
        offset = n % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            start = process_time_ns()
            projections[arm].append(project(turns, out, arm))
            timings[arm].append(process_time_ns() - start)
    if signature(outputs) != SIGNATURE[split] or signature(projections['base']) != SIGNATURE[split]:
        raise ValueError('transfer decisions changed')
    arms = {a: compare(rows, projections[a], outputs) | dict(projection_cpu=cpu(timings[a])) for a in ARMS}
    profile = diagnose(rows, outputs)
    base = arms['base']['metrics']
    if (profile['bounds']['hits'] != base['historical_role_hit']
            or profile['missed'].total() + base['historical_role_hit'] != base['historical_role_gold']
            or profile['spurious'].total() + base['historical_role_hit'] != base['historical_role_predicted']):
        raise ValueError('diagnostic drift')
    return dict(profile=profile, arms=arms, decode_cpu=cpu(times), calls=len(rows),
                families=len({r['family'] for r in rows}))


def experiment():
    rows = datasets()
    if digest(rows) != INPUTS:
        raise ValueError('train/dev fingerprint changed')
    report = {name: study(group, name) for name, group in zip(('train', 'dev'), rows, strict=True)}
    if digest(rows) != INPUTS:
        raise ValueError('input mutation')
    return dict(script=sha256(Path(__file__).read_bytes()).hexdigest(), inputs=INPUTS, route=ROUTE,
                generated=0, peak_kib=peak_rss_kib(), **report)


if __name__ == '__main__':
    print(json.dumps(experiment(), sort_keys=True, allow_nan=False, indent=2))
