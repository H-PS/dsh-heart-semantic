"""Independent, dev-only accounting for the history69 scoring projections.

No fitting. Compare a default history69 study with causal prefixes and
participant controls, and test the same decisions on a later engine.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import process_time_ns

from threadpoolctl import threadpool_limits

from scripts import history69 as trial
from s90_integrated.schema import ROLES, validate_span
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import DATA, read_rows
from s90_lanes.integration.api import analyze_dialogue


DEV = 'e3eae4c6eee5803fb1cdbdc7fa255bc7958d272e9a9406e24647f89d511f6c72'
ROUTES = {
    '1.14.0': dict(mode='candidate', segment_consensus=True, state_subjects=True,
                   subject_types=True, history_transfer='postposition'),
    '1.16.0': dict(mode='candidate', segment_consensus=True, state_subjects=True,
                   subject_types=True, history_transfer='postposition',
                   contrastive_negation=True, modality='scoped'),
}
ARMS = ('base', 'fusion65', 'absorbed', 'composed', 'positive_peer', 'aligned')
DYAD = frozenset(('A', 'B'))
CLAIM = ('source', 'source_span', 'factuality', 'negated', 'quoted', 'hypothetical')


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def replay(turns, version, *, dyad=DYAD, arms=ARMS):
    """Run only their non-statistical arms, which never consult the margins."""
    out = analyze_dialogue(turns, ROUTES[version].copy())
    diag = out['diagnostics']
    if (out['engine_version'] != 's90-engine/' + version or diag['selected'] != 'candidate'
            or diag['errors'] or diag['input_mutations'] or diag['missing_modules']):
        raise ValueError('degraded route')
    out.pop('consumer_views')
    original = digest(out)
    scene = trial.describe(turns, out)
    offers = trial.history65.proposals(turns, out, dyad=dyad)
    edits = trial.research64.describe(turns, out)[2]
    prior = trial.history65.project(trial.history65.history63.project(out, edits), offers,
                                    trial.history65.decide(offers, 'fusion'))
    for i, (old, new) in enumerate(zip(out['events'], prior['events'], strict=True)):
        if old['predicate'] != new['predicate']:
            raise ValueError('unexpected predicate edit')
        if roles(old) == roles(new):
            if any(old.get(k) != value for k, value in new.items() if k != 'arguments'):
                raise ValueError('untracked claim edit')
            prior['events'][i] = old
    scores = {'joint': dict.fromkeys(scene, 0.), 'masked': dict.fromkeys(scene, 0.)}
    views = {arm: trial.compare(out, prior, scene, scores, arm) for arm in arms}
    if digest(out) != original or views['base']['events'] != out['events']:
        raise ValueError('baseline mutated')
    return views


def roles(event):
    return frozenset((a['role'], tuple(a['span'])) for a in event['arguments'])


def decision(view, end):
    """Compare exact predicate and role geometry up to an exclusive turn index."""
    return {tuple(e['predicate']): roles(e) for e in view['events'] if e['predicate'][0] < end}


def edge(a):
    return tuple(a['predicate']), a['role'], tuple(a['span'])


def inspect(turns, view, base):
    """Independently reject duplicate, intersecting, future or unsupported picks."""
    if view['candidates'] != base['candidates']:
        raise ValueError('changed predicates')
    candidates = {tuple(validate_span(c['predicate'], turns)) for c in view['candidates']}
    pool = set()
    sizes = Counter()
    for a in view['argument_candidates']:
        p, r, s = edge(a)
        validate_span(a['predicate'], turns)
        validate_span(a['span'], turns)
        if p not in candidates or r not in ROLES or not 0 <= p[0] - s[0] <= 4 or (p, r, s) in pool:
            raise ValueError('invalid pool')
        sizes[p, r] += 1
        if sizes[p, r] > 4:
            raise ValueError('pool budget')
        pool.add((p, r, s))
    old = {tuple(e['predicate']): e for e in base['events']}
    seen, triples = set(), set()
    for e in view['events']:
        p = tuple(validate_span(e['predicate'], turns))
        if p in seen or p not in candidates:
            raise ValueError('invalid predicate')
        seen.add(p)
        slots, occupied = set(), [p]
        for a in e['arguments']:
            s = tuple(validate_span(a['span'], turns))
            role = a['role']
            slot = 'actor' if role == 'experiencer' else role
            if (slot in slots or (p, role, s) not in pool or
                    any(s[0] == t and s[1] < b and a0 < s[2] for t, a0, b in occupied)):
                raise ValueError('invalid slot or span')
            occupied.append(s)
            slots.add(slot)
            triples.add((p, role, s))
        changed = p not in old or roles(old[p]) != roles(e)
        if changed:
            if e.get('memory_eligible') is not False or e.get('unresolved') is not True or e.get('status') != 'unknown':
                raise ValueError('unprotected hypothesis')
            if p not in old and (e['source'], e['factuality']) != ('unknown', 'unknown'):
                raise ValueError('unlicensed claim')
        if p in old and (any(e.get(k) != old[p].get(k) for k in (*CLAIM, 'memory_eligible'))
                         or (changed and old[p]['memory_eligible'])):
            raise ValueError('changed attribution')
    if any(old[p]['memory_eligible'] for p in old.keys() - seen):
        raise ValueError('removed eligible claim')
    if Counter(triples) != Counter(edge(a) for a in view['triples']):
        raise ValueError('stale triples')
    return triples, pool


def counts(row, view, base):
    triples, pool = inspect(row['turns'], view, base)
    truth = {tuple(e['predicate']): e for e in row['gold']['events']}
    seen = {tuple(e['predicate']): e for e in view['events']}
    gold = {(p, r, tuple(s)) for p, event in truth.items() for r, s in event['roles'].items()}
    c = Counter(predicate_gold=len(truth), predicate_predicted=len(seen),
                predicate_hit=len(truth.keys() & seen.keys()), argument_oracle_hit=len(pool & gold))
    for name, items in [('gold', gold), ('predicted', triples), ('hit', triples & gold)]:
        c['role_' + name] = len(items)
        c['historical_role_' + name] = sum(p[0] > s[0] for p, _, s in items)
    for p in truth.keys() & seen.keys():
        target, e = truth[p], seen[p]
        if dict(roles(e)) == {r: tuple(s) for r, s in target['roles'].items()}:
            c['strict'] += 1
            if e['status'] == target.get('status', target['factuality']) and all(
                    e.get(key) == target[key] for key in CLAIM if key in target):
                c['joint'] += 1
                c['joint_with_eligibility'] += int(e['memory_eligible'] == target['memory_eligible'])
    original = set(map(edge, base['triples']))
    c.update(gained=len((triples-original) & gold), lost=len((original-triples) & gold),
             added_wrong=len(triples - original - gold), removed_wrong=len(original - triples - gold))
    for a in view['argument_candidates']:
        k = edge(a)
        if k in triples - original:
            if 'confidence' not in a or not a.get('evidence'):
                c['new_picks_without_rank_or_evidence'] += 1
            elif a['confidence'] == 0:
                c['new_picks_with_zero_rank'] += 1
    return c


def summarize(rows, projected, arm):
    total = Counter()
    gains = Counter()
    for row, views in zip(rows, projected, strict=True):
        c = counts(row, views[arm], views['base'])
        total.update(c)
        gains[row['family']] += c['gained'] - c['lost']
    total.update(role_f1=round(2 * total['role_hit'] / (total['role_gold'] + total['role_predicted']), 6),
                 strict_complete_event_accuracy=round(total['strict'] / total['predicate_gold'], 6),
                 historical_role_precision=round(total['historical_role_hit'] / total['historical_role_predicted'], 6),
                 historical_role_recall=round(total['historical_role_hit'] / total['historical_role_gold'], 6))
    official = score_all(rows, [v[arm] for v in projected])
    if len(total.keys() & official.keys()) != 14:
        raise ValueError('changed scorer fields')
    for k in total.keys() & official.keys():
        if total[k] != official[k]:
            raise ValueError('independent mismatch ' + k)
    return dict(counts=total, net_hits={k: v for k, v in gains.items() if v},
                signature=trial.base.signature([v[arm] for v in projected]))


def probes(dialogues, projected, version):
    """All dev dialogues receive identical suffixes, independent of their labels."""
    outcomes = Counter()

    def observe(name, turns, expected, dyad=DYAD):
        actual = replay(turns, version, dyad=dyad, arms=('base', 'aligned'))
        outcomes[name + '_calls'] += 1
        for arm in ('base', 'aligned'):
            n = len(turns) - int(name.startswith('append_'))
            before, after = (decision(d[arm], n) for d in (expected, actual))
            outcomes[name + '_' + arm + '_changed'] += int(before != after)
        def changeset(views):
            x, y = (decision(views[arm], n) for arm in ('base', 'aligned'))
            return {(k, x.get(k), y.get(k)) for k in x.keys() | y.keys() if x.get(k) != y.get(k)}
        outcomes[name + '_repair_changed'] += int(changeset(expected) != changeset(actual))

    for turns, expected in zip(dialogues, projected, strict=True):
        for n in range(1, len(turns)):
            observe('prefix', turns[:n], expected)
        for speaker in ('A', 'C'):
            observe('append_' + speaker, [*turns, dict(speaker=speaker, text='嗯。')], expected)
        renamed = [dict(t, speaker={'A': 'X', 'B': 'Y'}[t['speaker']]) for t in turns]
        observe('rename_unbound', renamed, expected)
        observe('rename_bound', renamed, expected, frozenset(('X', 'Y')))
    return outcomes


def stress(version):
    """Extend a single public actor probe without introducing new predicates."""
    turns = [dict(speaker='A', text='四组的周报你看过吗？'), dict(speaker='B', text='扫了一眼。'),
             dict(speaker='A', text='请把五万改成八万。')]
    actor = ((2, 4, 5), 'actor', (0, 5, 6))
    report = []
    for n in (20, 50):
        for who in ('A', 'C'):
            window = turns + [dict(speaker='A', text='嗯。') for _ in range(n-4)]
            window.append(dict(speaker=who, text='嗯。'))
            views = replay(window, version, arms=('base', 'aligned'))
            seen = {k: actor in inspect(window, v, views['base'])[0] for k, v in views.items()}
            report.append(dict(n=n, last_speaker=who, actor_present=seen))
    return report


def run():
    if sha256((DATA / 'dev' / 'rows.jsonl').read_bytes()).hexdigest() != DEV:
        raise ValueError('changed development split')
    rows = read_rows('dev')
    dialogues = [r['turns'] for r in rows]
    initial = digest(rows)
    result = {}
    for version in ROUTES:
        start = process_time_ns()
        projected = [replay(t, version) for t in dialogues]
        timings = (process_time_ns() - start) / 1e6
        report = {arm: summarize(rows, projected, arm) for arm in ARMS}
        observations = probes(dialogues, projected, version)
        without = [replay(t, version, dyad=None, arms=('base', 'aligned')) for t in dialogues]
        no_dyad = summarize(rows, without, 'aligned')
        long = stress(version)
        result[version] = dict(config=ROUTES[version], arms=report, probes=observations,
                               no_dyad=no_dyad, stress=long,
                               decode_calls=2 * len(rows) + len(long) +
                               sum(v for k, v in observations.items() if k.endswith('_calls')),
                               comparison_cpu_ms=round(timings, 3))
    if digest(rows) != initial:
        raise ValueError('dev mutated')
    files = [Path(__file__), *(Path(m.__file__) for m in (trial, trial.history65, trial.research64))]
    return dict(versions=result, dev=DEV, rows=len(rows), families=len({r['family'] for r in rows}),
                scripts={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                python=platform.python_version(), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                generated=0)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
