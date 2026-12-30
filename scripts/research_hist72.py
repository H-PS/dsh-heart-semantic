"""Bounded mention graph ablation over frozen train/dev projections, no runtime hooks."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
from time import process_time_ns

from threadpoolctl import threadpool_limits

from scripts import history69 as old
from scripts.history69 import base, history65, research64
from s90_lanes.argument import spans, subject_type
from s90_integrated.schema import utf16_offsets

ARMS = ('base', 'aligned', 'adjacent', 'stem', 'witness', 'head', 'answer', 'pair',
        'degree', 'joint', 'joint_degree')
_MEASURE = re.compile(spans.NUMBER + r'(?:眼|遍|下|次|趟|回|番|阵|会儿)')
_LIMIT = base.link._LIMIT


@dataclass(frozen=True)
class Edit:
    predicate: tuple
    role: str
    old: tuple
    new: tuple | None
    evict: tuple | None = None


def aligned(turns, out):
    """Reproduce the non-fitted aligned arm with the original 65/69 guards."""
    options = history65.proposals(turns, out, dyad=frozenset(('A', 'B')))
    swaps = research64.describe(turns, out)[2]
    prior = history65.project(history65.history63.project(out, swaps), options,
                              history65.decide(options, 'fusion'))
    for j, (x, y) in enumerate(zip(out['events'], prior['events'], strict=True)):
        if x['predicate'] != y['predicate']:
            raise ValueError('prior changed predicate')
        if history65.roles(x) == history65.roles(y):
            if any(x.get(k) != v for k, v in y.items() if k != 'arguments'):
                raise ValueError('prior changed claim')
            prior['events'][j] = x
    scene = old.describe(turns, out)
    return old.compare(out, prior, scene, dict(joint=dict.fromkeys(scene, 0.), masked={}), 'aligned')


def _nominal(turns, span):
    word = base.surface(turns, span)
    return (word not in base.state.ALL_PRONOUNS and not spans.animate(word)
            and not spans.PERSON.search(word) and not spans.PUNCT.search(word))


def graph(turns, out, prior):
    """Find original, retained witnesses only. A generated link never feeds another."""
    old.h.check_pool(turns, out)
    base.check_decisions(turns, prior)
    if prior['candidates'] != out['candidates']:
        raise ValueError('predicate pool changed')
    live = {tuple(e['predicate']): e for e in prior['events']}
    pool = {base.key(a): a for a in prior['argument_candidates']}
    if (len(pool) != len(prior['argument_candidates']) or not set(map(base.key, prior['triples'])) <= pool.keys()
            or max(Counter(k[:2] for k in pool).values(), default=0) > _LIMIT):
        raise ValueError('invalid pool')
    by_turn, slots = defaultdict(list), defaultdict(dict)
    for e in out['events']:
        by_turn[e['predicate'][0]].append(e)
    for a in out['argument_candidates']:
        p, r, s = base.key(a)
        if pool.get((p, r, s)) == a:
            slots[p, r][s] = a
    denied = {t for t, row in enumerate(turns) if history65._turn_blocked(row['text'], by_turn[t])
              or any(live.get(tuple(e['predicate'])) != e for e in by_turn[t])}
    people = set()
    edits = defaultdict(list)
    for t, row in enumerate(turns):
        people.add(row['speaker'])
        if (t < 1 or len(people) != 2 or t in denied or t-1 in denied
                or turns[t-1]['speaker'] == row['speaker']):
            continue
        for e in by_turn[t]:
            p = tuple(e['predicate'])
            args = history65.roles(e)
            theme = args.get('theme')
            if not theme or e['memory_eligible']:
                continue
            actor = args.get('actor')
            word = base.surface(turns, p)
            if theme[0] < t and not any(i in denied for i in range(theme[0], t)):
                # Compare agreement on an already selected prior theme with
                # agreement corroborated by the embedded stem's own lattice.
                proposals = defaultdict(set)
                for d in by_turn[t-1]:
                    q = tuple(d['predicate'])
                    s = history65.roles(d).get('theme')
                    if (not s or s[0] != theme[0] or d['negated'] or not _nominal(turns, s)
                            or any(base.overlap(s, x) for r, x in args.items() if r != 'theme')):
                        continue
                    proposals['adjacent'].add(s)
                    stem = base.stem(word)
                    if base.stem(base.surface(turns, q)) == stem:
                        proposals['stem'].add(s)
                        short = (t, p[1], p[1] + utf16_offsets(stem)[-1])
                        if short != p and s in slots[short, 'theme']:
                            proposals['witness'].add(s)
                for label, options in proposals.items():
                    if len(options) != 1:
                        continue
                    s, = options
                    rivals = slots[p, 'theme']
                    if s == theme or theme not in rivals:
                        continue
                    evict = None
                    if s not in rivals and len(rivals) == _LIMIT:
                        evict = history65._expendable(list(rivals.values()), (p, 'theme', s))
                        if not evict or evict[2] == theme:
                            continue
                    edits[label].append((Edit(p, 'theme', theme, s, evict),))
                # Degree modifier plus an anchored noun can license a property
                # reading. Do not use a later answer to reinterpret a question.
                if (actor and actor[0] == theme[0] and set(args) == {'actor', 'theme'}
                        and e['unresolved'] and not e['negated'] and _nominal(turns, theme)
                        and any(not d['negated'] and (s := history65.roles(d).get('theme'))
                                and s[0] == theme[0] and s[1] <= theme[1] and s[2] == theme[2]
                                for d in by_turn[theme[0]])):
                    text = row['text']
                    _, left, right = subject_type.window(text, utf16_offsets(text), *p[1:])
                    if subject_type._DEGREE.fullmatch(left) and not right:
                        edits['degree'].append((Edit(p, 'actor', actor, None),))
            elif (theme[0] == t and actor and actor[0] == t-1 and not e['negated']
                  and _MEASURE.fullmatch(base.surface(turns, theme)) and p[2] <= theme[1]
                  and len(by_turn[t-1]) == len(by_turn[t]) == 1):
                # A local verbal measure can occupy the object slot. Recover
                # the whole topical NP only if both separated ends are present.
                d, = by_turn[t-1]
                q = tuple(d['predicate'])
                source = history65.roles(d)
                fragment = source.get('theme')
                if (d['negated'] or d['memory_eligible'] or not fragment or fragment[0] != t-1
                        or source.get('actor') != actor or actor[2] != q[1]
                        or not d.get('attribution', {}).get('cues', {}).get('question')
                        or base.surface(turns, actor) != '你' or fragment[2] + 1 >= actor[1]):
                    continue
                whole = (t-1, fragment[1], actor[1])
                head = (t-1, fragment[2]+1, actor[1])
                if (whole not in slots[q, 'theme'] or head not in slots[p, 'theme']
                        or base.surface(turns, (t-1, fragment[2], fragment[2]+1)) != '的'
                        or not _nominal(turns, whole) or not _nominal(turns, head)
                        or any(base.overlap(whole, x) for r, x in source.items() if r != 'theme')
                        or any(base.overlap(whole, x) for r, x in args.items() if r != 'theme')
                        or whole not in slots[p, 'theme'] and len(slots[p, 'theme']) >= _LIMIT):
                    continue
                answer = Edit(p, 'theme', theme, whole)
                edits['head'].append((Edit(p, 'theme', theme, head),))
                edits['answer'].append((answer,))
                edits['pair'].append((Edit(q, 'theme', fragment, whole), answer))
    return edits


def project(turns, prior, edits, arm):
    if arm not in ARMS or arm == 'base':
        raise ValueError('unknown projection')
    names = (('witness', 'pair', 'degree') if arm == 'joint_degree'
             else ('witness', 'pair') if arm == 'joint' else (arm,))
    groups = [g for name in names for g in edits.get(name, ())]
    counts = Counter(x.predicate for g in groups for x in g)
    picks = {x.predicate: x for g in groups if all(counts[x.predicate] == 1 for x in g) for x in g}
    pool = {base.key(a): a for a in prior['argument_candidates']}
    events, triples = [], []
    for e in prior['events']:
        p = tuple(e['predicate'])
        if p in picks:
            edit = picks.pop(p)
            args = history65.roles(e)
            s = edit.new
            if (e['memory_eligible'] or base.veto(e) or args.get(edit.role) != edit.old
                    or (edit.role != 'theme' if s else edit.role != 'actor')):
                raise ValueError('invalid edit')
            del args[edit.role]
            if s is not None:
                base.validate_span(s, turns)
                if (not 0 <= p[0]-s[0] <= base.link._WINDOW
                        or any(base.overlap(s, x) for x in (p, *args.values()))):
                    raise ValueError('invalid mention')
                key = p, edit.role, s
                if edit.evict:
                    rivals = [a for k, a in pool.items() if k[:2] == key[:2]]
                    if (key in pool or len(rivals) != _LIMIT or edit.evict[2] == edit.old
                            or history65._expendable(rivals, key) != edit.evict):
                        raise ValueError('invalid eviction')
                    del pool[edit.evict]
                args[edit.role] = s
                pool.setdefault(key, dict(predicate=list(p), role=edit.role, span=list(s)))
            e = dict(e, arguments=[dict(role=r, span=list(x)) for r, x in args.items()],
                     unresolved=True, status='unknown', memory_eligible=False)
        events.append(e)
        triples.extend(dict(predicate=list(p), role=a['role'], span=a['span']) for a in e['arguments'])
    if (picks or max(Counter(k[:2] for k in pool).values(), default=0) > _LIMIT
            or not set(map(base.key, triples)) <= pool.keys()):
        raise ValueError('invalid projected support')
    return dict(events=events, triples=triples, candidates=prior['candidates'], argument_candidates=list(pool.values()))


def report(rows, reference, views, timing):
    metrics = base.score_all(rows, views)
    groups = defaultdict(Counter)
    joint = Counter()
    for row, before, after in zip(rows, reference, views, strict=True):
        base.check_decisions(row['turns'], after)
        truth = base.gold(row)
        a, b = (set(map(base.key, v['triples'])) for v in (before, after))
        orig, pool = (set(map(base.key, v['argument_candidates'])) for v in (before, after))
        c = groups[row['family']]
        c.update(gained=len((b-a)&truth), lost=len((a-b)&truth), new_fp=len((b-a)-truth),
                 removed_fp=len((a-b)-truth), pool_added=len(pool-orig), evicted=len(orig-pool),
                 lost_candidates=len((orig-pool)&truth), prior_hits=len(a&truth),
                 support=len(a)+len(truth), delta=len(b)-len(a))
        gold = {tuple(e['predicate']): e for e in row['gold']['events']}
        x, y = ({tuple(e['predicate']): e for e in v['events']} for v in (before, after))
        for p, g in gold.items():
            i, j = [p in m and research64.joint_match(m[p], g) for m in (x, y)]
            joint.update(before=int(i), after=int(j), gained=int(j and not i), lost=int(i and not j))
    totals = Counter()
    for c in groups.values():
        totals.update(c)
    loo = []
    for c in groups.values():
        v = {k: totals[k]-c[k] for k in totals}
        n, hit = v['support'], v['prior_hits']
        loo.append(2*(hit+v['gained']-v['lost'])/(n+v['delta']) - 2*hit/n)
    keys = ('role_hit', 'role_predicted', 'role_gold', 'role_f1', 'historical_role_hit',
            'historical_role_predicted', 'historical_role_gold', 'historical_role_precision',
            'historical_role_recall', 'historical_wrong_reference_rate', 'argument_oracle_coverage',
            'strict_complete_event_accuracy', 'factuality_accuracy', 'predicate_candidate_recall',
            'predicate_hit', 'predicate_predicted', 'predicate_gold', 'role_precision', 'role_recall')
    return dict(metrics={k: metrics[k] for k in keys}, diagnosis=base.diagnose(rows, views),
                delta_vs_aligned=totals, joint=joint, signature=base.signature(views), cpu=base.cpu(timing),
                per_family={k: c for k, c in groups.items() if any(c[i] for i in ('gained','lost','new_fp','removed_fp'))},
                leave_one_family_out=[round(f(loo), 6) for f in (min, max)],
                domains={k: v['role_f1'] for k, v in metrics['by_domain'].items()})


def study(rows, split):
    if split not in ('train', 'dev'):
        raise ValueError('train/dev only')
    outputs, decode = old.h.infer([r['turns'] for r in rows], split)
    fingerprint = base.digest(outputs)
    trials, times = defaultdict(list), defaultdict(list)
    for i, (row, out) in enumerate(zip(rows, outputs, strict=True)):
        turns = row['turns']
        start = process_time_ns()
        prior = aligned(turns, out)
        times['prior'].append(process_time_ns()-start)
        start = process_time_ns()
        edits = graph(turns, out, prior)
        times['graph'].append(process_time_ns()-start)
        order = ARMS[1:]
        offset = i % len(order)
        for arm in order[offset:]+order[:offset]:
            start = process_time_ns()
            trials[arm].append(project(turns, prior, edits, arm))
            times[arm].append(process_time_ns()-start)
    if base.digest(outputs) != fingerprint:
        raise ValueError('mutated decoder outputs')
    return dict(calls=len(rows), families=len({r['family'] for r in rows}), decode_cpu=decode,
                prior_cpu=base.cpu(times['prior']), graph_cpu=base.cpu(times['graph']),
                base=base.diagnose(rows, outputs), base_signature=base.signature(outputs),
                arms={k: report(rows, trials['aligned'], trials[k], times[k]) for k in ARMS[1:]})


def run():
    data = base.datasets()
    research64.check_partitions(data)
    results = {s: study(rows, s) for s, rows in zip(('train', 'dev'), data, strict=True)}
    if base.digest(data) != base.INPUTS:
        raise ValueError('train/dev mutation')
    return dict(results, inputs=base.INPUTS, script=sha256(Path(__file__).read_bytes()).hexdigest(),
                route=old.BASE, engine='s90-engine/1.14.0', python=platform.python_version(),
                generated=0, peak_kib=base.peak_rss_kib())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(run(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
