"""Paired, terminal-turn history evaluation. 'verify' needs no runtime or weights."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter_ns, process_time_ns

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'reports/s90-final/v3'
RESULT = FOLDER / 'PEER73-results.json'
CONTROL = FOLDER / 'PEER73-controls.json'
FROZEN = 'fe79c30c612481c5bb5787715c993cc811596a83d3344f943eb20bcf4fb5398f'
CONFIG = dict(mode='candidate', segment_consensus=True, state_subjects=True,
              subject_types=True, history_transfer='postposition',
              contrastive_negation=True, modality='scoped')
SLOTS = ('actor', 'theme')
ARMS = ('base', 'project', 'unbound')
VARIANTS = ('original', 'renamed', 'appended')


def check(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read():
    blob = CONTROL.read_bytes()
    check(sha256(blob).hexdigest() == FROZEN, 'control drift')
    return json.loads(blob)


def dialogue(row, variant):
    people, texts = row[2:4]
    names = 'XYZ' if variant == 'renamed' else 'ABC'
    pair = None if 'C' in people else frozenset(names[:2])
    turns = [dict(speaker=names['ABC'.index(p)], text=t) for p, t in zip(people, texts, strict=True)]
    if variant == 'appended':
        turns.append(dict(speaker='D', text='嗯。'))
    return turns, pair


def gold(row):
    lines, word, roles = row[3:]

    def locate(t, value):
        line = lines[t]
        check(bool(value) and line.count(value) == 1, 'ambiguous anchor')
        left = len(line.partition(value)[0].encode('utf-16-le')) // 2
        return (t, left, left + len(value.encode('utf-16-le')) // 2)

    p = locate(len(lines)-1, word) if word is not None else None
    check(all(p and k in SLOTS and 0 <= t < p[0] for k, (t, _) in roles.items()), 'gold mismatch')
    return p, {(p, k, locate(t, v)) for k, (t, v) in roles.items()}


def span(turns, x):
    check(len(x) == 3 and all(type(i) is int for i in x), 'span type')
    t, a, b = x
    check(0 <= t < len(turns), 'turn')
    raw = turns[t]['text'].encode('utf-16-le')
    check(0 <= a < b <= len(raw)//2, 'range')
    raw[2*a:2*b].decode('utf-16-le')
    return tuple(x)


def inspect(turns, view, base=None):
    """Return complete decisions, including roleless predicates, plus support."""
    from s90_integrated.schema import ROLES
    if base is not None:
        check(set(view) == {'events', 'triples', 'candidates', 'argument_candidates', 'diagnostics'},
              'projection fields')
        check(view['candidates'] == base['candidates'], 'changed candidates')
    candidates = {span(turns, c['predicate']) for c in view['candidates']}
    pool = set()
    widths = Counter()

    def link(p, a):
        role, x = a['role'], span(turns, a['span'])
        check(p in candidates and role in ROLES and x[0] <= p[0], 'invalid link')
        return p, role, x

    for a in view['argument_candidates']:
        k = link(span(turns, a['predicate']), a)
        widths[k[:2]] += 1
        check(k not in pool and widths[k[:2]] <= 4 and k[0][0]-k[2][0] <= 4, 'pool')
        pool.add(k)
    decisions, edges = {}, set()
    prior = {tuple(e['predicate']): e for e in base['events']} if base is not None else {}
    for e in view['events']:
        p = span(turns, e['predicate'])
        check(p in candidates and p not in decisions, 'predicate')
        arguments = sorted(link(p, a) for a in e['arguments'])
        check(len(set(arguments)) == len(arguments) and set(arguments) <= pool, 'unsupported role')
        decisions[p] = tuple(arguments)
        edges.update(arguments)
        if base is None:
            continue
        before = prior.pop(p, None)
        if before and before['memory_eligible']:
            check(before == e, 'eligible changed')
        changed = not before or arguments != sorted(link(p, a) for a in before['arguments'])
        if changed:
            check(e['memory_eligible'] is False and e['status'] == 'unknown' and
                  e['unresolved'] is True, 'unprotected edit')
        if before:
            check(all(before.get(k) == e.get(k) for k in
                      ('source', 'source_span', 'factuality', 'negated', 'quoted',
                       'hypothetical', 'memory_eligible')), 'attribution changed')
    check(not prior, 'removed predicates')
    check(Counter(edges) == Counter(link(span(turns, a['predicate']), a) for a in view['triples']),
          'triples mismatch')
    return decisions, candidates, pool


def observations(state, baseline, last):
    decisions, offered, pool = state
    original = baseline[0]
    selected = set().union(*decisions.values())

    def target(edges):
        return sorted(k for k in edges if k[0][0] == last and k[1] in SLOTS and k[2][0] < last)

    return dict(decisions=digest(sorted((p, a) for p, a in decisions.items() if p[0] <= last)),
                edits=sorted((p, original.get(p), a) for p, a in decisions.items()
                             if p[0] <= last and original.get(p) != a),
                candidates=sorted(p for p in offered if p[0] == last),
                predicates=sorted(p for p in decisions if p[0] == last),
                selected=target(selected), offered=target(pool))


def evaluate(row, obs):
    turns, _ = dialogue(row, 'original')
    last = len(turns)-1

    def read_spans(items):
        values = {span(turns, p) for p in items}
        check(len(values) == len(items) and all(p[0] == last for p in values), 'terminal predicate')
        return values

    candidates = read_spans(obs['candidates'])
    predicates = read_spans(obs['predicates'])
    check(predicates <= candidates, 'predicate support')

    def read_edges(items, allowed):
        edges = {(span(turns, p), k, span(turns, s)) for p, k, s in items}
        check(len(edges) == len(items) and all(p in allowed and s[0] < last and k in SLOTS
                                                for p, k, s in edges), 'terminal edge')
        return edges

    selected = read_edges(obs['selected'], predicates)
    offered = read_edges(obs['offered'], candidates)
    check(selected <= offered, 'unsupported selection')
    p, truth = gold(row)
    expected = {p} if p else set()
    counts = Counter(rows=1, gold=len(truth), predicted=len(selected), hit=len(selected & truth),
                     negative=int(not truth), negative_fp=int(not truth and bool(selected)),
                     predicate_gold=len(expected), predicate_predicted=len(predicates),
                     predicate_hit=len(predicates & expected), candidate_hit=len(candidates & expected),
                     candidate_predicted=len(candidates), oracle_hit=len(offered & truth),
                     no_candidate=0, rejected=0, no_argument=0, wrong_choice=0)
    for edge in truth - selected:
        bucket = ('no_candidate' if p not in candidates else 'rejected' if p not in predicates
                  else 'no_argument' if edge not in offered else 'wrong_choice')
        counts[bucket] += 1
    for k in SLOTS:
        for name, edges in [('gold', truth), ('predicted', selected), ('hit', truth & selected)]:
            counts[k+'_'+name] = sum(link[1] == k for link in edges)
    return counts, selected, truth


def stats(samples):
    summary = dict(calls=len(samples))
    for k in ('cpu', 'wall'):
        times = sorted(m[k] for m in samples)
        check(all(type(t) is int and t > 0 for t in times), 'timing')
        summary[k+'_ms'] = [round(times[ceil(p*len(times))-1]/1e6, 4) for p in (.50, .95, .99)]
        summary[k+'_per_sec'] = round(len(times)*1e9/sum(times), 2)
    return summary


def recount(rows, raw):
    check(len(rows) == len(raw) and {r[0] for r in rows} == set(raw), 'missing scene')
    groups, timing = defaultdict(Counter), defaultdict(list)
    changes = defaultdict(list)
    for row in rows:
        name, group = row[:2]
        trace = raw[name]
        check(set(trace) == set(VARIANTS), 'missing variant')
        for variant, record in trace.items():
            arms = set(ARMS if variant == 'original' else ARMS[:2])
            check(set(record) == arms, 'arms')
            for arm, obs in record.items():
                counts, found, truth = evaluate(row, obs)
                if arm != 'unbound' or 'C' not in row[2]:
                    timing[arm].append(obs['time'])
                if variant == 'original':
                    groups['all/'+arm].update(counts)
                    groups[group+'/'+arm].update(counts)
                    if arm == 'base':
                        continue
                    old = evaluate(row, record['base'])[1]
                    for kind, items in [('gain', (found-old) & truth), ('loss', (old-found) & truth),
                                        ('new_fp', found-old-truth), ('removed_fp', old-found-truth)]:
                        changes[arm+'/'+kind].extend([name] * len(items))
                    if obs['edits']:
                        changes[arm+'/edited'].append(name)
                else:
                    for key in ('decisions', 'edits'):
                        if obs[key] != trace['original'][arm][key]:
                            changes[variant+'/'+arm+'/'+key].append(name)
        if 'C' in row[2]:
            check(trace['original']['project'] == trace['original']['unbound'], 'group unbound')
    for c in groups.values():
        n, k, hit = c['gold'], c['predicted'], c['hit']
        c.update(precision=round(hit/k, 6) if k else 0, recall=round(hit/n, 6) if n else 0,
                 f1=round(2*hit/(n+k), 6) if n+k else 0)
    return dict(groups=dict(groups), changes=dict(changes),
                timing={a: stats(samples) for a, samples in timing.items()})


def timed(fn, *args, **kw):
    w, c = perf_counter_ns(), process_time_ns()
    result = fn(*args, **kw)
    return result, dict(cpu=process_time_ns()-c, wall=perf_counter_ns()-w)


def run_one(inputs, variant):
    from s90_lanes.integration.api import analyze_dialogue
    from s90_lanes.integration.peer73 import project
    turns, pair = inputs
    original = digest(turns)
    base, elapsed = timed(analyze_dialogue, turns, CONFIG.copy())
    diag = base['diagnostics']
    check(base['engine_version'] == 's90-engine/1.16.0' and diag['selected'] == 'candidate'
          and not (diag['errors'] or diag['input_mutations'] or diag['missing_modules']), 'route')
    check(original == digest(turns), 'input changed')
    fingerprint = digest(base)
    state = inspect(turns, base)
    last = len(turns)-1-int(variant == 'appended')
    result = dict(base=dict(observations(state, state, last), time=elapsed))
    for arm in ARMS[1:] if variant == 'original' else ARMS[1:2]:
        if arm == 'unbound' and pair is None:
            result[arm] = result['project']
            continue
        view, elapsed = timed(project, turns, base, dyad=pair if arm == 'project' else None)
        check(fingerprint == digest(base) and original == digest(turns), 'mutation')
        actual = inspect(turns, view, base)
        result[arm] = dict(observations(actual, state, last), time=elapsed)
    return result


def measure(rows):
    from threadpoolctl import threadpool_limits
    from s90_lanes.integration import peer73, api
    with threadpool_limits(limits=1):
        run_one(([dict(speaker='A', text='快下雪了。'), dict(speaker='B', text='出门小心。')],
                 frozenset('AB')), 'original')
        raw = {r[0]: {v: run_one(dialogue(r, v), v) for v in VARIANTS} for r in rows}
    files = [Path(__file__), Path(peer73.__file__), Path(api.__file__)]
    return dict(rows=raw, summary=recount(rows, raw), config=CONFIG, frozen=FROZEN,
                scripts={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                python=platform.python_version(), generated=0, digest=digest(raw),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def verify(rows, record):
    check(record['config'] == CONFIG and record['frozen'] == FROZEN, 'wrong settings')
    check(digest(record['rows']) == record['digest'], 'corrupt record')
    summary = recount(rows, record['rows'])
    check(digest(summary) == digest(record['summary']), 'changed summary')
    return summary


if __name__ == '__main__':
    scenes = read()
    if sys.argv[1:] == ['measure']:
        check(not RESULT.exists(), 'already archived')
        data = measure(scenes)
        blob = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
        verify(scenes, json.loads(blob))
        with RESULT.open('x', encoding='utf8') as f:
            f.write(blob+'\n')
    elif sys.argv[1:] != ['verify']:
        raise SystemExit('choose measure or verify')
    print(json.dumps(verify(scenes, json.loads(RESULT.read_bytes())), ensure_ascii=False, indent=2))
