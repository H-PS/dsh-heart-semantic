"""One decision per occupied history slot. No new events, consumers or writes."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns

import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scripts import history62 as h
from scripts.history62 import base
from s90_lanes.argument import link, subject_type, transfer57
from s90_lanes.argument.spans import animate, predicate_kind
from s90_integrated.schema import utf16_offsets

FEATURES = ('slot', 'shape', 'context', 'both')
ARMS = ('base', *FEATURES, 'unanimous', 'stable', 'mixed', 'swap', 'joint')


def available(turns, out):
    """Limit competition to past choices. Never disturb an anchored location/object pair."""
    frames = h.extract(turns, out)
    active, sources, pool = defaultdict(list), defaultdict(set), defaultdict(list)
    for e in out['events']:
        p = tuple(e['predicate'])
        active[p[0]].append(e)
        if not base.veto(e):
            for a in e['arguments']:
                if a['span'][0] == p[0]:
                    sources[tuple(a['span'])].add(a['role'])
    for a in out['argument_candidates']:
        p, role, s = base.key(a)
        pool[p].append(a)
    offsets = {}
    groups = []
    for p, f in frames.items():
        if not f['active'] or f['protected']:
            continue
        t = p[0]
        if any(transfer57._LOCATION in a['evidence'] and base.key(a) in f['edges'] for a in pool[p]):
            continue
        if t not in offsets:
            offsets[t] = utf16_offsets(turns[t]['text'])
        word, left, right = subject_type.window(turns[t]['text'], offsets[t], *p[1:])
        kind = predicate_kind(word)
        context = {k: v for k, v in subject_type.features(word, left, right).items() if ':' not in k}
        context['interior'] = int(any(base.overlap(p, a['span']) for e in active[t] for a in e['arguments']))
        context['parallel'] = int(len(active[t]) > 1)
        context['bare'] = int(not left and not right)
        context['modification'] = int(word != base.stem(word))
        context['class:' + kind] = 1
        context['width'] = min(len(word), 4)
        context['has_local'] = int(f['x']['local'] > 0)
        shape = {k: v for k, v in f['x'].items() if ':' in k or k in ('seed','cue','query','suffix','repeat')}
        for edge in sorted(f['edges']):
            _, role, origin = edge
            # A replacement must stay inside the same role and source turn.
            choices = {}
            for item in pool[p]:
                key = base.key(item)
                _, r, s = key
                if r != role or s[0] != origin[0]:
                    continue
                if key != edge and (r != 'theme' or animate(base.surface(turns, s))
                        or base.surface(turns, s) in base.state.ALL_PRONOUNS
                        or any(a['role'] != role and base.overlap(a['span'], s) for a in f['chosen'])):
                    continue
                support = sources[s]
                priors = [a['confidence'] for a in pool[p] if link._SLOTS[a['role']] == link._SLOTS[r]
                          and base.key(a) != key]
                slot = {'bias': 1, 'role:' + r: 1, 'score': item['confidence'],
                        'margin': item['confidence'] - max(priors, default=0.),
                        'speaker': int(turns[t]['speaker'] == turns[s[0]]['speaker']),
                        'distance': t-s[0], 'animate': int(animate(base.surface(turns, s))),
                        'personal': int(base.surface(turns, s) in base.state.ALL_PRONOUNS),
                        'support': int(bool(support)), 'match': int(r in support),
                        'multiple': int(len(f['edges']) > 1),
                        'linked': int(transfer57._SLOT in item['evidence']),
                        'boundary': int('link:boundary' in item['evidence'])}
                loc = dict(context)
                loc.update(('role_' + r + '_' + k, v) for k,v in context.items())
                choices[key] = (slot, shape, loc)
            if edge not in choices:
                raise ValueError('lost original choice')
            groups.append((edge, choices))
    return groups


def vector(parts, arm):
    slot, shape, context = parts
    if arm not in FEATURES:
        raise ValueError('unknown features')
    return slot | (shape if arm in ('shape','both') else {}) | (context if arm in ('context','both') else {})


def training(rows, scenes, arm):
    """Compare the gold slot (or a zero vector for no link) with every rival."""
    x, y, w, families = [], [], [], []
    for row, scene in zip(rows, scenes, strict=True):
        truth = base.gold(row)
        for edge, choices in scene:
            wins = truth.intersection(choices)
            if len(wins) > 1:
                raise ValueError('ambiguous label')
            winner = next(iter(wins), None)
            options = {None: {}, **{key: vector(value, arm) for key,value in choices.items()}}
            best = options[winner]
            for key, other in options.items():
                if key == winner:
                    continue
                diff = {k: best.get(k,0)-other.get(k,0) for k in sorted(best.keys() | other.keys())}
                x.extend((diff, {k:-v for k,v in diff.items()}))
                y.extend((1,0))
                families.extend([row['family']]*2)
                w.extend([.5/len(choices)]*2)
    return x,y,w,families


def learn(rows, scenes):
    models, summary = {}, {}
    for arm in FEATURES:
        x,y,w,families = training(rows,scenes,arm)
        enc = DictVectorizer(sparse=False)
        X = enc.fit_transform(x)
        def solve(indices):
            estimator = LogisticRegression(max_iter=500, fit_intercept=False)
            estimator.fit(X[indices], [y[i] for i in indices], sample_weight=[w[i] for i in indices])
            if estimator.n_iter_[0] >= estimator.max_iter:
                raise ValueError('fit failed')
            return {k: round(float(v), 9) for k,v in zip(enc.feature_names_, estimator.coef_[0], strict=True)}
        models[arm] = solve(list(range(len(y))))
        summary[arm] = dict(pairs=len(y)//2, families=len(set(families)), features=len(enc.feature_names_),
                            supervision=base.digest([x,y,w,families]))
        if arm == 'both':
            for i,(train,test) in enumerate(GroupKFold(n_splits=5).split(X,y,families)):
                if {families[j] for j in train} & {families[j] for j in test}:
                    raise ValueError('training family leak')
                models['fold'+str(i)] = solve(train)
    return models,summary


def decisions(scene, models, arm, changes):
    """A null win may remove an edge, never the predicate or another occupied role."""
    if arm not in ARMS:
        raise ValueError('unknown policy')
    if arm == 'base':
        return {}
    result = {}
    for edge, options in scene:
        p,r,s = edge
        if arm in ('swap','joint') and p in changes and r == 'theme':
            if (p,r,changes[p]) in options:
                result[edge] = changes[p]
                continue
        if arm == 'swap' or (arm == 'mixed' and not options[edge][0]['multiple']):
            continue
        if arm in FEATURES:
            names = [arm]
        elif arm == 'stable':
            names = [k for k in models if k.startswith('fold')] + ['both']
        else:
            names = FEATURES
        # Avoid replacement by a new, weak option. Drop only if NULL dominates the whole slot.
        if all(sum(models[name].get(k,0.)*v for k,v in vector(item, name if name in FEATURES else 'both').items()) < 0.
               for name in names for item in options.values()):
            result[edge] = None
    return result


def project(out, changes):
    events, triples = [], []
    pool = {base.key(a) for a in out['argument_candidates']}
    consumed = set()
    for e in out['events']:
        p = tuple(e['predicate'])
        args, edited = [], False
        for a in e['arguments']:
            r, s = a['role'], tuple(a['span'])
            key = p, r, s
            if key in changes:
                if p[0] <= s[0] or base.veto(e) or e['memory_eligible']:
                    raise ValueError('protected change')
                consumed.add(key)
                edited = True
                new = changes[key]
                if new is None:
                    continue
                if (r != 'theme' or new == s or new[0] != s[0] or (p, r, new) not in pool
                        or any(b['role'] != r and base.overlap(new, b['span']) for b in e['arguments'])):
                    raise ValueError('invalid replacement')
                s = new
            args.append(dict(role=r,span=list(s)))
            triples.append(dict(predicate=list(p),role=r,span=list(s)))
        if edited:
            # Keep independently decoded cue factuality. The changed role assignment stays unresolved.
            e = dict(e, arguments=args, status='unknown', unresolved=True, memory_eligible=False)
            e.pop('roles',None)
        events.append(e)
    if consumed != changes.keys():
        raise ValueError('unused edit')
    return dict(events=events, triples=triples, candidates=out['candidates'],
                argument_candidates=out['argument_candidates'])


def study(data, outputs):
    if {r['family'] for r in data[0]} & {r['family'] for r in data[1]}:
        raise ValueError('train/dev family leak')
    results = {}
    for split,rows,original in zip(('train','dev'), data, outputs, strict=True):
        if base.signature(original) != base.SIGNATURE[split]:
            raise ValueError('engine changed')
        scenes, agreements, timings = [], [], []
        for row,out in zip(rows,original,strict=True):
            start = process_time_ns()
            scenes.append(available(row['turns'],out))
            agreements.append(base.proposed(row['turns'],out,'guard'))
            timings.append(process_time_ns()-start)
        if split == 'train':
            start = process_time_ns()
            models, summary = learn(rows,scenes)
            fit_ms = round((process_time_ns()-start)/1e6,3)
        trials, cpu = defaultdict(list), defaultdict(list)
        for i,(out,scene,agreement) in enumerate(zip(original,scenes,agreements,strict=True)):
            n=i%len(ARMS)
            for arm in ARMS[n:]+ARMS[:n]:
                start=process_time_ns()
                edits=decisions(scene,models,arm,agreement)
                trials[arm].append(project(out,edits))
                cpu[arm].append(process_time_ns()-start)
        results[split] = dict(calls=len(rows), slots=sum(map(len,scenes)), shared_cpu=base.cpu(timings),
            arms={k:h.summarize(rows,original,trials[k]) | dict(projection_cpu=base.cpu(cpu[k])) for k in ARMS})
    return dict(results,training=summary, fit_ms=fit_ms, model=base.digest(models), generated=0,
                sklearn=sklearn.__version__,
                peak_kib=base.peak_rss_kib(), script=sha256(Path(__file__).read_bytes()).hexdigest())


def run():
    data=base.datasets()
    if base.digest(data) != base.INPUTS:
        raise ValueError('wrong data')
    outputs,times=zip(*(h.infer([r['turns'] for r in rows],split)
                      for rows,split in zip(data,('train','dev'),strict=True)),strict=True)
    results=study(data,outputs)
    if base.digest(data) != base.INPUTS:
        raise ValueError('input changed')
    return dict(results,inputs=base.INPUTS, decode=dict(zip(('train','dev'),times)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(run(),indent=2,sort_keys=True,allow_nan=False))
