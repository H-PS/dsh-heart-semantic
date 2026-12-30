"""Train/dev-only history support models. Scorer inputs, no consumer or write path."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from numbers import Real
from pathlib import Path
from time import process_time_ns

import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scripts import history61 as base
from scripts.research58 import infer, vectors
from s90_lanes.argument.spans import animate, predicate_kind
from s90_lanes.joint.aspect import is_adverbial

ARMS = ('base', 'union', 'logistic', 'forest', 'either', 'agree', 'prune', 'rescue')


def probability(value):
    return isinstance(value, Real) and not isinstance(value, bool) and 0 <= value <= 1


def check_pool(turns, out):
    """Also validate losing candidates. They supply both features and rescue frames."""
    base.check_decisions(turns, out)
    offered, links = set(), set()
    for c in out['candidates']:
        p = tuple(base.validate_span(c['predicate'], turns))
        if p in offered or not probability(c['confidence']):
            raise ValueError('invalid predicate proposal')
        offered.add(p)
    for a in out['argument_candidates']:
        p, role, s = base.key(a)
        base.validate_span(p, turns)
        base.validate_span(s, turns)
        if (p not in offered or role not in base.link._SLOTS or (p, role, s) in links
                or not 0 <= p[0] - s[0] <= base.link._WINDOW or not probability(a['confidence'])):
            raise ValueError('invalid argument proposal')
        links.add((p, role, s))
    if (any(tuple(e['predicate']) not in offered for e in out['events'])
            or not set(map(base.key, out['triples'])) <= links
            or any(not probability(a['confidence']) for e in out['events'] for a in e['arguments'])):
        raise ValueError('invalid selected frame')


def extract(turns, out):
    """Score all candidate frames against the same exported role pool, including rejected ones."""
    check_pool(turns, out)
    live = {tuple(e['predicate']): e for e in out['events']}
    pool, anchors = defaultdict(list), Counter()
    denied = {i for i, t in enumerate(turns) if base.blocked(t['text'])}
    denied.update(p[0] for p, event in live.items() if base.veto(event))
    for a in out['argument_candidates']:
        p, role, s = base.key(a)
        pool[p].append(a)
        if p[0] == s[0]:
            anchors[s] = max(anchors[s], a['confidence'])
    candidates = [dict(span=c['predicate'], score=c['confidence'], kind=c['kind'], evidence=c['evidence'])
                  for c in out['candidates']]
    rows = {}
    for c, shape in zip(out['candidates'], vectors(turns, candidates), strict=True):
        p = tuple(c['predicate'])
        if not p[0]:
            continue
        active = p in live
        if active:
            chosen = live[p]['arguments']
        else:
            chosen, _, _ = base.link.select_links(c, pool[p])
        past = [a for a in chosen if a['span'][0] < p[0]]
        if not past:
            continue
        protected = (active and (base.veto(live[p]) or live[p]['memory_eligible'])
                     or any(i in denied for i in range(min(a['span'][0] for a in past), p[0]+1))
                     or not active and (any(base.overlap(p, q) for q in live)
                                        or is_adverbial(turns, p)))
        if p in rows:
            raise ValueError('duplicate frame')
        x = dict(shape, local=len(chosen)-len(past), history=len(past),
                 best=max(a['confidence'] for a in past),
                 peers=sum(q != p and q[0] == p[0] for q in live))
        x['kind:' + predicate_kind(base.surface(turns, p))] = 1
        edges = set()
        for a in past:
            s, r = tuple(a['span']), a['role']
            if not 0 < p[0] - s[0] <= base.link._WINDOW:
                raise ValueError('history horizon exceeded')
            edges.add((p, r, s))
            rival = max((b['confidence'] for b in pool[p] if b['role'] == r and tuple(b['span']) != s),
                        default=0.)
            x.update({r + '_score': a['confidence'], r + '_margin': a['confidence'] - rival,
                      r + '_distance': p[0] - s[0], r + '_anchor': anchors[s],
                      r + '_human': int(animate(base.surface(turns, s))),
                      r + '_same': int(turns[s[0]]['speaker'] == turns[p[0]]['speaker'])})
        rows[p] = dict(edges=edges, x=x, active=active, protected=bool(protected), chosen=chosen)
    return rows


def fit(rows, scenes):
    samples, y = [], []
    for row, scene in zip(rows, scenes, strict=True):
        truth = base.gold(row)
        for f in scene.values():
            samples.append(f['x'])
            y.append(int(bool(truth & f['edges'])))
    enc = DictVectorizer(sparse=False)
    data = enc.fit_transform(samples)
    linear = LogisticRegression(max_iter=500, class_weight='balanced').fit(data, y)
    forest = ExtraTreesClassifier(n_estimators=64, n_jobs=1, random_state=62).fit(data, y)
    return (enc, linear, forest), dict(rows=len(y), positive=sum(y), features=data.shape[1],
                                       supervision=base.digest([samples, y]))


def scores(models, scene):
    if not scene:
        return {}
    enc, linear, forest = models
    matrix = enc.transform([f['x'] for f in scene.values()])
    votes = zip(linear.predict_proba(matrix)[:, 1], forest.predict_proba(matrix)[:, 1], strict=True)
    return dict(zip(scene, votes, strict=True))


def project(out, scene, votes, arm):
    """Hold all baseline predicates fixed. Mark revised frames and tentative recoveries unknown."""
    if arm not in ARMS or set(scene) != set(votes):
        raise ValueError('invalid projection')
    live = {tuple(e['predicate']): e for e in out['events']}
    extras = defaultdict(list)
    for p, f in scene.items():
        a, b = votes[p]
        if not (probability(a) and probability(b)):
            raise ValueError('invalid votes')
        if arm == 'base' or f['protected']:
            continue
        score = {'union': 1., 'logistic': a, 'forest': b, 'either': max(a,b),
                 'agree': min(a,b), 'prune': max(a,b), 'rescue': min(a,b)}[arm]
        if not f['active']:
            if arm != 'prune' and score > .5:
                extras[p[0]].append((score, f['x']['seed'], p))
        elif score < .5 and arm not in ('union', 'rescue'):
            args = [a for a in f['chosen'] if a['span'][0] == p[0]]
            live[p] = dict(live[p], arguments=args, status='unknown', factuality='unknown',
                           unresolved=True, memory_eligible=False)
    for group in extras.values():
        _, _, p = max(group)
        live[p] = dict(predicate=list(p), arguments=scene[p]['chosen'], source='unknown',
                       status='unknown', unresolved=True, memory_eligible=False, factuality='unknown')
    events = list(live.values())
    triples = [dict(predicate=e['predicate'], span=a['span'], role=a['role'])
               for e in events for a in e['arguments']]
    return dict(events=events, triples=triples, candidates=out['candidates'],
                argument_candidates=out['argument_candidates'])


def summarize(rows, original, outputs):
    metrics = base.score_all(rows, outputs)
    groups = defaultdict(Counter)
    for row, old, out in zip(rows, original, outputs, strict=True):
        base.check_decisions(row['turns'], out)
        truth = base.gold(row)
        was, now = [set(map(base.key, o['triples'])) for o in (old, out)]
        if not now <= set(map(base.key, old['argument_candidates'])):
            raise ValueError('unoffered argument')
        if any(e['memory_eligible'] and e not in old['events'] for e in out['events']):
            raise ValueError('write expansion')
        g = groups[row['family']]
        adds, drops = base.history(now-was), base.history(was-now)
        g.update(added=len(adds), gained=len(adds & truth), removed=len(drops), lost=len(drops & truth),
                 local_added=len((now-was) - adds), local_gained=len((now-was-adds) & truth),
                 local_removed=len((was-now) - drops), local_lost=len((was-now-drops) & truth),
                 before=len(was & truth), after=len(now & truth), size=len(was)+len(truth),
                 new_size=len(now)+len(truth))
    counts = sum(groups.values(), Counter())
    def gain(g):
        return 2*g['after']/max(1, g['new_size']) - 2*g['before']/max(1, g['size'])
    changes = [gain(counts - g) for g in groups.values()]
    names = ('role_hit', 'role_predicted', 'role_gold',
             'historical_role_hit', 'historical_role_predicted', 'historical_role_gold',
             'historical_role_recall', 'historical_role_precision', 'historical_role_f1', 'role_f1',
             'predicate_f1', 'strict_complete_event_accuracy', 'factuality_accuracy', 'matched_status_accuracy')
    return dict(metrics={k: metrics[k] for k in names}, delta=counts, signature=base.signature(outputs),
                families_improved=sum(gain(g)>0 for g in groups.values()),
                families_worse=sum(gain(g)<0 for g in groups.values()),
                leave_one_out=[round(fn(changes),6) for fn in (min,max)],
                domains={k: v['role_f1'] for k,v in metrics['by_domain'].items()})


def experiment():
    data = base.datasets()
    if base.digest(data) != base.INPUTS:
        raise ValueError('partition drift')
    report = {}
    for split, rows in zip(('train','dev'),data,strict=True):
        outputs, decode = infer([r['turns'] for r in rows],split)
        scenes, timing = [], []
        for row, out in zip(rows,outputs,strict=True):
            start = process_time_ns()
            scenes.append(extract(row['turns'],out))
            timing.append(process_time_ns()-start)
        if split == 'train':
            start = process_time_ns()
            models, inventory = fit(rows,scenes)
            inventory['fit_ms'] = round((process_time_ns()-start)/1e6,3)
        results, times, bounds = defaultdict(list), defaultdict(list), Counter()
        for i,(row,out,scene) in enumerate(zip(rows,outputs,scenes,strict=True)):
            start = process_time_ns()
            votes = scores(models,scene)
            timing[i] += process_time_ns()-start
            offset = i % len(ARMS)
            for arm in ARMS[offset:]+ARMS[:offset]:
                start = process_time_ns()
                results[arm].append(project(out,scene,votes,arm))
                times[arm].append(process_time_ns()-start)
            truth = base.gold(row)
            for f in scene.values():
                if not f['active']:
                    hits = len(f['edges'] & truth)
                    bounds.update(rejected=len(f['edges']), recoverable=hits, allowed=hits*(not f['protected']),
                                  opportunities=len(f['edges'])*(not f['protected']))
        if base.signature(results['base']) != base.SIGNATURE[split]:
            raise ValueError('baseline projection drift')
        report[split] = dict(decode=decode, shared_inference=base.cpu(timing), bounds=bounds, calls=len(rows),
                             arms={a: summarize(rows,outputs,results[a]) | dict(project_cpu=base.cpu(times[a]))
                                   for a in ARMS})
    if base.digest(data) != base.INPUTS:
        raise ValueError('inputs changed')
    return dict(report, script=sha256(Path(__file__).read_bytes()).hexdigest(), generated=0,
                inputs=base.INPUTS, training=inventory, sklearn=sklearn.__version__, peak_kib=base.peak_rss_kib())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(experiment(), sort_keys=True, indent=2, allow_nan=False))
