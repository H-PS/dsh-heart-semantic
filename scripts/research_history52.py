"""Train/dev CPU experiment. Check already-selected history links without rescoring events."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from time import process_time_ns
from unittest.mock import patch

from scripts import history51_support as support
from scripts.history51_support import prior, old, joint, frame
from scripts.research_path14 import splits
from s90_lanes.argument import link
from s90_lanes.argument.spans import animate, predicate_kind
from s90_lanes.predicate.competition import vectors
from s90_lanes.ranking import probability, fit

ARMS = ('scores', 'geometry', 'shape', 'extra', 'forest', 'agree', 'unanimous')


def geometry(turns, candidates, pool):
    """Index local evidence only. No mention text, name, topic ID or speaker ID features."""
    raw = [turn['text'].encode('utf-16-le') for turn in turns]

    def read(span):
        t, left, right = span
        return raw[t][2 * left:2 * right].decode('utf-16-le')

    shape = {tuple(c['span']): v for c, v in zip(candidates, vectors(turns, candidates), strict=True)}
    active = Counter(c['span'][0] for c in candidates if 'fusion:alternative' not in c['evidence'])
    local, rivals = Counter(), defaultdict(list)
    for item in pool:
        p, role, s = old.key(item)
        if p[0] == s[0]:
            local[role, s] = max(local[role, s], item['confidence'])
        rivals[p, link._SLOTS[role]].append((s, role, item['confidence']))

    def describe(selected):
        for item in selected:
            p, role, s = old.key(item)
            i, j = s[0], p[0]
            if i == j:
                continue
            if not 0 < j - i <= link._WINDOW:
                raise ValueError('outside history window')
            others = [(span, score) for span, r, score in rivals[p, link._SLOTS[role]]
                      if (span, r) != (s, role)]
            score = dict(edge=item['confidence'], predicate=shape[p]['seed'], mention=local[role, s],
                         rival=max((v for _, v in others), default=0.),
                         local=max((v for span, v in others if span[0] == j), default=0.))
            kind = predicate_kind(read(p))
            geo = {'role:' + role: 1, 'kind:' + kind: 1, 'slot:' + kind + ':' + role: 1,
                   'paired': int(turns[i]['speaker'] == turns[j]['speaker']),
                   'distance': j - i, 'width': min(len(read(s)), 8), 'human': int(animate(read(s))),
                   'source_question': int(turns[i]['text'].endswith(('?', '？'))),
                   'target_question': int(turns[j]['text'].endswith(('?', '？'))),
                   'one_hop': int(prior.MARK in item['evidence']),
                   'source_events': min(active[i], 4), 'target_events': min(active[j], 4),
                   'initial': int(p[1] == 0), 'source_initial': int(s[1] == 0),
                   'personal': int(read(s) in link._PERSONAL), 'options': len(others),
                   'has_local': int(any(span[0] == j for span, _ in others))}
            for other in selected:
                if other is not item:
                    typ = 'history' if other['span'][0] < j else 'local'
                    geo[typ + ':' + other['role']] = 1
            yield (p, role, s), (score, score | geo, score | geo | shape[p])

    return describe


def replay(rows, strategy, allows=None):
    """In-process, serial research hook. Apply restrictions after the ordinary policy."""
    original = joint._dialogue_policy
    batches = []
    describe = None

    def trace(turns, candidates, arguments, context, **kwargs):
        nonlocal describe
        pool = strategy(turns, candidates, arguments, context, **kwargs)
        describe = geometry(turns, candidates, pool)
        batches.append({})
        return pool

    def policy(turns, predicate, selected, factual, revision):
        original(turns, predicate, selected, factual, revision)
        if revision:
            return
        rejected = set()
        for k, x in describe(selected):
            if k in batches[-1]:
                raise ValueError('duplicate history edge')
            batches[-1][k] = x
            if allows and not allows(x):
                rejected.add(k)
        if rejected:
            selected[:] = [a for a in selected if old.key(a) not in rejected]
            factual.update(unresolved=True, memory_eligible=False)

    with support.guarded(True), patch.object(joint, '_dialogue_policy', policy):
        results, cpu = old.run(rows, trace)
    if len(rows) != len(batches):
        raise ValueError('unpaired route')
    return results, cpu, batches


def samples(rows, outputs, trace):
    result = {}
    for row, batch in zip(rows, trace, strict=True):
        hits = old.gold(row)
        observed = {old.key(t) for t in outputs[row['id']]['triples']}
        if not batch.keys() <= observed:
            raise ValueError('trace includes unselected edges')
        result[row['id']] = [(x, int(edge in hits)) for edge, x in batch.items()]
    return result


def trees(features, labels, method):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    cls = dict(extra=ExtraTreesClassifier, forest=RandomForestClassifier)[method]
    enc = DictVectorizer(sparse=False)
    model = cls(n_estimators=100, random_state=90, n_jobs=1, min_samples_leaf=5).fit(
        enc.fit_transform(features), labels)
    # Compact numeric representation for fast, single-edge CPU inference.
    names = enc.get_feature_names_out()
    paths = []
    for tree in model.estimators_:
        t = tree.tree_
        paths.append([(str(names[f]), float(th), int(l), int(r)) if l >= 0 else (float(v[0, 1]),)
                      for f, th, l, r, v in zip(t.feature, t.threshold, t.children_left, t.children_right,
                                                t.value, strict=True)])
    for x, prob in zip(features, model.predict_proba(enc.transform(features)), strict=True):
        if abs(forest_score(paths, x) - prob[1]) > 1e-10:
            raise ValueError('tree export drift')
    return paths


def forest_score(paths, x):
    from ctypes import c_float
    total = 0.
    for tree in paths:
        i = 0
        while len(tree[i]) > 1:
            key, threshold, l, r = tree[i]
            i = l if c_float(x.get(key, 0.)).value <= threshold else r
        total += tree[i][0]
    return total / len(paths)


def train(rows, records):
    xs, ys = zip(*(example for row in rows for example in records[row['id']]))
    if set(ys) != {0, 1}:
        raise ValueError('need both link classes')
    models = {name: fit([x[i] for x in xs], ys, 1.) for i, name in enumerate(ARMS[:3])}
    models.update({name: trees([x[2] for x in xs], ys, name) for name in ARMS[3:5]})
    return models


def allow(models, method, x):
    if method in ARMS[:3]:
        return probability(models[method], x[ARMS.index(method)]) >= .5
    if method in ARMS[3:5]:
        return forest_score(models[method], x[2]) >= .5
    if method in ('agree', 'unanimous'):
        checks = ('shape', 'extra', 'forest') if method == 'agree' else ARMS[:5]
        return any(allow(models, name, x) for name in checks)
    raise ValueError('unknown method')


def validate(rows, records):
    """Five-family-fold sensitivity of the second pass only. Upstream models remain fixed."""
    counts = defaultdict(Counter)
    tested = set()
    for learn, held in splits(rows):
        models = train(learn, records)
        for row in held:
            key = row['id']
            if key in tested:
                raise ValueError('reused fold')
            tested.add(key)
            for x, y in records[key]:
                for name in ARMS:
                    keep = allow(models, name, x)
                    counts[name].update(gold=y, retained=keep, hit=y * keep, lost=y * (not keep),
                                        removed=(1-y) * (not keep))
    if tested != records.keys():
        raise ValueError('incomplete folds')
    return counts


def compare(rows, outputs, before):
    counts = Counter()
    for row in rows:
        after, prior_ = outputs[row['id']], before[row['id']]
        for field in ('candidates', 'argument_candidates'):
            if after[field] != prior_[field]:
                raise ValueError('pool changed')
        def events(o):
            return {tuple(e['predicate']): {k: v for k, v in e.items() if k not in
                    ('roles', 'arguments', 'status', 'unresolved')} for e in o['events']}
        if events(after) != events(prior_):
            raise ValueError('event or attribution changed')
        def links(o):
            return {old.key(t) for t in o['triples']}
        prev, now = links(prior_), links(after)
        removed = prev - now
        if not now <= prev or any(p[0] == s[0] for p, _, s in removed):
            raise ValueError('unexpected link change')
        truth = old.gold(row)
        for k in removed:
            counts['lost:' + k[1] if k in truth else 'removed:' + k[1]] += 1
        for e in after['events']:
            if any(k[0] == tuple(e['predicate']) for k in removed) and (
                    e['memory_eligible'] or not e['unresolved']):
                raise ValueError('removed link promoted event')
    summary = old.audit.recount(rows, outputs, before)
    scored = prior.score_all(rows, [outputs[row['id']] for row in rows])
    for key, value in {**summary['metrics'], **summary['counts']}.items():
        if key in scored and value != scored[key]:
            raise ValueError('frozen scorer disagreement: ' + key)
    detail = old.reference.breakdown(rows, outputs, before)
    return summary | dict(changes=counts, errors=detail['history_false_positives'],
                          risk=detail['risk'], signature=old.reference.signature(outputs.values()))


def inventory():
    paths = support.inventory()
    for name in ('scripts/research_history52.py', 'scripts/research_path14.py'):
        paths[name] = sha256((frame.ROOT / name).read_bytes()).hexdigest()
    return paths


def experiment():
    from sklearn import __version__ as version
    initial = inventory()
    _, train_rows, dev = prior.manifest()
    raw = support.SNAPSHOT.read_bytes()
    if sha256(raw).hexdigest() != support.SHA:
        raise ValueError('changed reference')
    source = json.loads(raw)
    start = process_time_ns()
    weights = prior.fit_slots(prior.fit_rows(train_rows)['active'], 'root')
    if old.audit.digest(weights) != source['weights']['active_root']:
        raise ValueError('slot drift')
    strategy = partial(prior.extend, weights=weights)
    training, _, trace = replay(train_rows, strategy)
    records = samples(train_rows, training, trace)
    models = train(train_rows, records)
    training_ms = (process_time_ns()-start)/1e6
    start = process_time_ns()
    folds = validate(train_rows, records)
    folds_ms = (process_time_ns()-start)/1e6
    raw_out, measured = old.run(dev, strategy)
    if old.reference.signature(raw_out.values()) != source['arms']['active_root']['signature']:
        raise ValueError('historical control drift')
    before, elapsed, trace = replay(dev, strategy)
    if any(before[k]['triples'] != raw_out[k]['triples'] for k in before):
        raise ValueError('guard changed edges')
    arms = dict(active_root=compare(dev, raw_out, raw_out) | measured,
                guard=compare(dev, before, before) | elapsed)
    for method in ARMS:
        after, cpu, current = replay(dev, strategy, partial(allow, models, method))
        if current != trace:
            raise ValueError('feature drift')
        arms[method] = compare(dev, after, before) | cpu
    if initial != inventory():
        raise ValueError('study inputs changed')
    return dict(files=initial, engine=before[dev[0]['id']]['engine_version'], train=old.audit.digest(train_rows),
                dev=old.audit.digest(dev), samples=Counter(y for batch in records.values() for _, y in batch),
                calls=len(train_rows) + len(dev) * len(arms), generated=0, arms=arms,
                peak_kib=old.peak_rss_kib(), training_cpu_ms=round(training_ms, 3), folds_cpu_ms=round(folds_ms, 3),
                sklearn=version, train_second_stage_folds=folds,
                weights={k: dict(sha256=old.audit.digest(v), bytes=len(json.dumps(v, sort_keys=True).encode()))
                         for k, v in models.items()})


if __name__ == '__main__':
    print(json.dumps(experiment(), sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2))
