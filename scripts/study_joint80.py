"""Train/dev experiment on typed competition for predicate and argument boundaries.

No consumer views, side effects, model downloads or runtime patches. All policies
decide before the standard four-stage decoder. Only the training labels provide
span types. A second prediction pass is unnecessary.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from math import isclose
from pathlib import Path
from platform import python_version
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scripts import tag76 as tag
from scripts.audit_modal66 import digest
from scripts.study_tag76 import comparison, missed
from s90_integrated.schema import ROLES, validate_span, validate_turns
from s90_lanes.eval import api as scoring
from s90_lanes.eval.dataset import read_rows


OVERLAP = tag.competition._overlap
REFERENCE = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3/TAG76-dev.json'
HEADS = ('binary', 'typed', 'binary_probe', 'typed_probe', 'shape_probe')
POLICIES = ('fill', 'swap', 'veto', 'keep', 'joint')
ARMS = ('base', 'pos_guard', 'pos_keep', 'binary_keep', 'binary_probe_keep',
        'typed_keep', 'typed_joint', 'shape_probe_joint',
        *('typed_probe_' + mode for mode in POLICIES),
        'binary_probe_fill', 'binary_probe_swap', 'binary_guard',
        'binary_probe_guard', 'typed_probe_guard')


def labels(row, pool):
    """Partition the train spans. Only same-turn gold can create a role label."""
    predicates = {tuple(e['predicate']) for e in row['gold']['events']}
    roles = {tuple(a) for e in row['gold']['events'] for a in e['roles'].values()
             if a[0] == e['predicate'][0]}
    for c in pool:
        p = tuple(c['span'])
        if p in predicates:
            yield 'event'
        elif any(OVERLAP(p, q) for q in predicates):
            yield 'boundary'
        elif any(p[0] == t and left <= p[1] and p[2] <= right for t, left, right in roles):
            yield 'role'
        else:
            yield 'other'


def local_roles(turns, pool):
    """Provisional role evidence with *every* predicate cut disabled.

    Otherwise a false predicate can split a noun and destroy its own negative
    evidence. Keep evidence from an overlapping rival separate from other
    frames, which could coexist with the queried predicate.
    """
    if not pool:
        return {}
    neutral = [dict(c, evidence=[tag.ALT]) for c in pool]
    roles = tag.predict_arguments(turns, neutral, mode='selected', history_window=0)
    spans = {tuple(validate_span(c['span'], turns)) for c in pool}
    by_turn = defaultdict(list)
    for role in roles:
        owner = tuple(validate_span(role['predicate'], turns))
        s = tuple(validate_span(role['span'], turns))
        if owner not in spans or owner[0] != s[0]:
            raise ValueError('nonlocal or missing probe owner')
        weight = role['confidence']
        if (role['role'] not in ROLES or type(weight) not in (int, float)
                or not 0 <= weight <= 1):
            raise ValueError('invalid local role')
        by_turn[s[0]].append((owner, role['role'], s, weight))
    return dict(by_turn)


def probes(turns, pool, local=None):
    by_turn = local_roles(turns, pool) if local is None else local
    for c in pool:
        p = tuple(c['span'])
        values = Counter()
        for owner, label, s, weight in by_turn.get(p[0], ()):
            if owner == p:
                side = 'left' if s[2] <= p[1] else 'right'
                values['own:' + label] = weight
                values['own:' + side] += weight
            elif OVERLAP(p, s):
                relation = 'rival' if OVERLAP(owner, p) else 'peer'
                if p == s:
                    size = 'equal'
                elif s[1] <= p[1] and p[2] <= s[2]:
                    size = 'inside'
                else:
                    size = 'partial'
                for key in (relation, relation + ':' + size, relation + ':' + label):
                    values[key] = max(values[key], weight)
        yield values


def features(turns, pool, head, local=None):
    if head not in HEADS:
        raise ValueError('unknown head')
    mode = 'shape' if head == 'shape_probe' else 'pos'
    items = list(tag.describe(turns, pool, mode))
    if head.endswith('_probe'):
        for v, extra in zip(items, probes(turns, pool, local), strict=True):
            v.update(extra)
    return items


def train(rows, head):
    train_x, train_y = [], []
    for row in rows:
        pool = tag.predicates.predict_candidates(row['turns'])
        train_x.extend(features(row['turns'], pool, head))
        train_y.extend(labels(row, pool))
    if head.startswith('binary'):
        train_y = [y if y == 'event' else 'other' for y in train_y]
    vec = DictVectorizer()
    matrix = vec.fit_transform(train_x)
    costs = {y: (2. if y == 'event' else 1.) for y in sorted(set(train_y))}
    model = LogisticRegression(solver='lbfgs', class_weight=costs, max_iter=500, C=.35)
    model.fit(matrix, train_y)
    if max(model.n_iter_) >= 500:
        raise RuntimeError('training did not converge')
    state = dict(features=vec.get_feature_names_out().tolist(), classes=model.classes_.tolist(),
                 weight=model.coef_.tolist(), intercept=model.intercept_.tolist())
    return (vec, model), dict(labels=Counter(train_y), bytes=len(json.dumps(
        state, separators=(',', ':')).encode()), sha256=digest(state), dimensions=matrix.shape[1],
        iterations=int(max(model.n_iter_)))


def posterior(turns, pool, head, fitted, local=None):
    if not pool:
        return []
    vec, model = fitted
    scores = model.predict_proba(vec.transform(features(turns, pool, head, local)))
    return [dict(zip(model.classes_.tolist(), values.tolist(), strict=True)) for values in scores]


def choose(prior, distributions, mode, counts, *, local=None):
    """Resolve replacements and additions simultaneously on the unchanged pool."""
    if mode not in (*POLICIES, 'guard'):
        raise ValueError('unknown decision policy')
    if mode == 'guard' and local is None:
        raise ValueError('missing local roles')
    active = {tuple(c['span']) for c in prior if tag.ALT not in c['evidence']}
    values, vetoes = [], set()
    for item, dist in zip(prior, distributions, strict=True):
        p = tuple(item['span'])
        if (set(dist) not in ({'event', 'other'}, {'event', 'other', 'role', 'boundary'}) or
                not all(type(x) in (int, float) and 0 <= x <= 1 for x in dist.values()) or
                not isclose(sum(dist.values()), 1.)):
            raise ValueError('invalid posterior')
        if mode in ('joint', 'veto') and dist.get('role', 0.) > .5 and p in active:
            vetoes.add(p)
        score = 0. if mode == 'veto' else dist['event']
        # Reserve only the roles of compatible, already active events. A
        # competing boundary's own arguments must not forbid its replacement.
        if (mode == 'guard' and score > .5 and p not in active
                and any(owner in active and not OVERLAP(p, owner) and OVERLAP(p, span)
                        for owner, _, span, _ in local.get(p[0], ()))):
            counts['blocked'] += 1
            score = 0.
        values.append(score)
    policy = {'fill': 'pos_fill', 'swap': 'pos_swap'}.get(mode)
    model = tag._select(prior, values, anchors=active, policy=policy)
    winners = model | {p for p in active - vetoes if not any(OVERLAP(p, q) for q in model)}
    changes = active ^ winners
    counts.update(added=len(winners - active), removed=len(active - winners),
                  vetoed=len(vetoes), veto_only=sum(not any(OVERLAP(p, q) for q in model) for p in vetoes))
    output = []
    for item, score in zip(prior, values, strict=True):
        p = tuple(item['span'])
        if p not in changes:
            output.append(item)
            continue
        cues = [('joint80:prior-vote' if c in (tag.consensus.ADD, tag.consensus.DROP) else c)
                for c in item['evidence'] if c != tag.ALT]
        if p not in winners:
            cues.extend([tag.ALT, 'joint80:role' if p in vetoes else 'joint80:boundary'])
            score = min(.45, item['score'])
        else:
            cues.append('joint80:event')
        output.append(dict(item, score=round(score, 6), evidence=cues))
    return output


def propose(turns, models, arm, counts):
    head, mode = arm.rsplit('_', 1)
    votes = tag.consensus.load_models()
    pool, ranked = tag.predicates._ranked_pool(turns, segment_model=votes[0])
    prior = tag.consensus.vote(turns, pool, ranked, votes)
    local = local_roles(turns, pool) if head.endswith('_probe') or mode == 'guard' else None
    counts['local_probes'] += int(bool(pool) and local is not None)
    scores = posterior(turns, pool, head, models[head], local)
    return choose(prior, scores, mode, counts, local=local)


def infer(turns, models, arm, counts):
    if arm not in ARMS:
        raise ValueError('unknown study arm')
    if arm in tag.ARMS:
        return tag.infer(turns, models.get(tag.head(arm)), arm, counts=counts)
    clean = validate_turns(turns)
    pool = propose(clean, models, arm, counts)
    args = tag.predict_arguments(clean, pool)
    context = tag.resolve(clean, tag.api._seed_events(pool, args))
    if 'segments' not in context:
        raise RuntimeError('missing cross-turn state')
    options = {k: v for k, v in tag.peer73._CONFIG.items() if k not in ('mode', 'segment_consensus')}
    out = tag.joint.decode(clean, pool, args, context_info=context, rank_links=True, **options)
    out = tag.api._result(out, clean)
    return {key: out[key] for key in ('events', 'triples', 'candidates', 'argument_candidates')}


def history(rows, predictions):
    stats = Counter()
    groups = defaultdict(Counter)
    for row, pred in zip(rows, predictions, strict=True):
        g = {tuple(e['predicate']): e['roles'] for e in row['gold']['events']}
        active = {tuple(e['predicate']) for e in pred['events']}
        gold = {(tuple(e['predicate']), label, tuple(s)) for e in row['gold']['events']
                for label, s in e['roles'].items() if s[0] < e['predicate'][0]}

        def edges(name):
            if any(a['span'][0] > a['predicate'][0] for a in pred[name]):
                raise ValueError('future role')
            return {(tuple(a['predicate']), a['role'], tuple(a['span'])) for a in pred[name]
                    if a['span'][0] < a['predicate'][0]}

        pool, chosen = edges('argument_candidates'), edges('triples')
        if not chosen <= pool or not {p for p, _, _ in chosen} <= active:
            raise ValueError('unwitnessed history')
        summary = Counter(gold=len(gold), predicted=len(chosen), hit=len(gold & chosen),
                          pool=len(gold & pool), reachable=sum(p in active for p, _, _ in gold & pool))
        for p, label, _ in chosen - gold:
            if p in g:
                if label not in g[p]:
                    summary['wrong_role'] += 1
                elif g[p][label][0] == p[0]:
                    summary['should_be_local'] += 1
                else:
                    summary['wrong_span'] += 1
            elif any(OVERLAP(p, q) for q in g):
                summary['wrong_boundary'] += 1
            else:
                summary['spurious_predicate'] += 1
        stats.update(summary)
        groups[row['family']].update(summary)
    return dict(total=stats, groups=groups)


def prefix_audit(dialogues, models):
    """Separate global candidate eviction from the experiment's local decisions."""
    stats = Counter()
    for turns in dialogues:
        full = tag.predicates.predict_candidates(turns)
        selected = propose(turns, models, 'binary_probe_guard', Counter())
        for cut in range(1, len(turns)):
            prefix = turns[:cut]
            raw = tag.predicates.predict_candidates(prefix)
            old = [c for c in full if c['span'][0] < cut]
            # Freeze the raw pool before varying the suffix to avoid conflating
            # the upstream transcript-wide budget with probe leakage.
            if list(probes(prefix, raw)) != list(probes(turns, raw)):
                raise RuntimeError('future turn changed local evidence')
            live = propose(prefix, models, 'binary_probe_guard', Counter())
            changed = live != [c for c in selected if c['span'][0] < cut]
            stats.update(cuts=1, pool_changed=int(old != raw), selection_changed=int(changed),
                         changed_with_fixed_pool=int(changed and old == raw))
    if stats['changed_with_fixed_pool']:
        raise RuntimeError('unexpected prefix drift')
    return stats


def study():
    from scripts.research64 import check_partitions
    train_rows, dev = read_rows('train'), read_rows('dev')
    check_partitions((train_rows, dev))
    saved = json.loads(REFERENCE.read_bytes())
    inputs = dict(train=digest(train_rows), dev=digest(dev))
    if inputs != saved['inputs']:
        raise RuntimeError('unexpected partition')
    models, training = {}, {}
    for head in ('pos_pair', *HEADS):
        start = process_time_ns()
        if head == 'pos_pair':
            models[head] = tag.train_model(train_rows, head)
            training[head] = dict(sha256=digest(models[head]))
        else:
            models[head], training[head] = train(train_rows, head)
        training[head]['cpu_ms'] = round((process_time_ns() - start) / 1e6, 3)
    if training['pos_pair']['sha256'] != saved['training']['pos_pair']['sha256']:
        raise RuntimeError('unexpected reference model')
    outputs = {arm: [] for arm in ARMS}
    costs = {arm: [] for arm in ARMS}
    counts = {arm: Counter() for arm in ARMS}
    for i, row in enumerate(dev):
        cursor = i % len(ARMS)
        for arm in ARMS[cursor:] + ARMS[:cursor]:
            cpu, wall = process_time_ns(), perf_counter_ns()
            result = infer(row['turns'], models, arm, counts[arm])
            costs[arm].append((process_time_ns() - cpu, perf_counter_ns() - wall, 1))
            outputs[arm].append(result)
    if inputs != dict(train=digest(train_rows), dev=digest(dev)):
        raise RuntimeError('input mutation')
    reports = comparison(dev, outputs, costs, counts)
    for arm, report in reports.items():
        if arm in saved['results'] and report['predictions'] != saved['results'][arm]['predictions']:
            raise RuntimeError('reference mismatch')
        report['missed_predicates'] = missed(dev, outputs[arm])
        report['history'] = history(dev, outputs[arm])
        h = report['history']['total']
        if any(h[k] != report['metrics']['historical_role_' + k] for k in ('gold', 'predicted', 'hit')):
            raise RuntimeError('history score disagreement')
    stress = [[dict(speaker='A', text='我把雨衣放回柜子，打算骑车去买花。') for _ in range(n)]
              for n in (20, 50)]
    audit = dict(dev=prefix_audit((row['turns'] for row in dev), models),
                 pressure=prefix_audit(stress, models))
    files = [Path(name) for name in (__file__, tag.__file__, scoring.__file__, REFERENCE)]
    return dict(inputs=inputs, training=training, results=reports,
                prefix_audit=audit,
                files={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                config=tag.peer73._CONFIG, python=python_version(), jieba=version('jieba'),
                sklearn=version('scikit-learn'), max_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                generative_calls=0)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(study(), sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2))
