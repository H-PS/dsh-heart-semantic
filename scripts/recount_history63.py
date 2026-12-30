"""Replay DIAG63 and HISTORY63 on train/dev via the public transfer route.

Reuse the study's features and the previous frame inventory. Recompute labels,
models, opportunity bounds, edit decisions and scores without its projection,
the diagnostic script or the frozen scorer. No outputs are sent to consumers.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import fsum, isfinite
from pathlib import Path

import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scripts import history62, history63
from scripts.verify_research58 import FIELDS, check, digest, edge, intersects, validate
from s90_integrated.decoder import decode_dialogue
from s90_lanes.argument.spans import animate
from s90_lanes.crossturn import api as state
from s90_lanes.eval.dataset import read_rows, surface
from s90_lanes.joint.aspect import is_adverbial

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'reports/s90-final/v3'
HASHES = {
    'DIAG63': 'de77335b12e546f89f75b08f32528c95fce3f58e30df51e94e3ff006a50d62f2',
    'HISTORY63': '1ead0b93f48f81edc964d3807cff4f8b5091ab1a8c79c739e9f755536ba8331e',
}
FEATURES = ('slot', 'shape', 'context', 'both')
POLICIES = ('base', *FEATURES, 'unanimous', 'stable', 'mixed', 'swap', 'joint')
FOLDS = tuple('fold' + str(i) for i in range(5))


def labels(row):
    events = {tuple(e['predicate']): e for e in row['gold']['events']}
    return events, {(p, r, tuple(s)) for p, e in events.items() for r, s in e['roles'].items()}


def past(edges):
    return {x for x in edges if x[0][0] > x[2][0]}


def slot(x):
    return 'actor' if x[1] == 'experiencer' else x[1]


def feasible(group):
    return (len(set(map(slot, group))) == len(group)
            and all(not intersects(a[2], b[2]) for a, b in combinations(group, 2)))


def capacity(group, local):
    """Gold-only maximum, including the shared subject slot."""
    return max(n for n in range(len(group)+1) for subset in combinations(group, n)
               if feasible((*subset, *local)))


def signals(turns, frames):
    cues, veto = defaultdict(set), defaultdict(set)
    for i, t in enumerate(turns):
        text = t['text']
        for name, flag in [('indirect', state._indirect(text)), ('correction', state._is_correction(text)),
                           ('switch', state._turn_has(text, state.SWITCH_CUES)),
                           ('cancel', state._turn_has(text, state.CANCEL_CUES))]:
            if flag:
                cues[i].add(name)
    for (t, _, _), e in frames.items():
        reasons = {key for key in ('quoted', 'hypothetical') if e[key]}
        if any(e.get(k) for k in ('cancelled', 'retracted', 'revision_provenance')):
            reasons.add('revision')
        if e['status'] == 'rejected':
            reasons.add('rejected')
        if reasons or e['source'] != 'speaker':
            veto[t].update(reasons | {'source_' + e['source']})
    return cues, veto


def reason(turns, frames, cues, veto, p, links):
    if p in frames and frames[p]['memory_eligible']:
        return 'eligible'
    lo, hi = min(x[2][0] for x in links), p[0]
    blocked = [i for i in set(cues) | set(veto) if lo <= i <= hi]
    if blocked:
        i = max(blocked)
        location = {lo: 'origin', hi: 'target'}.get(i, 'between')
        cause = 'both' if i in cues and i in veto else 'veto' if i in veto else 'cue'
        return f'context_{location}_{cause}'
    if p not in frames:
        if any(intersects(q, p) for q in frames):
            return 'overlap'
        if is_adverbial(turns, p):
            return 'adverbial'
    return 'open'


def inventory(turns, frames, out, scene):
    """Freeze every decision and the legal set of edits before consulting gold."""
    cues, veto = signals(turns, frames)
    existing = set(map(edge, out['triples']))
    pool = {edge(a): a for a in out['argument_candidates']}
    by_p = defaultdict(set)
    for x in pool:
        by_p[x[0]].add(x)
    data = history62.extract(turns, out)
    inspected = {x: set(options) for x, options in scene}
    legal = {}
    known = {}
    for c in out['candidates']:
        p = tuple(c['predicate'])
        selected = set()
        if p in frames:
            selected = {x for x in existing if x[0] == p}
        elif p in data:
            selected = {(p, a['role'], tuple(a['span'])) for a in data[p]['chosen']}
        links = past(selected)
        why = reason(turns, frames, cues, veto, p, links) if links else None
        if links and ((why != 'open') != data[p]['protected'] or links != data[p]['edges']):
            raise ValueError('inconsistent protection')
        if not feasible(selected) or not selected <= by_p[p]:
            raise ValueError('incompatible frame')
        known[p] = (by_p[p], selected, why)
        if (p not in frames or why != 'open'
                or any('origin55:localizer' in pool[x]['evidence'] for x in links)):
            continue
        for x in links:
            legal[x] = {x}
            if x[1] == 'theme':
                for y in by_p[p]:
                    if y[1] == x[1] and y[2][0] == x[2][0] and feasible((selected - {x}) | {y}):
                        text = surface(turns, y[2])
                        if not animate(text) and text not in state.ALL_PRONOUNS:
                            legal[x].add(y)
    if len(inspected) != len(scene) or inspected != legal:
        raise ValueError('slot eligibility drift')
    return known, pool, cues, veto


def diagnostic(turns, frames, truth, audit):
    known, pool, cues, veto = audit
    gold = past(truth)
    actual = past({x for p in frames for x in known[p][1]})
    counts, rescue = defaultdict(Counter), Counter()
    counts['historical'].update(hits=len(actual & gold), fp=len(actual - gold),
                                gold=len(gold), missing=len(gold - pool.keys()))
    for p, (offered, selected, why) in known.items():
        state_name = 'active' if p in frames else 'rejected'
        outcomes = counts[state_name+'_pool']
        targets = offered & gold
        correct = len(targets & selected)
        outcomes['selected'] += correct
        for x in targets - selected:
            if pool[x]['confidence'] <= .5:
                outcomes['below_or_at_null'] += 1
            elif slot(x) in set(map(slot, selected)):
                outcomes['occupied_slot'] += 1
            elif not feasible(selected | {x}):
                outcomes['overlap'] += 1
            else:
                raise ValueError('unexplained loss')
        if not why:
            continue
        selected_past = past(selected)
        fp = len(selected_past) - correct
        counts[state_name + '_' + why].update(frames=1, hit=correct, fp=fp)
        if why == 'context_target_both':
            tags = '+'.join(sorted(cues[p[0]] | veto[p[0]]))
            counts['signals_' + state_name + '_' + tags].update(hit=correct, fp=fp)
        if why == 'open' and p not in frames:
            rescue[p[0]] = max(rescue[p[0]], correct)
        elif why == 'open':
            possible = {x for x in targets if slot(x) in set(map(slot, selected_past))
                        and reason(turns, frames, cues, veto, p, {x}) == 'open'}
            extra = capacity(possible, selected - selected_past) - correct
            counts['pruning']['mixed_fp' if correct else 'all_wrong_fp'] += fp
            counts['pruning']['swap_capacity'] += extra
    counts['rescue']['one_frame_per_turn'] = sum(rescue.values())
    return counts


def expand(parts, arm):
    columns = {'slot': (0,), 'shape': (0, 1), 'context': (0, 2), 'both': (0, 1, 2)}[arm]
    if len(set().union(*parts)) != sum(map(len, parts)):
        raise ValueError('colliding features')
    return {k: v for index in columns for k, v in parts[index].items()}


def retrain(batch, report):
    models = {}
    for arm in FEATURES:
        rows, y, weights, families = [], [], [], []
        for row, _, _, scene, _ in batch:
            _, truth = labels(row)
            for _, options in scene:
                candidates = {None: {}}
                candidates.update({k: expand(v, arm) for k, v in options.items()})
                wins = options.keys() & truth
                if len(wins) > 1:
                    raise ValueError('ambiguous slot')
                preferred = candidates.pop(next(iter(wins), None))
                for rival in candidates.values():
                    delta = {k: preferred.get(k, 0) - rival.get(k, 0)
                             for k in preferred.keys() | rival.keys()}
                    rows.extend([delta, {k: -v for k, v in delta.items()}])
                    y.extend([1, 0])
                    weights.extend([1 / (2 * len(candidates))] * 2)
                    families.extend([row['family']] * 2)
        enc = DictVectorizer(sparse=False)
        X = enc.fit_transform(rows)
        check('supervision', dict(pairs=len(y)//2, families=len(set(families)), features=X.shape[1],
                                  supervision=digest([rows, y, weights, families])), report['training'][arm])
        splits = {arm: range(len(y))}
        if arm == 'both':
            held_out = []
            for k, (train, test) in zip(FOLDS, GroupKFold(5).split(X, groups=families), strict=True):
                if set(families[i] for i in train) & set(families[i] for i in test):
                    raise ValueError('fold overlap')
                held_out.extend(test)
                splits[k] = train
            check('fold partition', sorted(map(int, held_out)), list(range(len(y))))
        for name, indices in splits.items():
            estimator = LogisticRegression(max_iter=500, fit_intercept=False)
            estimator.fit(X[indices], [y[i] for i in indices], sample_weight=[weights[i] for i in indices])
            models[name] = {k: round(float(w), 9)
                            for k, w in zip(enc.feature_names_, estimator.coef_[0], strict=True)}
    check('coefficients', digest(models), report['model'])
    return models


def drops(options, models):
    """Max over every alternative for each model. A tie goes to the original."""
    scores = {}
    for name in (*FEATURES, *FOLDS):
        weights = models[name]
        arm = name if name in FEATURES else 'both'
        values = [fsum(v * weights.get(k, 0.) for k, v in expand(o, arm).items()) for o in options]
        if not all(map(isfinite, values)):
            raise ValueError('non-finite margin')
        scores[name] = max(values)
    policies = {k for k in FEATURES if scores[k] < 0}
    if all(k in policies for k in FEATURES):
        policies.update(('unanimous', 'joint', 'mixed'))
    if 'both' in policies and all(scores[k] < 0 for k in FOLDS):
        policies.add('stable')
    return policies


def decide(turns, frames, scene, audit, models):
    known, pool, _, _ = audit
    edits = {name: {} for name in POLICIES}
    for x, options in scene:
        p, r, s = x
        rejected = drops(options.values(), models)
        if len(past(known[p][1])) < 2:
            rejected.discard('mixed')
        for arm in rejected:
            edits[arm][x] = None
        if r != 'theme' or len({t['speaker'] for t in turns[s[0]:p[0]+1]}) > 2:
            continue
        term = history62.base.stem(surface(turns, p))
        peers = [q for q in frames if q[0] == p[0]-1 and history62.base.stem(surface(turns, q)) == term]
        if len(peers) == 1:
            witness = [z for _, role, z in known[peers[0]][1] if role == r]
            if len(witness) == 1:
                replacement = (p, r, witness[0])
                if replacement != x and replacement in options and pool[replacement]['confidence'] > 0:
                    for arm in ('joint', 'swap'):
                        edits[arm][x] = replacement
    return edits


def ratio(n, d):
    return round(n/d, 6) if d else 0.


def family_effect(groups):
    def change(g):
        return 2*g['after']/max(1, g['new_size']) - 2*g['before']/max(1, g['size'])
    totals = sum(groups.values(), Counter())
    left = [change(totals - g) for g in groups.values()]
    return dict(delta=totals, families_improved=sum(change(g) > 0 for g in groups.values()),
                families_worse=sum(change(g) < 0 for g in groups.values()),
                leave_one_out=[round(min(left), 6), round(max(left), 6)])


def joint_effect(expected, prior, after, events, gold, edited):
    """Strict role completion and correct status on the SAME predicate."""
    before_wrong = {x[0] for x in prior ^ expected}
    after_wrong = {x[0] for x in after ^ expected}
    before, projected = set(), set()
    for p in events.keys() & gold.keys():
        target = gold[p].get('status', gold[p]['factuality'])
        if events[p]['status'] == target and p not in before_wrong:
            before.add(p)
        if ('unknown' if p in edited else events[p]['status']) == target and p not in after_wrong:
            projected.add(p)
    return dict(strict_and_status=len(projected), gained=len(projected - before), lost=len(before - projected))


def evaluate(batch, policy, published):
    records, scores, effects, joint = [], Counter(), Counter(), Counter()
    groups, domains = defaultdict(Counter), defaultdict(Counter)
    for row, out, frames, policies in batch:
        edits = policies[policy]
        prior = set(map(edge, out['triples']))
        removed = set(edits)
        added = set(edits.values()) - {None}
        after = (prior - removed) | added
        changed = {x[0] for x in removed}
        gold, expected = labels(row)
        common = gold.keys() & frames.keys()
        joint.update(joint_effect(expected, prior, after, frames, gold, changed))
        declared = []
        for p, e in frames.items():
            claim = {k: e.get(k) for k in FIELDS}
            if p in changed:
                if e['memory_eligible']:
                    raise ValueError('write changed')
                claim.update(status='unknown', unresolved=True)
                effects.update(edited=1, empty=int(all(x[0] != p for x in after)),
                               status_differs_from_fact=int(claim['factuality'] != claim['status']),
                               retained_assertion=int(claim['factuality'] == 'asserted'))
            declared.append(claim)
            if p in common:
                reference = gold[p].get('status', gold[p]['factuality'])
                scores.update(factual=int(claim['factuality'] == gold[p]['factuality']),
                              status=int(claim['status'] == reference))
        records.append(dict(events=declared, roles=sorted(after),
                            candidates=[(c['predicate'], 'fusion:alternative' in c['evidence'])
                                        for c in out['candidates']]))
        scores.update(role_predicted=len(after), role_hit=len(after & expected), role_gold=len(expected),
                      historical_role_predicted=len(past(after)), historical_role_hit=len(past(after & expected)),
                      historical_role_gold=len(past(expected)), predicates=len(gold), emitted=len(frames),
                      strict=len(common - {x[0] for x in after ^ expected}), matched=len(common))
        groups[row['family']].update(added=len(added), gained=len(added & expected), removed=len(removed),
                                     lost=len(removed & expected), before=len(prior & expected),
                                     after=len(after & expected), size=len(prior)+len(expected),
                                     new_size=len(after)+len(expected))
        domains[row['domain']].update(hits=len(after & expected), size=len(after)+len(expected))
    metrics = {k: v for k, v in scores.items() if 'role' in k}
    for prefix in ('role', 'historical_role'):
        metrics[prefix + '_f1'] = ratio(2*scores[prefix + '_hit'],
                                        scores[prefix + '_gold']+scores[prefix + '_predicted'])
    metrics.update(historical_role_precision=ratio(scores['historical_role_hit'], scores['historical_role_predicted']),
                   historical_role_recall=ratio(scores['historical_role_hit'], scores['historical_role_gold']),
                   strict_complete_event_accuracy=ratio(scores['strict'], scores['predicates']),
                   predicate_f1=ratio(2*scores['matched'], scores['emitted']+scores['predicates']),
                   factuality_accuracy=ratio(scores['factual'], scores['predicates']),
                   matched_status_accuracy=ratio(scores['status'], scores['matched']))
    result = dict(signature=digest(records), metrics=metrics, **family_effect(groups),
                  domains={k: ratio(v['hits']*2, v['size']) for k, v in domains.items()})
    check(policy, result, {k: v for k, v in published.items() if k != 'projection_cpu'})
    return dict(edits=effects, joint=joint, matched=scores['matched'], status_correct=scores['status'],
                strict=scores['strict'],
                history_tp=scores['historical_role_hit'], history_fp=scores['historical_role_predicted']
                - scores['historical_role_hit'], role_f1=metrics['role_f1'],
                changed_families=sum(g['removed'] > 0 for g in groups.values()))


def archive(name, script):
    data = (ARCHIVE / (name + '-dev.json')).read_bytes()
    check(name, sha256(data).hexdigest(), HASHES[name])
    report = json.loads(data)
    check('script', sha256((ROOT/'scripts'/script).read_bytes()).hexdigest(), report['script'])
    check('generation', report['generated'], 0)
    return report


def disjoint(train, dev):
    for identity in (lambda r: r['id'], lambda r: r['family'], lambda r: digest(r['turns'])):
        if set(map(identity, train)) & set(map(identity, dev)):
            raise ValueError('overlap across partitions')


def verify():
    diag, report = archive('DIAG63', 'diagnose_history63.py'), archive('HISTORY63', 'history63.py')
    check('sklearn', sklearn.__version__, report['sklearn'])
    data = read_rows('train'), read_rows('dev')
    disjoint(*data)
    check('data', [diag['inputs'], report['inputs']], [digest(data)]*2)
    summary = dict(archives=HASHES, sklearn=sklearn.__version__, model=report['model'],
                   verification_script=sha256(Path(__file__).read_bytes()).hexdigest(), generated=0)
    for split, rows in zip(('train', 'dev'), data, strict=True):
        batch = []
        for row in rows:
            turns = row['turns']
            out = decode_dialogue(turns, route='s90-engine-transfer')
            frames = validate(out, turns, 's90-engine/1.14.0')
            scene = history63.available(turns, out)
            batch.append((row, out, frames, scene, inventory(turns, frames, out, scene)))
        if split == 'train':
            models = retrain(batch, report)
        counts, families = defaultdict(Counter), defaultdict(set)
        evaluated = []
        for row, out, frames, scene, audit in batch:
            edits = decide(row['turns'], frames, scene, audit, models)
            evaluated.append((row, out, frames, edits))
            for bucket, c in diagnostic(row['turns'], frames, labels(row)[1], audit).items():
                counts[bucket].update(c)
                for k, value in c.items():
                    if value:
                        families[bucket + '/' + k].add(row['family'])
        arms = report[split]['arms']
        check('policies', sorted(arms), sorted(POLICIES))
        check('calls', [diag[split]['calls'], report[split]['calls']], [len(rows)] * 2)
        check('slots', sum(len(b[3]) for b in batch), report[split]['slots'])
        check('counts', counts, diag[split]['counts'])
        check('families', {k: len(v) for k, v in families.items()}, diag[split]['family_counts'])
        check('baseline', diag[split]['signature'], arms['base']['signature'])
        summary[split] = dict(calls=len(rows), diagnostic_fields=sum(map(len, counts.values())),
                              family_fields=len(families), slots=report[split]['slots'],
                              policies={k: evaluate(evaluated, k, arms[k]) for k in POLICIES})
    check('mutation', digest(data), report['inputs'])
    return summary


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(verify(), sort_keys=True, allow_nan=False, indent=2))
