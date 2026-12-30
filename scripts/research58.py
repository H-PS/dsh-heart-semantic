"""Train/dev only. Evaluate whole-frame vetoes on a single immutable decoder pass.

All projections are scoring inputs only. They have no consumer views, permissions
or persistent state. Run with python -B -m scripts.research58.
"""
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from time import process_time_ns

import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from scripts.recount_selector46 import digest, signature
from scripts.research_frame_v3 import check_route, datasets, peak_rss_kib
from scripts.research_v3 import gold, key
from s90_integrated.schema import utf16_offsets, validate_span
from s90_lanes.argument import subject, subject_type, transfer_audit
from s90_lanes.argument.spans import MARK, PUNCT, TIME, predicate_kind
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import surface
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.predicate import consensus
from s90_lanes.predicate.competition import vectors

BASE = dict(mode='candidate', segment_consensus=True, state_subjects=True,
            subject_types=True, history_transfer='postposition')
INPUTS = '1ade526621145de222fd5bc72d232b2962a96ab3f05fe85e344acab6b2639a85'
SIGNATURE = dict(train='e98237fd439a64ebcb1b1f6af544857f67ddb1bff44262c89f825e5f5698358f',
                 dev='9158bbdfe0c0cf4a0e2a6a2ac3509e7f1231736b30d32b6cc9ffdbee3f80b697')
STRUCTURAL = ('shape_only', 'live', 'exact', 'stronger', 'exact_stronger', 'same_claim',
              'subsumed', 'subsumed_claim')
ARMS = ('base', 'linear', 'forest', 'agreement', 'stable', 'clause',
        'collision', 'shared', 'linear_shared', *STRUCTURAL)


def clauses_for(turns, events):
    """Resolve punctuation on full text. A clock colon needs its right context."""
    bounds, groups = {}, []
    for event in events:
        t, start, _ = validate_span(event['predicate'], turns)
        if t not in bounds:
            text = turns[t]['text']
            offsets = utf16_offsets(text)
            bounds[t] = [offsets[m.end()] for m in PUNCT.finditer(text)]
        groups.append((t, bisect_right(bounds[t], start)))
    return groups


def covers(frame, target):
    j, left, right = target['predicate']
    return any(i == j and lo < right and left < hi
               for i, lo, hi in (a['span'] for a in frame['arguments']))


def shared(frame, target):
    def history(event):
        return {(a['role'], tuple(a['span'])) for a in event['arguments']
                if a['span'][0] < event['predicate'][0]}
    return bool(history(frame) & history(target))


def features(turns, result):
    """One feature row per selected frame. No text, names or location IDs in fitted fields."""
    events = result['events']
    by_turn = defaultdict(list)
    for e in events:
        by_turn[e['predicate'][0]].append(e)
    pool = [dict(span=c['predicate'], score=c['confidence'], kind=c['kind'], evidence=c['evidence'])
            for c in result['candidates']]
    shape = {tuple(c['span']): v for c, v in zip(pool, vectors(turns, pool), strict=True)}
    if len(shape) != len(pool) or len({tuple(e['predicate']) for e in events}) != len(events):
        raise ValueError('duplicate proposal or frame')
    rows = []
    for e in events:
        p = tuple(e['predicate'])
        t = p[0]
        text = surface(turns, p)
        peers = [f for f in by_turn[t] if f is not e]
        current = e['arguments']
        v = dict(shape[p], confidence=e['confidence'], siblings=len(peers),
                 no_roles=int(not current), time=int(bool(TIME.fullmatch(text))),
                 marker=int(bool(MARK.fullmatch(text))))
        v['kind_' + predicate_kind(text)] = 1
        v['fact_' + e['factuality']] = 1
        for a in current:
            s = a['span']
            hist = s[0] < t
            name = ('past_' if hist else 'local_') + a['role']
            v[name] = a['confidence']
            v['same_sender_' + a['role']] = int(turns[t]['speaker'] == turns[s[0]]['speaker'])
        v.update(covers=sum(covers(e, f) for f in peers),
                 covered=sum(covers(f, e) for f in peers),
                 other=max((f['confidence'] for f in peers), default=0.),
                 history=sum(a['span'][0] < t for a in current),
                 local=sum(a['span'][0] == t for a in current))
        rows.append(v)
    return clauses_for(turns, events), rows


def training(rows, outputs):
    x, y, families = [], [], []
    for row, out in zip(rows, outputs, strict=True):
        _, vectors_ = features(row['turns'], out)
        true = {tuple(e['predicate']) for e in row['gold']['events']}
        x.extend(vectors_)
        y.extend(int(tuple(e['predicate']) in true) for e in out['events'])
        families.extend([row['family']] * len(vectors_))
    return x, y, families


def fit(x, y, families):
    """Require stability to training-family removal. Never fit or choose a cutoff on dev."""
    encoded = DictVectorizer(sparse=False)
    X = encoded.fit_transform(x)
    models = [LogisticRegression(max_iter=500).fit(X, y),
              ExtraTreesClassifier(n_estimators=64, random_state=58, n_jobs=1).fit(X, y)]
    for train, test in GroupKFold(n_splits=5).split(X, y, families):
        if {families[i] for i in train} & {families[i] for i in test}:
            raise ValueError('crossed training groups')
        models.append(LogisticRegression(max_iter=500).fit(X[train], [y[i] for i in train]))
    return encoded, models


def revised(event):
    return bool(event.get('revision_provenance') or event.get('cancelled') or event.get('retracted'))


def structural(events, clauses, policy):
    """Remove only when a non-conflicting witness survives. No model predictions needed."""
    if policy not in STRUCTURAL:
        raise ValueError('invalid structural arm')
    clusters = defaultdict(list)
    keep = [True] * len(events)
    for i, (event, group) in enumerate(zip(events, clauses, strict=True)):
        if event['predicate'][0] != group[0]:
            raise ValueError('wrong turn in clause')
        clusters[group].append(i)
    for indices in clusters.values():
        collisions = {i: {j for j in indices if i != j and covers(events[i], events[j])}
                      for i in indices}
        for i in indices:
            frame = events[i]
            if revised(frame):
                continue
            for j in collisions[i]:
                other = events[j]
                # The inherited shape_only control treats even cancelled frames
                # as survivors. Other variants never use these as witnesses.
                if revised(other) and policy != 'shape_only' or not revised(other) and collisions[j]:
                    continue
                if policy in ('exact', 'exact_stronger', 'same_claim') and not any(
                        tuple(a['span']) == tuple(other['predicate']) for a in frame['arguments']):
                    continue
                if policy in ('stronger', 'exact_stronger', 'same_claim') and not (
                        other['confidence'] > frame['confidence']):
                    continue
                if policy in ('subsumed', 'subsumed_claim'):
                    # Independent support for another argument can signal a nested event.
                    explained = {(a['role'], tuple(a['span'])) for a in other['arguments']}
                    if any(not covers(dict(arguments=[a]), other)
                           and (a['role'], tuple(a['span'])) not in explained for a in frame['arguments']):
                        continue
                if policy in ('same_claim', 'subsumed_claim'):
                    markers = ('factuality', 'source', 'negated', 'quoted', 'hypothetical')
                    if (frame['memory_eligible'] or frame['unresolved'] or other['unresolved']
                            or frame['source'] != 'speaker' or frame['quoted']
                            or any(frame.get(k) != other.get(k) for k in markers)):
                        continue
                keep[i] = False
                break
    return keep


def retain(events, clauses, votes, policy):
    """Ties preserve. Clause policy changes a peer set only with a surviving witness."""
    if policy not in ARMS:
        raise ValueError('invalid ablation')
    if policy == 'base':
        return [True] * len(events)
    if policy in STRUCTURAL:
        return structural(events, clauses, policy)
    active = []
    for e, scores in zip(events, votes, strict=True):
        if len(scores) != 7 or not all(0 <= s <= 1 for s in scores):
            raise ValueError('invalid posterior')
        if policy in ('linear', 'linear_shared'):
            keep = scores[0] >= .5
        elif policy == 'forest':
            keep = scores[1] >= .5
        elif policy == 'agreement':
            keep = max(scores[:2]) >= .5
        else:
            keep = max(scores) >= .5
        active.append(bool(keep or revised(e)))
    if policy == 'clause':
        survivors = {c for c, keep in zip(clauses, active, strict=True) if keep}
        return [keep or c not in survivors for c, keep in zip(clauses, active, strict=True)]
    if policy in ('collision', 'shared', 'linear_shared'):
        # Only surviving peers can be evidence. Refusing both ends of a
        # collision would silently lose the entire structure.
        siblings = defaultdict(list)
        for e, group, keep in zip(events, clauses, active, strict=True):
            if keep:
                siblings[group].append(e)
        duplicate = policy in ('shared', 'linear_shared')
        return [keep or not any(covers(e, f) or (duplicate and shared(e, f)) for f in siblings[group])
                for e, group, keep in zip(events, clauses, active, strict=True)]
    return active


def project(out, keep):
    if any(type(k) is not bool for k in keep):
        raise ValueError('invalid frame mask')
    events = [e for e, k in zip(out['events'], keep, strict=True) if k]
    predicates = {tuple(e['predicate']) for e in events}
    edges = [a for a in out['triples'] if tuple(a['predicate']) in predicates]
    if len(predicates) != len(events) or Counter(key(a) for a in edges) != Counter(
            (tuple(e['predicate']), a['role'], tuple(a['span'])) for e in events for a in e['arguments']):
        raise ValueError('inconsistent event projection')
    return dict(events=events, triples=edges, candidates=out['candidates'],
                argument_candidates=out['argument_candidates'])


def apply(turns, out, models):
    encoded, learners = models
    clauses, x = features(turns, out)
    votes = []
    if x:
        X = encoded.transform(x)
        votes = list(zip(*(model.predict_proba(X)[:, 1] for model in learners), strict=True))
    return {arm: project(out, retain(out['events'], clauses, votes, arm)) for arm in ARMS}


def audit(rows, outputs):
    metrics = score_all(rows, outputs)
    errors, unused, risks = Counter(), Counter(), Counter()
    per_role = defaultdict(Counter)
    for row, out in zip(rows, outputs, strict=True):
        labels = {tuple(e['predicate']): e for e in row['gold']['events']}
        events = {tuple(e['predicate']): e for e in out['events']}
        truth = {k for k in gold(row) if k[2][0] < k[0][0]}
        actual = {key(a) for a in out['triples'] if a['span'][0] < a['predicate'][0]}
        pool = {key(a) for a in out['argument_candidates']}
        for p, role, s in actual:
            kind = ('hit' if (p, role, s) in truth else 'wrong_predicate' if p not in labels else
                    'extra_role' if role not in labels[p]['roles'] else 'wrong_span')
            per_role[role][kind] += 1
            errors[kind] += 1
        for p, role, s in truth - actual:
            kind = 'rejected' if p not in events else 'missing' if (p, role, s) not in pool else 'ranking'
            per_role[role][kind] += 1
            unused[kind] += 1
        for p, e in events.items():
            if e['memory_eligible']:
                risks['eligible'] += 1
                risks['unmatched_eligible'] += int(not labels.get(p, {}).get('memory_eligible'))
            if e['factuality'] == 'asserted':
                risks['asserted'] += 1
                risks['unsupported_asserted'] += int(labels.get(p, {}).get('factuality') != 'asserted')
                risks['spurious_asserted'] += int(p not in labels)
    if (errors.total() != metrics['historical_role_predicted'] or errors['hit'] != metrics['historical_role_hit']
            or errors['hit'] + unused.total() != metrics['historical_role_gold']):
        raise ValueError('historical tally mismatch')
    fields = ('predicate_hit', 'predicate_gold', 'predicate_predicted', 'predicate_f1', 'predicate_candidate_recall',
              'role_hit', 'role_gold', 'role_predicted', 'role_f1', 'historical_role_precision', 'historical_role_recall',
              'historical_role_hit', 'historical_role_predicted', 'historical_role_gold',
              'argument_oracle_coverage', 'role_misses', 'complete_event_accuracy', 'strict_complete_event_accuracy',
              'factuality_accuracy', 'source_accuracy', 'negated_f1', 'quoted_f1', 'hypothetical_f1',
              'negative_accuracy', 'refusal_rate')
    return dict(metrics={k: metrics[k] for k in fields}, history=errors, missed=unused, per_role=per_role,
                domains={k: m['role_f1'] for k, m in metrics['by_domain'].items()},
                risks=risks, signature=signature(outputs))


def delta(rows, outputs, old):
    by_family = defaultdict(Counter)
    for row, out, before in zip(rows, outputs, old, strict=True):
        keyset = {key(a) for a in out['triples']}
        previous = {key(a) for a in before['triples']}
        if (not keyset <= previous or any(e not in before['events'] for e in out['events'])
                or out['candidates'] != before['candidates']
                or out['argument_candidates'] != before['argument_candidates']):
            raise ValueError('new or modified event')
        expected = gold(row)
        removed = previous - keyset
        family = by_family[row['family']]
        remaining = {tuple(e['predicate']) for e in out['events']}
        dropped = [e for e in before['events'] if tuple(e['predicate']) not in remaining]
        labels = {tuple(e['predicate']) for e in row['gold']['events']}
        family.update(tp=len(previous & expected), size=len(previous)+len(expected),
                      lost_predicates=sum(tuple(e['predicate']) in labels for e in dropped),
                      dropped_eligible=sum(e['memory_eligible'] for e in dropped),
                      dropped_tp=len(removed & expected), dropped_fp=len(removed - expected),
                      removed_events=len(before['events'])-len(out['events']))
    def change(group):
        def f1(hits, size):
            return 2*hits/size if size else 0.
        return f1(group['tp'] - group['dropped_tp'], group['size'] - group['dropped_tp'] - group['dropped_fp']) - (
            f1(group['tp'], group['size']))
    total = sum(by_family.values(), Counter())
    family_gains = [change(group) for group in by_family.values()]
    leave_out = [change(total - group) for group in by_family.values()]
    return dict(families=len(by_family), changed=sum(g['removed_events'] > 0 for g in by_family.values()),
                gains=sum(d > 0 for d in family_gains), losses=sum(d < 0 for d in family_gains),
                leave_out_delta=[round(fn(leave_out), 6) for fn in (min, max)],
                removed_events=total['removed_events'], lost_predicates=total['lost_predicates'],
                dropped_eligible=total['dropped_eligible'], lost_tp=total['dropped_tp'], removed_fp=total['dropped_fp'])


def cpu(times):
    return dict(ms=[round(sorted(times)[ceil(len(times)*q)-1] / 1e6, 3) for q in (.5, .95, .99)],
                per_s=round(len(times)*1e9/sum(times), 2))


def infer(turns_only, split):
    outputs, times = [], []
    for turns in turns_only:
        start = process_time_ns()
        out = analyze_dialogue(turns, BASE.copy())
        times.append(process_time_ns() - start)
        check_route(out)
        d, pool = out['diagnostics'], out['argument_candidates']
        if (out.get('engine_version') != 's90-engine/1.14.0'
                or d.get('state_subjects') != subject.state_diagnostics(pool)
                or d.get('subject_types') != subject_type.diagnostics(pool)
                or d.get('segment_consensus') != dict(consensus.diagnostics(
                    [dict(score=c['confidence'], evidence=c['evidence']) for c in out['candidates']]), status='RUN')
                or d.get('history_transfer') != transfer_audit.summary('postposition', pool, out['events'])):
            raise ValueError('wrong strategy')
        outputs.append(out)
    if signature(outputs) != SIGNATURE[split]:
        raise ValueError('unexpected base decisions')
    return outputs, cpu(times)


def structure_controls(rows, observed):
    """Replay with no learned vetoes. Time full projection, excluding the common decode."""
    outputs, times = defaultdict(list), defaultdict(list)
    for n, (row, out) in enumerate(zip(rows, observed, strict=True)):
        offset = n % len(STRUCTURAL)
        for arm in STRUCTURAL[offset:] + STRUCTURAL[:offset]:
            start = process_time_ns()
            groups = clauses_for(row['turns'], out['events'])
            projected = project(out, structural(out['events'], groups, arm))
            times[arm].append(process_time_ns() - start)
            outputs[arm].append(projected)
    return {arm: audit(rows, selected) | dict(delta=delta(rows, selected, observed), cpu=cpu(times[arm]))
            for arm, selected in outputs.items()}


def experiment():
    train, dev = datasets()
    inputs = digest((train, dev))
    if inputs != INPUTS:
        raise ValueError('unexpected train or dev inputs')
    original, train_cpu = infer((r['turns'] for r in train), 'train')
    frozen_train = digest(original)
    train_structural = structure_controls(train, original)
    start = process_time_ns()
    x, y, groups = training(train, original)
    models = fit(x, y, groups)
    fit_ms = (process_time_ns() - start) / 1e6
    observed, dev_cpu = infer((r['turns'] for r in dev), 'dev')
    frozen = digest(observed)
    dev_structural = structure_controls(dev, observed)
    arms, times = defaultdict(list), []
    for row, out in zip(dev, observed, strict=True):
        start = process_time_ns()
        projections = apply(row['turns'], out, models)
        times.append(process_time_ns() - start)
        for arm, result in projections.items():
            arms[arm].append(result)
    if digest(observed) != frozen or digest(original) != frozen_train or digest((train, dev)) != inputs:
        raise ValueError('input mutation')
    results = {arm: audit(dev, outputs) | dict(delta=delta(dev, outputs, observed))
               for arm, outputs in arms.items()}
    for arm, replay in dev_structural.items():
        results[arm]['cpu'] = replay['cpu']
        if results[arm] != replay:
            raise ValueError('structure-only path drifted after fitting')
    return dict(script=sha256(Path(__file__).read_bytes()).hexdigest(), inputs=inputs,
                sklearn=sklearn.__version__, engine=observed[0]['engine_version'],
                training=dict(frames=len(x), families=len(set(groups)), positives=sum(y),
                              columns=len(models[0].vocabulary_), fit_ms=round(fit_ms, 3),
                              structural=train_structural,
                              profile=audit(train, original)),
                arms=results,
                train_cpu=train_cpu, dev_cpu=dev_cpu, joint_projection_cpu=cpu(times),
                peak_kib=peak_rss_kib(), calls=len(train)+len(dev), generated=0)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(experiment(), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))
