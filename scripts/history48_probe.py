"""Isolated train/dev study of one-hop transfer from local argument distributions."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
from heapq import nlargest
import json
from math import ceil, sqrt
from pathlib import Path
import re
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.argument import link
from s90_lanes.argument.api import predict_arguments
from s90_lanes.argument.subject import state_model
from s90_lanes.argument.subject_type import extra_states, load_model
from s90_lanes.crossturn.api import resolve
from s90_lanes.integration.api import _seed_events, analyze_dialogue
from s90_lanes.predicate import api
from s90_lanes.ranking import fit, probability
from scripts.audit_consensus48 import checked_votes
from scripts import recount_selector45 as audit, recount_selector46 as reference
from scripts.research_frame_v3 import datasets, peak_rss_kib, check_route
from scripts.research_v3 import key, gold
from scripts.study_history22 import blocked_reason, fail_reason

REFINE = link.refine
LABELS = frozenset(('theme', 'actor', 'experiencer', 'recipient', 'location'))
PER_TURN = 8
MARKER = 'history48:local'
SELECTOR = api.predict_consensus_candidates


def sources(candidates, base, mode):
    """A weak local source can propose but never becomes a fact or a second-hop seed."""
    if mode not in ('active', 'all'):
        raise ValueError('invalid source policy')
    predicates = {tuple(c['span']): c for c in candidates}
    bank = defaultdict(dict)
    for item in base:
        p, role, s = key(item)
        if role not in LABELS or s[0] != p[0]:
            continue
        selected = 'fusion:alternative' not in predicates[p]['evidence']
        if not selected and mode == 'active':
            continue
        evidence = (item['confidence'], int(selected), predicates[p]['score'])
        slot = bank[s[0]]
        slot[role, s] = max(evidence, slot.get((role, s), ()))
    return {i: nlargest(PER_TURN, ((value, role, s) for (role, s), value in support.items()))
            for i, support in bank.items()}


def propose(turns, candidates, arguments, context, base, mode):
    """Ask the engine to veto before classification. Never feed an addition to state."""
    bank = sources(candidates, base, mode)
    present = {key(item) for item in base}
    counts = Counter((p, r) for p, r, _ in present)
    extension, info = [], {}
    for candidate in candidates:
        p = tuple(candidate['span'])
        for origin in range(max(0, p[0] - link._WINDOW), p[0]):
            for (local, active, prior), role, s in bank.get(origin, ()):
                if (p, role, s) in present or counts[p, role] >= link._LIMIT:
                    continue
                extension.append(dict(predicate=list(p), role=role, span=list(s),
                                      confidence=.4, evidence=[MARKER, 'rank:role-v3']))
                info[p, role, s] = dict(local=local, active=active, source_predicate=prior,
                                        target_predicate=candidate['score'], occupied=counts[p, role])
    if not extension:
        return
    for item, vec in link.examples(turns, candidates, arguments + extension, context, expand=False):
        if item['evidence'][0] != MARKER:
            continue
        k = key(item)
        yield item, vec | info[k], info[k]['occupied']


def extend(turns, candidates, arguments, context, *, mode, weights, budget, **options):
    if type(budget) is not int or not 1 <= budget <= link._LIMIT:
        raise ValueError('invalid extension budget')
    base = REFINE(turns, candidates, arguments, context, **options)
    pool = defaultdict(list)
    for item, features, occupied in propose(turns, candidates, arguments, context, base, mode):
        p, role, s = key(item)
        # Pool-only controls use scores below the fixed decision boundary.
        score = .5 * features['local'] if weights is None else probability(weights, features)
        pool[p, role, occupied].append((round(score, 6), s, item))
    additions = []
    for (_, _, occupied), items in pool.items():
        for score, _, item in nlargest(min(budget, link._LIMIT - occupied), items):
            additions.append(dict(item, confidence=score))
    return base + additions


def scene(turns):
    candidates = SELECTOR(turns)
    args = predict_arguments(turns, candidates)
    ctx = resolve(turns, _seed_events(candidates, args))
    return turns, candidates, args, ctx


def train(rows):
    features, labels = [], []
    for row in rows:
        data = scene(row['turns'])
        base = REFINE(*data, state_model=state_model(), extra_states=extra_states(*data[:2], load_model()))
        truth = gold(row)
        predicates = {tuple(e['predicate']) for e in row['gold']['events']}
        for item, vector, _ in propose(*data, base, 'all'):
            if tuple(item['predicate']) in predicates:
                features.append(vector)
                labels.append(int(key(item) in truth))
    if not 0 < sum(labels) < len(labels):
        raise ValueError('missing class')
    ratio = (len(labels) - sum(labels)) / sum(labels)
    return {name: fit(features, labels, cost) for name, cost in
            [('equal', 1.), ('root', sqrt(ratio)), ('balanced', ratio)]}, Counter(labels)


def profile(rows, outputs):
    """Post-scoring only. Ask the veto about exact missing edges without decoding."""
    missing, origins = defaultdict(Counter), Counter()
    for row in rows:
        output = outputs[row['id']]
        selected = {tuple(e['predicate']) for e in output['events']}
        pool = {key(i) for i in output['argument_candidates']}
        prior = {(r, s) for p, r, s in pool if p[0] == s[0]}
        absent = {(p, r, s) for p, r, s in gold(row) - pool if s[0] < p[0]}
        turns, candidates, args, ctx = scene(row['turns'])
        offered = {tuple(c['span']) for c in candidates}
        probes = [dict(predicate=list(p), role=r, span=list(s), confidence=.4, evidence=['probe'])
                  for p, r, s in sorted(absent) if p in offered]
        allowed = {key(i) for i, _ in link.examples(turns, candidates, args + probes, ctx, expand=False)}
        for edge in absent:
            p, r, s = edge
            origins.update(absent=1, source_role=int((r, s) in prior))
            if p not in offered:
                reason = 'missing_predicate'
            elif edge in allowed:
                reason = fail_reason(edge, pool)
            else:
                reason = 'blocked_' + blocked_reason(edge, turns, ctx)
            missing['selected' if p in selected else 'unselected'][reason] += 1
    return dict(origin=origins, reasons=missing)


def run(rows, strategy):
    outputs, elapsed = {}, []
    with patch.object(link, 'refine', strategy):
        for row in rows:
            start = process_time_ns()
            out = analyze_dialogue(row['turns'], dict(audit.CONFIG, segment_consensus=True))
            elapsed.append(process_time_ns() - start)
            check_route(out)
            checked_votes(out, True)
            outputs[row['id']] = out
    return outputs, dict(cpu_percentiles_ms=[round(sorted(elapsed)[ceil(q*len(rows))-1] / 1e6, 3)
                                            for q in (.50, .95, .99)],
                         cpu_dialogues_s=round(len(rows)*1e9/sum(elapsed), 2))


def inspect(rows, outputs, baseline):
    report = audit.recount(rows, outputs, baseline)
    counts, errors, added_by_role, risk = Counter(), Counter(), defaultdict(Counter), Counter()
    for row in rows:
        out, original = outputs[row['id']], baseline[row['id']]
        turns = row['turns']
        truth = {k for k in gold(row) if k[0][0] > k[2][0]}
        current = {key(item) for item in out['argument_candidates']}
        prior = {key(item) for item in original['argument_candidates']}
        changed = current - prior
        if not prior <= current or changed != {key(i) for i in out['argument_candidates'] if MARKER in i['evidence']}:
            raise ValueError('unexpected pool replacement')
        if out['candidates'] != original['candidates']:
            # Decoder confidence may change, but no other predicate field may.
            def without_score(data):
                return [dict(c, confidence=0) for c in data['candidates']]
            if without_score(out) != without_score(original):
                raise ValueError('predicate lattice drift')
        selected = {tuple(e['predicate']) for e in out['events']}
        reachable = truth & current
        counts.update(covered=len(reachable), reachable=sum(p in selected for p, _, _ in reachable),
                      pool_added=len(changed), recovered=len(changed & truth))
        emitted = {key(i) for i in out['triples']} - {key(i) for i in original['triples']}
        expected = {tuple(e['predicate']): e['roles'] for e in row['gold']['events']}
        eligible = {tuple(e['predicate']) for e in out['events'] if e['memory_eligible']}
        risk.update(reference.risk(row['gold']['events'], out['events']))
        for k in changed:
            p, r, s = k
            stats = added_by_role[r]
            stats.update(added=1, correct=int(k in truth), output=int(k in emitted),
                         hit=int(k in emitted and k in truth))
        for p, r, s in emitted - truth:
            if p[0] == s[0]:
                continue
            word = turns[s[0]]['text'].encode('utf-16-le')[s[1]*2:s[2]*2].decode('utf-16-le')
            same = turns[p[0]]['speaker'] == turns[s[0]]['speaker']
            reason = ('false_event' if p not in expected else 'extra_role' if r not in expected[p] else
                      'local_expected' if expected[p][r][0] == p[0] else 'wrong_span')
            errors.update([reason])
            errors.update(eligible=int(p in eligible), cross_speaker=int(not same),
                          cross_personal=int(not same and bool(re.search(r'[我你]|本人|自己', word))))
    return dict(report, history=counts, new_history_errors=errors, added_by_role=added_by_role, risk=risk)


def experiment():
    train_rows, dev = datasets()
    if audit.digest(train_rows) != '36fd7c00d3fe3b22c69f3b6b87e6f524dbd212132e47d643fa99c845694bf09a':
        raise ValueError('unexpected training set')
    if audit.digest(dev) != audit.DEV:
        raise ValueError('unexpected dev set')
    start = process_time_ns()
    models, classes = train(train_rows)
    training_ms = (process_time_ns()-start)/1e6
    baseline, elapsed = run(dev, REFINE)
    control = json.loads(reference.REPORT.read_bytes())
    if (sha256(reference.REPORT.read_bytes()).hexdigest() != reference.REPORT_SHA
            or reference.signature(baseline.values()) != control['arms']['ta_drop_add']['signature']):
        raise ValueError('SELECT46 drift')
    arms = {'base': inspect(dev, baseline, baseline) | elapsed}
    for name, source, head, k in [
            ('active', 'active', None, 1), ('all', 'all', None, 1), ('all4', 'all', None, 4),
            ('equal', 'all', 'equal', 1), ('root', 'all', 'root', 1), ('balanced', 'all', 'balanced', 1)]:
        method = partial(extend, mode=source, weights=models.get(head), budget=k)
        outputs, elapsed = run(dev, method)
        arms[name] = inspect(dev, outputs, baseline) | elapsed
        if not head and reference.signature(outputs.values()) != reference.signature(baseline.values()):
            raise ValueError('pool-only control changed output')
    return dict(arms=arms, baseline_missing=profile(dev, baseline), calls=len(dev)*len(arms), generated=0,
                script=sha256(Path(__file__).read_bytes()).hexdigest(), engine=baseline[dev[0]['id']]['engine_version'],
                train_sha256=audit.digest(train_rows), dev_sha256=audit.digest(dev), train_classes=dict(classes),
                model_sha256={k: audit.digest(model) for k, model in models.items()},
                training_cpu_ms=round(training_ms, 3), peak_kib=peak_rss_kib())


if __name__ == '__main__':
    print(json.dumps(experiment(), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))
