"""Independent train/dev reconstruction of RESEARCH58 decisions and counts.

Reuse only the public decoder and the study's fitted-feature path. No calls to
its masks, projections, signature, diagnostics or the evaluation scorer.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import sklearn
from threadpoolctl import threadpool_limits

from s90_integrated.schema import validate_result, validate_span
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue
from scripts import research58 as study

REPORT = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3/RESEARCH58-dev.json'
REPORT_HASH = '6e3c60d87083ef16fbc9079e661f8c005b668cde21597a288aba92bb29618b08'
RULES = ('shape_only', 'live', 'exact', 'stronger', 'exact_stronger', 'same_claim',
         'subsumed', 'subsumed_claim')
LEARNED = ('linear', 'forest', 'agreement', 'stable', 'clause', 'collision', 'shared', 'linear_shared')
FLAGS = ('negated', 'quoted', 'hypothetical')
FIELDS = ('predicate', 'status', 'factuality', 'source', 'source_span', 'memory_eligible', *FLAGS, 'unresolved')


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def check(label, actual, expected):
    # JSON comparison distinguishes booleans and integers even in nested objects.
    if digest(actual) != digest(expected):
        raise ValueError('mismatch in ' + label)


def clause(turns, span):
    t, start, _ = validate_span(span, turns)
    text = turns[t]['text']
    before = text.encode('utf-16-le')[:2 * start].decode('utf-16-le')
    for pos in reversed(range(len(before))):
        if text[pos] in '，,。！？!?；;\n“”"':
            return t, pos
        if text[pos] in ':：' and not (pos and text[pos-1].isdecimal() and text[pos+1].isdecimal()):
            return t, pos
    return t, -1


def intersects(a, b):
    return a[0] == b[0] and max(a[1], b[1]) < min(a[2], b[2])


def decisions(turns, frames, votes=None):
    """Build the clause graph once. Sets are keyed by predicate rather than event order."""
    spans = {p: {(a['role'], tuple(a['span'])) for a in e['arguments']} for p, e in frames.items()}
    old = {p: {(r, s) for r, s in slots if s[0] < p[0]} for p, slots in spans.items()}
    protected = {p for p, e in frames.items() if any(e.get(k) for k in
                 ('cancelled', 'revision_provenance', 'retracted'))}
    groups = defaultdict(set)
    for p in frames:
        groups[clause(turns, p)].add(p)
    peers = {p: group - {p} for group in groups.values() for p in group}
    links = {p: {q for q in peers[p] if any(intersects(s, q) for _, s in slots)}
             for p, slots in spans.items()}
    leaves = {p for p in frames if not links[p]} - protected
    masks = {name: set(frames) for name in ('base', *RULES)}
    for p in frames.keys() - protected:
        e = frames[p]
        if links[p] & (leaves | protected):
            masks['shape_only'].discard(p)
        for q in links[p] & leaves:
            f = frames[q]
            exact = any(s == q for _, s in spans[p])
            stronger = f['confidence'] > e['confidence']
            explained = all(intersects(s, q) for _, s in spans[p] - spans[q])
            aligned = (not e['memory_eligible'] and not e['unresolved'] and not f['unresolved']
                       and e['source'] == 'speaker' and not e['quoted']
                       and all(e[k] == f[k] for k in ('source', 'factuality', *FLAGS)))
            for name, condition in [('live', True), ('exact', exact), ('stronger', stronger),
                                    ('exact_stronger', exact and stronger),
                                    ('same_claim', exact and stronger and aligned),
                                    ('subsumed', explained), ('subsumed_claim', explained and aligned)]:
                if condition:
                    masks[name].discard(p)
    if votes is not None:
        for name, columns in [('linear', (0,)), ('forest', (1,)), ('agreement', (0, 1)), ('stable', range(7))]:
            masks[name] = protected | {p for p in frames if any(votes[p][i] >= .5 for i in columns)}
        for name in ('collision', 'shared', 'linear_shared', 'clause'):
            anchors = masks['linear' if name == 'linear_shared' else 'stable']
            masks[name] = set(frames)
            for p in frames.keys() - anchors:
                neighbors = peers[p] & anchors
                if (links[p] & anchors or (name == 'clause' and neighbors)
                        or ('shared' in name and any(old[q] & old[p] for q in neighbors))):
                    masks[name].remove(p)
    return masks


def edge(item):
    return tuple(item['predicate']), item['role'], tuple(item['span'])


def validate(out, turns, engine):
    validate_result(out, turns)
    d = out['diagnostics']
    if (out['engine_version'] != engine or d['errors'] or d['missing_modules'] or d['input_mutations']
            or d['selected'] != 'candidate' or d['route_mode'] != 'candidate'
            or d['stages'] != dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')
            or any(d[k]['status'] != 'RUN' for k in ('state_subjects', 'subject_types',
                                                     'segment_consensus', 'history_transfer'))
            or d['history_transfer']['policy'] != 'postposition'):
        raise ValueError('bad decoder route')
    frames = {tuple(e['predicate']): e for e in out['events']}
    expected = {(p, a['role'], tuple(a['span'])) for p, e in frames.items() for a in e['arguments']}
    check_edges(expected, out['triples'])
    if len(frames) != len(out['events']) or not frames.keys() <= {tuple(c['predicate']) for c in out['candidates']}:
        raise ValueError('predicate identity mismatch')
    return frames


def check_edges(expected, triples):
    if len(expected) != len(triples) or expected != set(map(edge, triples)):
        raise ValueError('triple identity mismatch')


def losses(groups):
    """Micro F1 before/after, recomputed with each family excluded in turn."""
    def delta(items):
        total = sum(items, Counter())
        def f(tp, n):
            return 2 * tp / n if n else 0.
        return f(total['after'], total['new_size']) - f(total['before'], total['old_size'])

    changes = [delta([value]) for value in groups.values()]
    leave = [delta(value for key, value in groups.items() if key != name) for name in groups]
    counts = sum(groups.values(), Counter())
    return dict(families=len(groups), changed=sum(g['removed_events'] > 0 for g in groups.values()),
                gains=sum(v > 0 for v in changes), losses=sum(v < 0 for v in changes),
                leave_out_delta=[round(min(leave), 6), round(max(leave), 6)],
                **{k: counts[k] for k in ('removed_events', 'lost_predicates', 'dropped_eligible',
                                          'lost_tp', 'removed_fp')})


def recount(batch, arm, published):
    totals, risks, extra = Counter(), Counter(), Counter()
    errors, missed, by_role, groups = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
    domains, records = defaultdict(Counter), []
    for row, out, frames, masks in batch:
        selected = masks[arm]
        events = {p: e for p, e in frames.items() if p in selected}
        removed = frames.keys() - selected
        gold = {tuple(e['predicate']): e for e in row['gold']['events']}
        truth = {(p, r, tuple(s)) for p, e in gold.items() for r, s in e['roles'].items()}
        proposals = {tuple(c['predicate']) for c in out['candidates']}
        pool = set(map(edge, out['argument_candidates']))
        before = set(map(edge, out['triples']))
        actual = {k for k in before if k[0] in events}
        matched, missing, wrong = truth & actual, truth - actual, actual - truth
        common = gold.keys() & selected
        complete = common - {k[0] for k in missing}
        totals.update(predicate_gold=len(gold), predicate_hit=len(common), predicate_predicted=len(events),
                      role_gold=len(truth), role_hit=len(matched), role_predicted=len(actual),
                      covered=len(proposals & gold.keys()), oracle=len(pool & truth), complete=len(complete),
                      strict=len(complete - {k[0] for k in wrong}), positive=int(bool(gold)), negative=int(not gold),
                      refused=int(bool(gold) and not events), empty=int(not gold and not events))
        domains[row['domain']].update(hits=len(matched), size=len(truth)+len(actual))
        groups[row['family']].update(before=len(before & truth), after=len(matched),
                                     old_size=len(before)+len(truth), new_size=len(actual)+len(truth),
                                     removed_events=len(removed), lost_predicates=len(removed & gold.keys()),
                                     lost_tp=len((before - actual) & truth), removed_fp=len(before - actual - truth),
                                     dropped_eligible=sum(frames[p]['memory_eligible'] for p in removed))
        for key in ('factuality', 'source'):
            totals[key] += sum(gold[p][key] == events[p][key] for p in common)
        for key in FLAGS:
            totals[key] += sum(gold[p][key] and events[p][key] for p in common)
            totals[key+'_size'] += sum(e[key] for data in (events, gold) for e in data.values())
        for p, e in frames.items():
            g = gold.get(p, {})
            exact = all(g.get(k) == e[k] for k in ('source', 'factuality', *FLAGS, 'memory_eligible'))
            exact &= 'source_span' not in g or g['source_span'] == e.get('source_span')
            exact &= {k for k in before if k[0] == p} == {k for k in truth if k[0] == p}
            if e['memory_eligible']:
                extra['dropped' if p in removed else 'kept'] += 1
                extra['dropped_exact' if p in removed else 'kept_exact'] += int(exact)
                if p in selected:
                    risks.update(eligible=1, unmatched_eligible=int(not g.get('memory_eligible')))
            if p in selected and e['factuality'] == 'asserted':
                risks.update(asserted=1, spurious_asserted=int(not g),
                             unsupported_asserted=int(g.get('factuality') != 'asserted'))
                extra['asserted_status_unknown'] += int(e['status'] == 'unknown')
        for p, r, s in actual:
            if s[0] >= p[0]:
                continue
            if (p, r, s) in matched:
                kind = 'hit'
            elif p not in gold:
                kind = 'wrong_predicate'
            elif r not in gold[p]['roles']:
                kind = 'extra_role'
            else:
                kind = 'wrong_span'
                extra['expected_local' if gold[p]['roles'][r][0] == p[0] else 'expected_history'] += 1
            errors[kind] += 1
            by_role[r][kind] += 1
        for p, r, s in missing:
            stage = ('no_candidate' if p not in proposals else 'not_selected' if p not in selected
                     else 'no_argument' if (p, r, s) not in pool else 'wrong_choice')
            totals[stage] += 1
            if s[0] < p[0]:
                kind = dict(no_candidate='rejected', not_selected='rejected',
                            no_argument='missing', wrong_choice='ranking')[stage]
                missed[kind] += 1
                by_role[r][kind] += 1
                if kind == 'rejected':
                    extra['veto' if p in removed else stage] += 1
                    if (p, r, s) in before:
                        extra['lost_history_hit'] += 1
        records.append(dict(events=[{k: e.get(k) for k in FIELDS} for e in events.values()],
                            roles=sorted(actual),
                            candidates=[(c['predicate'], 'fusion:alternative' in c['evidence'])
                                        for c in out['candidates']]))
    def ratio(n, d):
        return round(n/d, 6) if d else 0.
    n = totals['predicate_gold']
    h = errors['hit']
    metrics = dict(predicate_candidate_recall=ratio(totals['covered'], n),
                   argument_oracle_coverage=ratio(totals['oracle'], totals['role_gold']),
                   complete_event_accuracy=ratio(totals['complete'], n),
                   strict_complete_event_accuracy=ratio(totals['strict'], n),
                   factuality_accuracy=ratio(totals['factuality'], n), source_accuracy=ratio(totals['source'], n),
                   historical_role_hit=h, historical_role_gold=h+missed.total(),
                   historical_role_predicted=errors.total(), historical_role_precision=ratio(h, errors.total()),
                   historical_role_recall=ratio(h, h+missed.total()), negative_accuracy=ratio(totals['empty'], totals['negative']),
                   refusal_rate=ratio(totals['refused'], totals['positive']),
                   role_misses={k: totals[k] for k in ('no_candidate', 'not_selected', 'no_argument', 'wrong_choice')})
    for name in ('predicate', 'role'):
        for suffix in ('_hit', '_gold', '_predicted'):
            metrics[name+suffix] = totals[name+suffix]
        metrics[name+'_f1'] = ratio(2 * totals[name+'_hit'], totals[name+'_gold']+totals[name+'_predicted'])
    for key in FLAGS:
        metrics[key+'_f1'] = ratio(2 * totals[key], totals[key+'_size'])
    computed = dict(metrics=metrics, risks=risks, history=errors, missed=missed, per_role=by_role,
                    domains={k: ratio(v['hits']*2, v['size']) for k, v in domains.items()},
                    signature=digest(records))
    if arm != 'base' or 'delta' in published:
        computed['delta'] = losses(groups)
    check(arm, computed, {k: v for k, v in published.items() if k != 'cpu'})
    return extra


def verify():
    raw = REPORT.read_bytes()
    if sha256(raw).hexdigest() != REPORT_HASH:
        raise ValueError('unexpected report')
    report = json.loads(raw)
    check('study file', sha256(Path(study.__file__).read_bytes()).hexdigest(), report['script'])
    train, dev = read_rows('train'), read_rows('dev')
    check('partitions', digest([train, dev]), report['inputs'])
    check('versions', [sklearn.__version__, report['calls'], report['generated']], [report['sklearn'], 280, 0])
    summary = dict(report=REPORT_HASH)
    models = None
    for label, rows in [('train', train), ('dev', dev)]:
        batch = []
        features, targets, families = [], [], []
        for row in rows:
            turns = row['turns']
            out = analyze_dialogue(turns, dict(mode='candidate', segment_consensus=True, state_subjects=True,
                                              subject_types=True, history_transfer='postposition'))
            frames = validate(out, turns, report['engine'])
            _, x = study.features(turns, out)
            votes = None
            if label == 'train':
                features.extend(x)
                gold = {tuple(e['predicate']) for e in row['gold']['events']}
                targets.extend(int(p in gold) for p in frames)
                families.extend([row['family']] * len(x))
            else:
                votes = {}
                if x:
                    encoded, learners = models
                    X = encoded.transform(x)
                    votes = dict(zip(frames, zip(*(m.predict_proba(X)[:, 1] for m in learners), strict=True), strict=True))
            batch.append((row, out, frames, decisions(turns, frames, votes)))
        if label == 'train':
            models = study.fit(features, targets, families)
            check('model inputs', [len(features), sum(targets), len(set(families)), len(models[0].vocabulary_)],
                  [report['training'][k] for k in ('frames', 'positives', 'families', 'columns')])
            data = dict(base=report['training']['profile'], **report['training']['structural'])
        else:
            data = report['arms']
        check(label+' arms', sorted(data), sorted(batch[0][-1]))
        summary[label] = {name: recount(batch, name, expected) for name, expected in data.items()}
    check('input integrity', digest([train, dev]), report['inputs'])
    return summary


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(verify(), sort_keys=True, indent=2))
