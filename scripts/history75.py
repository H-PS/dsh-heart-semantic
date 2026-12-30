"""Train/dev only. Compare overlapping history frames against proposition evidence.

These are scorer projections. No mutable consumer view, memory grant or new
antecedent can be emitted. A narrator's cue remains in the evidence even when
a duplicate predicate is folded into an embedded negative answer.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
from time import perf_counter_ns, process_time_ns

from threadpoolctl import threadpool_limits

from scripts import history61 as h, research64
from scripts.audit_hist72 import inspect, roles
from s90_integrated.schema import validate_span, validate_turns
from s90_lanes.argument import transfer57
from s90_lanes.joint import modality
from s90_lanes.integration import api, peer73
from s90_lanes.joint import api as joint

DYAD = frozenset(('A', 'B'))
ARMS = ('peer', 'longest', 'cue', 'strip', 'cue_strip', 'fold', 'question', 'anchored')
FOLD = frozenset(('fold', 'question', 'anchored'))
STRIP = frozenset(('strip', 'cue_strip'))
PEER_SIGNATURE = dict(train='160629714e79d8b8117e335995d9305d6147ace43c11470c11e4cc996ed45037',
                      dev='928e6c338c73b2ed58df4a0baafcda45dc97d3d22a0b8c710328b061673d43f3')
SEPARATOR = re.compile(r'[ \t　]*[，,：:]?[ \t　]*')
END = re.compile(r'[ \t　。！!\.]*')
FIELDS = ('negated', 'quoted', 'hypothetical')
METRICS = ('predicate_hit', 'predicate_predicted', 'predicate_gold', 'predicate_precision',
           'predicate_recall', 'predicate_f1', 'predicate_candidate_recall', 'predicate_candidate_precision',
           'candidate_pool_per_turn', 'argument_oracle_coverage', 'role_hit', 'role_predicted', 'role_gold',
           'role_precision', 'role_recall', 'role_misses', 'attribute_misses', 'by_role',
           'role_f1', 'historical_role_hit', 'historical_role_predicted', 'historical_role_gold',
           'historical_role_precision', 'historical_role_recall', 'historical_wrong_reference_rate',
           'historical_role_f1', 'complete_event_accuracy', 'strict_complete_event_accuracy',
           'factuality_accuracy', 'matched_status_accuracy', 'source_accuracy', 'source_span_accuracy', 'turn_accuracy',
           'negated_f1', 'quoted_f1', 'hypothetical_f1', 'negative_accuracy', 'refusal_rate')


@dataclass(frozen=True)
class Offer:
    old: tuple
    new: tuple
    operator: tuple | None
    is_answer: bool
    anchored: bool


def _open(e):
    return (e['memory_eligible'] is False and e['unresolved'] is True and e['status'] == 'unknown'
            and not e['hypothetical'] and not h.revised(e))


def _match(turns, e, candidate, options):
    """Same authorities, original role assignments and independent polarity evidence."""
    p = candidate['predicate']
    chosen = h.link.select_links(candidate, options)[0]
    if frozenset((a['role'], tuple(a['span'])) for a in chosen) != roles(e):
        return False
    fact = joint._factuality(turns, p, {'events': []})
    # A displaced edge cannot bypass the scoped decoder's claim restrictions.
    fact = transfer57.guard_claim(fact, transfer57.requires_support(candidate, options, chosen))
    modality.restrict(turns, p, fact, peer73._CONFIG['modality'])
    attr = e['attribution']
    if (attr['cues'] != fact['cues'] or attr['claim_source'] != fact['source']
            or attr['claim_factuality'] != fact['factuality'] or 'contrast' in attr):
        return False
    joint._dialogue_policy(turns, p, chosen, fact, None)
    return (not fact['memory_eligible'] and fact['reason'] == attr['reason'] and all(fact[k] == e.get(k)
            for k in ('factuality', 'source', 'source_span'))
            and all(fact['scope'][k] == e[k] for k in FIELDS)
            and fact['scope']['evidence'] == e['attribution']['evidence'])


def _wrapper(turns, event, p, group):
    """A report must be a uniquely witnessed carrier with no local role."""
    attribution = event['attribution']
    evidence = attribution['evidence']
    if (event['source'] != 'reported' or not event.get('source_span')
            or not event['negated'] or not event['quoted'] or event['kind'] != 'ellipsis'
            or evidence['negated'] != [list(p)] or len(evidence['quoted']) != 1
            or attribution['cues']['question'] or attribution['cues']['double_negation']):
        return None
    raw = turns[p[0]]['text'].encode('utf-16-le')
    left = tuple(validate_span(evidence['quoted'][0], turns))
    source = validate_span(event['source_span'], turns)
    wrapper = group.get(left)
    if (len(group) != 2 or not wrapper or not _open(wrapper) or wrapper['source'] != 'speaker'
            or wrapper['negated'] or wrapper['quoted'] or roles(wrapper) != roles(event)
            or source[0] != left[0] or left[0] != p[0] or left[2] > p[1] or source[2] > left[1]
            or not END.fullmatch(raw[2*p[2]:].decode('utf-16-le'))):
        return None
    return left


def _anchored(turns, event, p, carrier):
    """Do not absorb an unanalysed word between source, reporting verb and answer."""
    raw = turns[p[0]]['text'].encode('utf-16-le')
    _, a, b = event['source_span']
    prefix = raw[:2*a].decode('utf-16-le')
    before = raw[2*b:2*carrier[1]].decode('utf-16-le')
    between = raw[2*carrier[2]:2*p[1]].decode('utf-16-le')
    return (not any(c.isalnum() for c in prefix) and not before.strip()
            and SEPARATOR.fullmatch(between) is not None)


def _answers(turns, t, prior, current):
    """Attest the whole row of arguments at an independent, adjacent question."""
    if not t or turns[t]['speaker'] == turns[t-1]['speaker'] or len(prior) != 1:
        return False
    e, = prior.values()
    return (not e['negated'] and not h.veto(e) and e['attribution']['cues']['question']
            and not e['attribution']['cues']['rhetorical']
            and roles(current) <= roles(e)
            and any(r == 'theme' and s[0] == t-1 for r, s in roles(current)))


def _check_proposal(item, kind):
    score = item.get('confidence')
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError('invalid ' + kind + ' score')
    evidence = item.get('evidence')
    if (type(evidence) is not list or not evidence
            or any(type(label) is not str or not label.strip() for label in evidence)):
        raise ValueError('invalid ' + kind + ' evidence')


def graph(turns, view, dyad):
    """Enumerate extensions. Only original evidence before the target may support one."""
    if dyad is None:
        return []
    if type(dyad) is not frozenset or len(dyad) != 2 or any(type(s) is not str or not s.strip() for s in dyad):
        raise ValueError('invalid dyad')
    turns = validate_turns(turns)
    end = next((i for i, t in enumerate(turns) if t['speaker'] not in dyad), len(turns))
    diag = view['diagnostics']
    if (diag['policy'] != peer73.POLICY or diag['read_only'] is not True
            or diag['features'] != sorted(peer73.FEATURES)
            or type(diag['binding_end']) is not int or diag['binding_end'] != end):
        raise ValueError('inconsistent peer binding')
    live, candidates, args = defaultdict(dict), defaultdict(dict), defaultdict(list)
    for e in view['events']:
        p = tuple(validate_span(e['predicate'], turns))
        if p in live[p[0]]:
            raise ValueError('duplicate predicate decision')
        live[p[0]][p] = e
    for c in view['candidates']:
        p = tuple(validate_span(c['predicate'], turns))
        if p in candidates[p[0]]:
            raise ValueError('duplicate predicate proposal')
        _check_proposal(c, 'predicate')
        candidates[p[0]][p] = c
    for a in view['argument_candidates']:
        _check_proposal(a, 'argument')
        args[tuple(a['predicate'])].append(a)
    # Validate every witness before selection, including the losing alternatives.
    inspect(turns, view, view)
    revised = {tuple(x['predicate']) for x in view['diagnostics']['changes']}
    # An indirect target is exceptional only with an exact reporting edge.
    # An earlier report remains an attribution barrier for all projections.
    indirect = {t for t in range(end) if h.state._indirect(turns[t]['text'])}
    denied = {t for t in range(end) if h.state._is_correction(turns[t]['text'])
              or h.state._turn_has(turns[t]['text'], h.state.SWITCH_CUES + h.state.CANCEL_CUES)
              or any(h.revised(e) or e['hypothetical'] or p in revised for p, e in live[t].items())}
    offers = []
    for t in range(1, end):
        for q, e in live[t].items():
            prior = roles(e)
            if not prior or not _open(e) or any(s[0] >= t for _, s in prior):
                continue
            start = min(s[0] for _, s in prior)
            if (t-start > h.link._WINDOW or denied.intersection(range(start, t+1))
                    or indirect.intersection(range(start, t))
                    or any(h.veto(prev) for i in range(start, t) for prev in live[i].values())):
                continue
            for p, c in candidates[t].items():
                if (p in live[t] or p[1] > q[1] or q[2] > p[2]
                        or any(h.overlap(p, z) for z in live[t] if z != q)
                        or not _match(turns, e, c, args[p])):
                    continue
                carrier = _wrapper(turns, e, p, live[t])
                if t in indirect and not carrier:
                    continue
                answer = bool(carrier and _answers(turns, t, live[t-1], e))
                offers.append(Offer(q, p, carrier, answer, answer and _anchored(turns, e, p, carrier)))
    return offers


def select(offers, arm):
    """No generation from previous edits. Resolve conflicts simultaneously."""
    if arm not in ARMS:
        raise ValueError('invalid study arm')
    if arm == 'peer':
        return []
    groups = defaultdict(list)
    for x in offers:
        if arm == 'longest' or (x.operator and (arm != 'question' or x.is_answer)
                                and (arm != 'anchored' or x.anchored)):
            groups[x.old].append(x)
    unique = []
    for group in groups.values():
        top = max(x.new[2] - x.new[1] for x in group)
        tied = [x for x in group if x.new[2] - x.new[1] == top]
        if len(tied) == 1:
            unique.extend(tied)
    # A conflict is local to a turn. Avoid a quadratic walk over the transcript.
    per_turn = defaultdict(list)
    for x in unique:
        per_turn[x.new[0]].append(x)
    return [x for x in unique if not any(y is not x and
            (h.overlap(x.new, y.new) or x.operator and x.operator in (y.old, y.operator)
             or y.operator == x.old) for y in per_turn[x.new[0]])]


def project(turns, view, offers, arm, *, dyad):
    """Scorer-only view retaining all proposals, including displaced boundaries."""
    edits = select(offers, arm)
    if edits != select(graph(turns, view, dyad), arm):
        raise ValueError('stale or unsupported edit')
    events = {tuple(e['predicate']): e for e in view['events']}
    candidates = {tuple(c['predicate']): c for c in view['candidates']}
    for x in edits:
        original = events[x.old]
        if not _open(original) or x.new in events or x.new not in candidates:
            raise ValueError('unavailable replacement')
        if arm != 'strip':
            del events[x.old]
            # Do not reuse scores or lexical labels tied to the original boundary.
            changed = {k: deepcopy(original[k]) for k in (*FIELDS, 'source', 'source_span', 'factuality',
                                                          'attribution') if k in original}
            events[x.new] = dict(changed, predicate=list(x.new),
                                 arguments=[dict(role=r, span=list(s)) for r, s in sorted(roles(original))],
                                 unresolved=True, status='unknown', memory_eligible=False)
        if arm in FOLD | STRIP:
            wrapper = events.pop(x.operator)
            if not _open(wrapper) or roles(original) != roles(wrapper):
                raise ValueError('unavailable operator')
            if arm in STRIP:
                events[x.operator] = dict(wrapper, arguments=[])
    ordered = [events[p] for p in sorted(events)] if edits else list(events.values())
    triples = [dict(predicate=e['predicate'], role=a['role'], span=a['span'])
               for e in ordered for a in e['arguments']]
    return deepcopy(dict(events=ordered, triples=triples, candidates=view['candidates'],
                         argument_candidates=view['argument_candidates']))


def audit(row, before, after, picks, arm):
    """Check geometry, provenance, all non-participants, original pool and actual deltas."""
    turns = row['turns']
    if select(graph(turns, before, DYAD), arm) != picks:
        raise ValueError('unwitnessed edit')
    if (set(after) != {'events', 'triples', 'argument_candidates', 'candidates'}
            or before['argument_candidates'] != after['argument_candidates']
            or before['candidates'] != after['candidates']):
        raise ValueError('pool drift')
    a = inspect(turns, before, before)[0]
    b = inspect(turns, after, after)[0]
    source = {tuple(e['predicate']): e for e in before['events']}
    selected = {tuple(e['predicate']): e for e in after['events']}
    changed = {p for p in source.keys() | selected.keys() if source.get(p) != selected.get(p)}
    expected = set()
    for x in picks:
        e = source[x.old]
        if arm != 'strip':
            expected.update((x.old, x.new))
            new = selected[x.new]
            if (x.old in selected or not _open(new) or roles(new) != roles(e)
                    or set(new) - {'predicate', 'arguments', 'unresolved', 'memory_eligible', 'status',
                                   'source', 'source_span', 'factuality', 'attribution', *FIELDS}
                    or any(set(a) != {'role', 'span'} for a in new['arguments'])
                    or any(e.get(k) != new.get(k) for k in
                    ('source', 'source_span', 'factuality', *FIELDS, 'attribution'))):
                raise ValueError('unsupported projection')
        if arm in FOLD | STRIP:
            expected.add(x.operator)
            if (arm in FOLD and x.operator in selected
                    or arm in STRIP and selected[x.operator] != dict(source[x.operator], arguments=[])):
                raise ValueError('incorrect operator edit')
        if x.operator and x.old not in selected and not selected[x.new]['quoted']:
            raise ValueError('lost quotation')
    if changed != expected or any(not _open(source[p]) for p in changed & source.keys()):
        raise ValueError('untracked or protected edit')
    gold = h.gold(row)
    truth = {tuple(e['predicate']): e for e in row['gold']['events']}
    hits = []
    for view in (source, selected):
        hits.append({p for p in truth.keys() & view.keys() if research64.joint_match(view[p], truth[p])})
    return Counter(gained=len((b-a) & gold), lost=len((a-b) & gold), added_fp=len(b-a-gold),
                   removed_fp=len(a-b-gold), before=len(a & gold), support=len(a)+len(gold),
                   net=len(b)-len(a), joint_before=len(hits[0]), joint_after=len(hits[1]),
                   edits=len(picks), old_predicates_lost=len((source.keys()-selected.keys()) & truth.keys()))


def report(rows, baseline, views, proposals, arm):
    totals, families = Counter(), defaultdict(Counter)
    for row, old, out, options in zip(rows, baseline, views, proposals, strict=True):
        counts = audit(row, old, out, select(options, arm), arm)
        totals.update(counts)
        families[row['family']].update(counts)
    loo = []
    for family in families.values():
        c = Counter({k: totals[k]-family[k] for k in totals})
        if c['support'] and c['support'] + c['net']:
            loo.append(2*(c['before'] + c['gained'] - c['lost'])/(c['support'] + c['net'])
                       - 2*c['before']/c['support'])
    scores = h.score_all(rows, views)
    diagnostic = h.diagnose(rows, views)
    if (totals['before'] + totals['gained'] - totals['lost'] != scores['role_hit']
            or totals['support'] + totals['net'] != scores['role_gold'] + scores['role_predicted']
            or diagnostic['bounds']['hits'] != scores['historical_role_hit']
            or diagnostic['missed'].total() + scores['historical_role_hit'] != scores['historical_role_gold']
            or diagnostic['spurious'].total() + scores['historical_role_hit'] != scores['historical_role_predicted']):
        raise ValueError('unexpected role counts')
    return dict(metrics={k: scores[k] for k in METRICS}, delta=totals,
                daily={name: summary['role_f1'] for name, summary in scores['by_domain'].items()},
                family={key: value for key, value in families.items() if value['edits']},
                diagnose=diagnostic, signature=h.signature(views),
                leave_one_family_out_delta=[round(f(loo), 6) for f in (min, max)] if loo else [])


def study(rows, split):
    timings, trials = defaultdict(list), defaultdict(list)
    def timed(key, fn, *args, **kw):
        before, start = perf_counter_ns(), process_time_ns()
        out = fn(*args, **kw)
        timings[key].append((process_time_ns()-start, perf_counter_ns()-before))
        return out

    baseline, proposals = [], []
    for i, row in enumerate(rows):
        turns = row['turns']
        out = timed('engine', api.analyze_dialogue, turns, dict(peer73._CONFIG))
        h.check_route(out)
        prior = timed('projection', peer73.project, turns, out, dyad=DYAD)
        baseline.append(prior)
        original = h.digest(prior)
        options = timed('graph', graph, turns, prior, DYAD)
        proposals.append(options)
        offset = i % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            trials[arm].append(timed(arm, project, turns, prior, options, arm, dyad=DYAD))
        if h.digest(prior) != original:
            raise ValueError('mutated projection')
    if (h.signature(baseline) != PEER_SIGNATURE[split]
            or h.signature(trials['peer']) != PEER_SIGNATURE[split]):
        raise ValueError('peer decisions changed')
    times = {k: dict(cpu=h.cpu([a for a, b in v]), wall=h.cpu([b for a, b in v]))
             for k, v in timings.items()}
    return dict(arms={arm: report(rows, baseline, trials[arm], proposals, arm) for arm in ARMS},
                costs=times, families=len({r['family'] for r in rows}), decode_calls=len(rows))


def run():
    data = h.datasets()
    research64.check_partitions(data)
    results = {name: study(rows, name) for name, rows in zip(('train', 'dev'), data, strict=True)}
    if h.digest(data) != h.INPUTS:
        raise ValueError('partition mutation')
    files = map(Path, (__file__, api.__file__, peer73.__file__, joint.__file__))
    return dict(results, inputs=h.INPUTS, files={p.name if p.name != 'api.py' else p.parent.name:
                sha256(p.read_bytes()).hexdigest() for p in files},
                generated=0, engine='s90-engine/1.16.0', config=peer73._CONFIG,
                python=platform.python_version(), peak_kib=h.peak_rss_kib())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(run(), sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2))
