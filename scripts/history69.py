"""Train/dev-only counterfactuals for missed predicates with history evidence.

No consumers or writes. Rebuild role decisions for each rejected predicate and
score boundary pairs independently of the original (capped) predicate score.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import isfinite
from numbers import Real
from pathlib import Path
import platform
from time import process_time_ns

import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scripts import history65, research64
from scripts.history65 import base, h
from scripts.research58 import BASE, clauses_for
from s90_lanes.argument import spans, transfer57
from s90_lanes.joint import api as joint
from s90_lanes.joint.aspect import is_adverbial
from s90_lanes.predicate import consensus, fusion

ARMS = ('base', 'frame_only', 'vacant', 'local', 'anchored', 'adjacent',
        'extend', 'shared', 'pair', 'pair_null', 'pair_vacant',
        'paired', 'masked', 'agreement', 'fusion65', 'combined', 'joint65',
        'retain', 'absorbed', 'boundary_only', 'composed',
        'place_only', 'positive_peer', 'aligned')
ALIGNMENT = ('place_only', 'positive_peer', 'aligned')
FUSED = ('combined', 'fusion65', 'joint65', 'composed', *ALIGNMENT)


@dataclass(frozen=True)
class Frame:
    predicate: tuple
    clause: tuple
    chosen: tuple
    past: frozenset
    overlap: tuple
    zone: str
    gate: str
    alternative: bool
    protected: bool
    subject: bool
    adjacent: bool
    marked: bool
    x: dict
    origin_pair: tuple | None = None


def _shape(turns, p, features, chosen):
    """Use slot alignment, not utterance IDs, token identities or capped priors."""
    x = {k: v for k, v in features.items() if k != 'seed' and not k.startswith('origin:')}
    edges = {a['role']: tuple(a['span']) for a in chosen}
    t, start, end = p
    who = edges.get('actor', edges.get('experiencer'))
    subject = bool(who and who[0] == t and who[2] <= start)
    adjacent = subject and who[2] == start
    raw = turns[t]['text'].encode('utf-16-le')
    right = raw[2*end:].decode('utf-16-le')
    if subject and not adjacent:
        # Permit a contiguous time adjunct between subject and predicate.
        adjacent = edges.get('time') == (t, who[2], start)
    for role, s in edges.items():
        x[('before_' if s[0] < t else 'local_') + role] = 1
    marked = bool(fusion._SUFFIX.match(right) or spans.POST.match(right))
    x.update(local_subject=int(subject), adjacent=int(adjacent), postmarker=int(marked),
             gapless_marked=int(adjacent and marked))
    return subject, adjacent, marked, x


def describe(turns, out):
    """Check the exact joint rejection gate separately from geometric conflicts."""
    h.check_pool(turns, out)
    candidates = out['candidates']
    if (len(candidates) > fusion._LIMIT or
            max(Counter(c['predicate'][0] for c in candidates).values(), default=0) > fusion._PER_TURN):
        raise ValueError('predicate budget exceeded')
    slots = Counter(base.key(a)[:2] for a in out['argument_candidates'])
    if max(slots.values(), default=0) > base.link._LIMIT:
        raise ValueError('argument budget exceeded')
    live = {tuple(e['predicate']): e for e in out['events']}
    rejected = out['diagnostics']['rejected_predicates']
    refused = {tuple(r['predicate']): r for r in rejected}
    if (len(refused) != len(rejected) or live.keys() & refused.keys()
            or live.keys() | refused.keys() != {tuple(c['predicate']) for c in candidates}):
        raise ValueError('incomplete rejection trace')
    by_turn, pool = defaultdict(list), defaultdict(list)
    for q in live:
        by_turn[q[0]].append(q)
    for a in out['argument_candidates']:
        pool[tuple(a['predicate'])].append(a)
    edits = joint._speech_edits(turns)
    blocked = {i for i, item in enumerate(turns) if base.blocked(item['text'])} | edits.keys()
    blocked.update(q[0] for q, e in live.items() if base.veto(e))
    occupied = set(clauses_for(turns, out['events']))
    raw = [dict(span=c['predicate'], score=c['confidence'], evidence=c['evidence'],
                kind=c['kind']) for c in candidates]
    # Reconstruct the exact local pair, excluding transfer-generated options.
    # A matching label on the destination alone is not evidence of its origin.
    pairs = transfer57._pairs([t['text'].encode('utf-16-le') for t in turns],
                              [tuple(c['span']) for c in raw],
                              [a for a in out['argument_candidates'] if transfer57._SLOT not in a['evidence']])
    origins = {p: pair for pair, (p, _) in pairs.values()}
    result = {}
    for c, clause, features in zip(candidates, clauses_for(turns, candidates),
                                   h.vectors(turns, raw), strict=True):
        p = tuple(c['predicate'])
        t, start, _ = p
        if p in live:
            chosen, overlap, zone, gate = live[p]['arguments'], (), 'active', 'accepted'
        else:
            options = pool[p]
            edit = edits.get(t)
            if edit and start >= edit.cue_end:
                options = [a for a in options if a['span'][0] != t or a['span'][1] >= edit.cue_end]
            chosen, lost, _ = base.link.select_links(c, options)
            frame_score = joint._frame_confidence(c, chosen, lost)
            low = c['confidence'] < joint.PREDICATE_THRESHOLD
            weak = frame_score < joint.PREDICATE_THRESHOLD
            gate = 'both' if low and weak else 'predicate' if low else 'frame' if weak else 'adverbial'
            reason = 'adverbial_context' if gate == 'adverbial' else 'below_joint_threshold'
            if (refused[p]['reason'] != reason or refused[p]['confidence'] != round(frame_score, 6)
                    or gate == 'adverbial' and not is_adverbial(turns, p)):
                raise ValueError('joint replay drift')
            overlap = tuple(q for q in by_turn[t] if base.overlap(p, q))
            covered = any(base.overlap(p, a['span']) for q in by_turn[t] for a in live[q]['arguments'])
            zone = ('overlap' if overlap else 'covered' if covered
                    else 'peer' if clause in occupied else 'vacant')
        selected = tuple((a['role'], tuple(a['span'])) for a in chosen)
        past = frozenset((r, s) for r, s in selected if s[0] < t)
        oldest = min((s[0] for _, s in past), default=t)
        protected = (any(i in blocked for i in range(oldest, t+1))
                     or any(live[q]['memory_eligible'] or not live[q]['unresolved']
                            or live[q]['negated'] for q in overlap)
                     or is_adverbial(turns, p))
        result[p] = Frame(p, clause, selected, past, overlap, zone, gate,
                          consensus.ALT in c['evidence'], protected,
                          *_shape(turns, p, features, chosen), origin_pair=origins.get(p))
    return result


def fit(train, scenes, *, mask_links=False):
    """Within each training clause, contrast gold with NULL and overlapping errors.

    Use all predicate targets, including non-historical ones. Each pair gets
    both orientations. A tied alternative can never displace the incumbent.
    """
    samples, labels, weights = [], [], []
    counts = Counter()
    for row, scene in zip(train, scenes, strict=True):
        truth = {tuple(e['predicate']) for e in row['gold']['events']}
        groups = defaultdict(list)
        for f in scene.values():
            groups[f.clause].append(f)
        for group in groups.values():
            pairs = []
            for f in group:
                if f.predicate in truth:
                    pairs.append((f.x, {}, 'positive_null'))
                    for g in group:
                        if g.predicate not in truth and base.overlap(f.predicate, g.predicate):
                            pairs.append((f.x, g.x, 'overlapping'))
                else:
                    pairs.append(({}, f.x, 'null_negative'))
            for a, b, name in pairs:
                delta = {k: a.get(k, 0)-b.get(k, 0) for k in sorted(a.keys() | b.keys())}
                if mask_links:
                    delta = {k: v for k, v in delta.items() if not k.startswith(('local_', 'before_'))
                             and k not in ('adjacent', 'gapless_marked')}
                samples.extend([delta, {k: -v for k, v in delta.items()}])
                labels.extend([1, 0])
                weights.extend([1/len(pairs)] * 2)
                counts[name] += 1
    enc = DictVectorizer()
    model = LogisticRegression(fit_intercept=False, max_iter=500)
    model.fit(enc.fit_transform(samples), labels, sample_weight=weights)
    if model.n_iter_[0] >= model.max_iter:
        raise ValueError('pair training did not converge')
    coeff = dict(zip(enc.get_feature_names_out(), model.coef_[0].tolist(), strict=True))
    payload = json.dumps(coeff, sort_keys=True).encode()
    return coeff, dict(features=len(coeff), bytes=len(payload), sha256=sha256(payload).hexdigest(),
                       pairs=counts, supervision=base.digest([samples, labels, weights]))


def margins(scene, coeff):
    return {p: sum(coeff.get(k, 0.)*v for k, v in f.x.items()) for p, f in scene.items()}


def retained(scene, out, *, absorbed):
    """Reroute a disputed slot only with a second, already selected boundary witness.

    Keep the proposal floor and historical source offsets. The strict arm also
    requires a whole argument to become part of the compound predicate.
    """
    viable = {base.key(a) for a in out['argument_candidates'] if a['confidence'] > .5}
    groups = defaultdict(list)
    for p, f in scene.items():
        if f.zone != 'overlap' or f.protected or len(f.overlap) != 1 or not f.past:
            continue
        q, = f.overlap
        old = scene[q]
        if old.clause != f.clause or not (p[1] <= q[1] and q[2] <= p[2]):
            continue
        if absorbed and not any(s[0] == p[0] and p[1] <= s[1] and s[2] <= p[2]
                                for _, s in old.chosen):
            continue
        offers = [(r, s) for r, s in old.past - f.past
                  if (p, r, s) in viable and any(span == s for _, span in f.past)]
        if len(offers) != 1:
            continue
        r, s = offers[0]
        conflicts = {(role, span) for role, span in f.chosen
                     if base.link._SLOTS[role] == base.link._SLOTS[r] or base.overlap(s, span)}
        if not conflicts <= f.past:
            continue
        chosen = tuple(sorted((set(f.chosen) - conflicts) | {(r, s)}))
        groups[f.clause].append(replace(f, chosen=chosen, past=(f.past - conflicts) | {(r, s)}))
    return {items[0].predicate: items[0] for items in groups.values() if len(items) == 1}


def choose(scene, scores, arm, masked=None):
    """One change per clause. The active frame or NULL wins any tie."""
    def valid(votes):
        return (votes is not None and scene.keys() == votes.keys()
                and all(isinstance(v, Real) and not isinstance(v, bool) and isfinite(v)
                        for v in votes.values()))

    if arm not in ARMS or not valid(scores):
        raise ValueError('invalid comparison')
    if arm in ('masked', 'agreement'):
        if not valid(masked):
            raise ValueError('missing predicate-only comparison')
        if arm == 'masked':
            scores = masked
        else:
            # Both complete competitions must independently choose the same
            # winner over NULL, the incumbent and every other alternative.
            shortlist = set(choose(scene, masked, 'paired'))
            return [p for p in choose(scene, scores, 'paired') if p in shortlist]
    options = defaultdict(list)
    for p, f in scene.items():
        if not f.past or f.protected or f.zone == 'active':
            continue
        if f.zone == 'overlap' and len(f.overlap) == 1:
            old = scene[f.overlap[0]]
            if old.clause != f.clause:
                continue
            q = old.predicate
            extended = p[1] <= q[1] and p[2] >= q[2]
            stable = old.past and old.past <= f.past
            if (arm == 'extend' and extended or arm == 'shared' and extended and stable
                    or arm == 'pair' and scores[p] > scores[q]
                    or arm in ('pair_null', 'paired', 'masked')
                    and scores[p] > max(0., scores[q])):
                options[f.clause].append(p)
        elif (arm == 'frame_only' and f.gate == 'predicate'
              or arm == 'vacant' and f.zone == 'vacant'
              or arm in ('pair_vacant', 'paired', 'masked') and f.zone == 'vacant' and scores[p] > 0.
              or arm == 'local' and f.zone == 'vacant' and f.subject
              or arm in ('anchored', 'combined') and f.zone == 'vacant' and f.adjacent and f.marked
              or arm in ('adjacent', 'joint65', 'composed') and f.zone in ('peer', 'vacant') and f.adjacent and f.marked):
            if not f.overlap:
                options[f.clause].append(p)
    picks = []
    for group in options.values():
        if len(group) == 1:
            picks.append(group[0])
        elif arm in ('pair', 'pair_null', 'pair_vacant', 'paired', 'masked'):
            high = max(scores[p] for p in group)
            best = [p for p in group if scores[p] == high]
            if len(best) == 1:
                picks.append(best[0])
    return picks


def align_places(out, prior, scene, picks, arm):
    """Compare a shared theme alone to one-hop support from an adjacent clause.

    A zero-score reserved localizer cannot win the ordinary interval decoder.
    Keep its original score and offsets in the pool. Here we test only a role
    hypothesis on a newly recovered, unasserted frame, never copy polarity.
    """
    if arm not in ALIGNMENT:
        raise ValueError('invalid alignment')
    if not picks:
        return {}
    offered = {base.key(a): a for a in out['argument_candidates']}
    available = {base.key(a): a for a in prior['argument_candidates']}
    live = {tuple(e['predicate']): e for e in prior['events']}
    clauses = defaultdict(list)
    origins = set()
    negative = set()
    displaced = {q for p in picks for q in scene[p].overlap}
    for e in out['events']:
        q = tuple(e['predicate'])
        clauses[scene[q].clause].append(e)
        if e['negated']:
            negative.add(q[0])
        pair = scene[q].origin_pair
        if (pair and q not in displaced and live.get(q) == e and not base.veto(e)
                and history65.roles(e).get('theme') == pair[1]):
            origins.add(pair)
    edits = {}
    for p in picks:
        f = scene[p]
        t, c = f.clause
        roles = dict(f.chosen)
        theme = roles.get('theme')
        if (f.zone != 'vacant' or f.protected or not f.adjacent or not f.marked
                or not theme or theme[0] != t-1 or t-1 in negative or 'location' in roles):
            continue
        places = [s for (target, role, s), option in offered.items()
                  if target == p and role == 'location' and s[0] == t-1
                  and option['confidence'] == 0.
                  and {transfer57._LOCATION, transfer57._SHARED, 'origin56:unsupported'}
                  <= set(option['evidence']) and not any(base.overlap(s, x) for x in roles.values())]
        if len(places) != 1:
            continue
        place, = places
        key = p, 'location', place
        if (place, theme) not in origins or offered[key] != available.get(key):
            continue
        if arm != 'place_only':
            peers = clauses[t, c-1] + clauses[t, c+1]
            if len(peers) != 1:
                continue
            donor, = peers
            q = tuple(donor['predicate'])
            old = history65.roles(donor)
            if (q in displaced or base.veto(donor) or live.get(q) != donor
                    or arm == 'positive_peer' and donor['negated']
                    or not scene[q].subject or old.get('theme') != theme or old.get('location') != place):
                continue
            proof = offered.get((q, 'location', place))
            if (not proof or proof['confidence'] <= .5 or proof != available.get((q, 'location', place))
                    or not {transfer57._LOCATION, transfer57._SHARED, 'origin56:locative-complement'}
                    <= set(proof['evidence'])):
                continue
        role = ('location', place)
        edits[p] = replace(f, chosen=f.chosen + (role,), past=f.past | {role})
    return edits


def compare(out, prior, scene, scores, arm):
    strategy = 'composed' if arm in ALIGNMENT else arm
    picks = choose(scene, scores['joint'], strategy, scores['masked'])
    if strategy in ('retain', 'absorbed', 'boundary_only', 'composed'):
        edits = retained(scene, out, absorbed=strategy != 'retain')
        # Abstain where adding a peer and replacing a boundary would compete.
        clash = {scene[p].clause for p in picks} & {f.clause for f in edits.values()}
        picks = [p for p in picks + list(edits) if scene[p].clause not in clash]
        if strategy != 'boundary_only':
            scene = scene | edits
        if arm in FUSED:
            live = {tuple(e['predicate']): e for e in prior['events']}
            # Fusion65 may already have corrected the role that justified the
            # repair. A witness must still exist when displacing its frame.
            picks = [p for p in picks if all(history65.roles(live[q]) == dict(scene[q].chosen)
                                              for q in scene[p].overlap)]
    if arm in ALIGNMENT:
        scene = scene | align_places(out, prior, scene, picks, arm)
    return project(prior if arm in FUSED else out, scene, picks)


def project(out, scene, picks):
    """Development scoring projection. New events have no claim, source or write right."""
    live = {tuple(e['predicate']): e for e in out['events']}
    taken = set()
    for p in picks:
        if p not in scene or scene[p].predicate != p:
            raise ValueError('unknown replacement')
        f = scene[p]
        if (f.past != frozenset((r, s) for r, s in f.chosen if s[0] < p[0])
                or f.protected or not f.past or f.zone == 'active' or len(f.overlap) > 1 or f.clause in taken
                or {q for q in live if base.overlap(q, p)} != set(f.overlap)):
            raise ValueError('invalid replacement')
        occupied = [p]
        slots = set()
        for r, s in f.chosen:
            slot = base.link._SLOTS[r]
            if (slot in slots or not 0 <= p[0] - s[0] <= base.link._WINDOW
                    or any(base.overlap(s, x) for x in occupied)):
                raise ValueError('conflicting replacement roles')
            occupied.append(s)
            slots.add(slot)
        taken.add(f.clause)
        for q in f.overlap:
            prior = live.pop(q)
            if prior['memory_eligible'] or not prior['unresolved'] or base.veto(prior) or prior['negated']:
                raise ValueError('protected incumbent')
            if history65.roles(prior) != dict(scene[q].chosen):
                raise ValueError('stale incumbent roles')
        live[p] = dict(predicate=list(p), status='unknown', factuality='unknown',
                       source='unknown', memory_eligible=False, unresolved=True,
                       arguments=[dict(role=r, span=list(s)) for r, s in f.chosen])
    events = list(live.values())
    triples = [dict(predicate=e['predicate'], role=a['role'], span=a['span'])
               for e in events for a in e['arguments']]
    if not set(map(base.key, triples)) <= set(map(base.key, out['argument_candidates'])):
        raise ValueError('unoffered link')
    return dict(events=events, triples=triples, candidates=out['candidates'],
                argument_candidates=out['argument_candidates'])


def opportunities(rows, outputs, scenes):
    """Mutually exclusive ceilings, counted by history edge, not by predicate."""
    groups = defaultdict(Counter)
    families = set()
    for row, out, scene in zip(rows, outputs, scenes, strict=True):
        truth = base.history(base.gold(row))
        pool = {base.key(a): a['confidence'] for a in out['argument_candidates']}
        for p, role, s in truth & pool.keys():
            f = scene[p]
            if f.zone == 'active':
                continue
            families.add(row['family'])
            chosen = dict(f.chosen)
            reason = ('selected' if (role, s) in f.past else 'below_floor' if pool[p, role, s] <= .5
                      else 'occupied' if any(base.link._SLOTS[r] == base.link._SLOTS[role] for r in chosen)
                      else 'other_slot' if s in chosen.values() else 'empty')
            level = ('blocked_' if f.protected else 'available_') + reason
            for key in ('total', f.zone, 'gate_' + f.gate):
                groups[key].update([level, 'n'])
                groups[key]['alternative'] += int(f.alternative)
    diagnostic = base.diagnose(rows, outputs)
    if diagnostic['missed']['rejected_in'] != groups['total']['n']:
        raise ValueError('unaccounted history rejection')
    return dict(diagnostic, rejected=groups, affected_families=len(families))


def summarize(rows, outputs, views):
    # Pure boundary comparisons use the original pool. Fusion65 independently
    # accounts for its capped slot changes before we compare final decisions.
    reference = [dict(old, argument_candidates=view['argument_candidates'])
                 for old, view in zip(outputs, views, strict=True)]
    result = h.summarize(rows, reference, views)
    score = base.score_all(rows, views)
    for key in ('predicate_hit', 'predicate_predicted', 'predicate_gold', 'predicate_candidate_recall',
                'predicate_precision', 'predicate_recall', 'predicate_candidate_precision', 'candidate_pool_per_turn',
                'source_span_accuracy', 'negated_accuracy', 'quoted_accuracy', 'hypothetical_accuracy',
                'negated_f1', 'quoted_f1', 'hypothetical_f1', 'attribute_misses', 'negated_coverage',
                'quoted_coverage', 'hypothetical_coverage', 'argument_oracle_hit', 'argument_oracle_gold',
                'negative_accuracy', 'by_role',
                'argument_oracle_coverage', 'role_precision', 'role_recall', 'historical_wrong_reference_rate',
                'complete_event_accuracy', 'source_accuracy', 'turn_accuracy', 'refusal_rate', 'role_misses'):
        result['metrics'][key] = score[key]
    edits, joint = Counter(), Counter()
    for row, old, view in zip(rows, outputs, views, strict=True):
        if view['candidates'] != old['candidates']:
            raise ValueError('predicate pool changed')
        gold = {tuple(e['predicate']): e for e in row['gold']['events']}
        before, after = ({tuple(e['predicate']): e for e in v['events']} for v in (old, view))
        added, dropped = after.keys() - before.keys(), before.keys() - after.keys()
        edits.update(added=len(added), removed=len(dropped), gained=len(added & gold.keys()),
                     lost=len(dropped & gold.keys()))
        for p in added:
            e = after[p]
            if (e['status'] != 'unknown' or e['source'] != 'unknown' or not e['unresolved']
                    or e['memory_eligible'] or e['factuality'] != 'unknown'):
                raise ValueError('unexpected claim')
        for p, target in gold.items():
            a = p in before and research64.joint_match(before[p], target)
            b = p in after and research64.joint_match(after[p], target)
            joint.update(targets=1, before=int(a), after=int(b), lost=int(a and not b), gained=int(b and not a))
    return dict(result, predicates=edits, joint=joint)


def study(rows, split, models):
    if split not in ('train', 'dev'):
        raise ValueError('only train/dev')
    outputs, decode = h.infer([row['turns'] for row in rows], split)
    fingerprint = base.digest(outputs)
    scenes, setup = [], []
    for row, out in zip(rows, outputs, strict=True):
        start = process_time_ns()
        scenes.append(describe(row['turns'], out))
        setup.append(process_time_ns() - start)
    fits = {}
    if split == 'train':
        for key in ('joint', 'masked'):
            start = process_time_ns()
            models[key], record = fit(rows, scenes, mask_links=key == 'masked')
            fits[key] = dict(record, fit_cpu_ms=round((process_time_ns()-start)/1e6, 3))
    times, trials = defaultdict(list), defaultdict(list)
    for i, (row, out, scene) in enumerate(zip(rows, outputs, scenes, strict=True)):
        turns = row['turns']
        scores = {}
        for key, model in models.items():
            start = process_time_ns()
            scores[key] = margins(scene, model)
            times[key].append(process_time_ns()-start)
        start = process_time_ns()
        options = history65.proposals(turns, out, dyad=frozenset(('A', 'B')))
        swaps = research64.describe(turns, out)[2]
        prior = history65.project(history65.history63.project(out, swaps), options,
                                  history65.decide(options, 'fusion'))
        # history65 strips audit fields even on unchanged frames. Retain the
        # original record when every role, span and status stayed the same.
        for j, (before, after) in enumerate(zip(out['events'], prior['events'], strict=True)):
            if before['predicate'] != after['predicate']:
                raise ValueError('unexpected prior predicate change')
            if history65.roles(before) == history65.roles(after):
                if any(before.get(k) != v for k, v in after.items() if k != 'arguments'):
                    raise ValueError('unexpected prior claim change')
                prior['events'][j] = before
        times['prepare65'].append(process_time_ns()-start)
        offset = i % len(ARMS)
        for arm in ARMS[offset:]+ARMS[:offset]:
            start = process_time_ns()
            # Never use a projected argument as a new predicate witness.
            trials[arm].append(compare(out, prior, scene, scores, arm))
            times[arm].append(process_time_ns()-start)
    if base.digest(outputs) != fingerprint or base.signature(trials['base']) != base.SIGNATURE[split]:
        raise ValueError('mutated decoder input')
    provenance = history65.profile(rows, outputs, trials['fusion65'])
    for arm in ARMS:
        source = trials['fusion65'] if arm in FUSED else outputs
        if arm != 'fusion65' and any(out['argument_candidates'] != trial['argument_candidates']
                                    for out, trial in zip(source, trials[arm], strict=True)):
            raise ValueError('unexpected pool change')
    return dict(families=len({r['family'] for r in rows}), calls=len(rows), decode_cpu=decode, training=fits,
                fusion65_pool=provenance['delta'],
                diagnosis=opportunities(rows, outputs, scenes), describe_cpu=base.cpu(setup),
                shared_cpu={k: base.cpu(times[k]) for k in ('joint', 'masked', 'prepare65')},
                arms={k: dict(summarize(rows, outputs, trials[k]), project_cpu=base.cpu(times[k])) for k in ARMS})


def run():
    data = base.datasets()
    research64.check_partitions(data)
    models = {}
    report = {k: study(rows, k, models) for k, rows in zip(('train', 'dev'), data, strict=True)}
    if base.digest(data) != base.INPUTS:
        raise ValueError('changed train/dev inputs')
    return dict(report, route=BASE, engine='s90-engine/1.14.0', inputs=base.INPUTS,
                script=sha256(Path(__file__).read_bytes()).hexdigest(), generated=0,
                python=platform.python_version(), sklearn=sklearn.__version__, peak_kib=base.peak_rss_kib())


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
