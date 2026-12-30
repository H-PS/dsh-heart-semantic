"""Exact slot/interval bounds and fixed-link probes after HISTORY52 guard on dev.

No scores are modified. Gold is used only by the post-hoc counter and by a
separate eligibility probe that never reaches the decoder or its state.
"""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import process_time_ns

from scripts import history51_support as study
from scripts.history51_support import old, prior
from s90_integrated.schema import ROLES
from s90_lanes.argument import link

BASE = study.SNAPSHOT.parent / 'HISTORY52-dev.json'
SHA = 'e7cb1bfd24ce643417b15f3be3415406681e4b723fb6a29e5cd55b50e370a436'


def historical(edge):
    return edge[0][0] > edge[2][0]


def slot(edge):
    return edge[0], link._SLOTS[edge[1]]


def overlaps(a, b):
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def compatible(a, b):
    return a[0] != b[0] or (slot(a) != slot(b) and not overlaps(a[2], b[2]))


def maximum(options, fixed=()):
    """One predicate only. At most nine gold edges. Reject overlapping or shared slots."""
    options, fixed = tuple(options), tuple(fixed)
    if not {x[1] for x in options} <= set(ROLES) or len({x[1] for x in options}) != len(options):
        raise ValueError('expected at most one gold edge per role')
    if len({edge[0] for edge in (*options, *fixed)}) > 1:
        raise ValueError('mixed predicates')
    if not all(compatible(a, b) for a, b in combinations(fixed, 2)):
        raise ValueError('incompatible fixed edges')
    allowed = [edge for edge in options if all(compatible(edge, x) for x in fixed)]
    for n in range(len(allowed), 0, -1):
        if any(all(compatible(a, b) for a, b in combinations(group, 2))
               for group in combinations(allowed, n)):
            return n
    return 0


def bounds(truth, pool, emitted, chosen):
    """The two maxima are separate objectives, not necessarily jointly attainable."""
    available = defaultdict(list)
    fixed = defaultdict(list)
    for edge in pool & truth:
        available[edge[0]].append(edge)
    for edge in emitted:
        if not historical(edge):
            fixed[edge[0]].append(edge)
    result = Counter(dict.fromkeys(('pool', 'history_pool', 'all_roles', 'all_history',
                                    'selected_roles', 'selected_history', 'keep_local'), 0))
    for p, group in available.items():
        history = [edge for edge in group if historical(edge)]
        result.update(pool=len(group), history_pool=len(history),
                      all_roles=maximum(group), all_history=maximum(history))
        if p in chosen:
            result.update(selected_roles=maximum(group), selected_history=maximum(history),
                          keep_local=maximum(history, fixed[p]))
    return result


def relation(wanted, candidates):
    """Boundary diagnostics only. Do not identify referents by surface equality."""
    variants = [s for s in candidates if overlaps(wanted, s)]
    if wanted in variants:
        return 'exact'
    if any((s[1] <= wanted[1] and wanted[2] <= s[2]) or
           (wanted[1] <= s[1] and s[2] <= wanted[2]) for s in variants):
        return 'nested'
    return 'crossing' if variants else 'disjoint'


def lost_choice(edge, emitted):
    rival = next((x for x in emitted if slot(x) == slot(edge)), None)
    if rival is None:
        return 'vacant_overlap' if any(not compatible(edge, x) for x in emitted) else 'vacant'
    if not historical(rival):
        return 'local'
    if edge[2][0] != rival[2][0]:
        return 'history:wrong_turn'
    if edge[1] != rival[1]:
        return 'history:wrong_role'
    return 'history:' + relation(edge[2], [rival[2]])


def replay_slots(turns, output):
    """Replay only exported edges, with the original edit mask. No labels or state updates."""
    edits = study.joint._speech_edits(turns)
    options = defaultdict(list)
    for item in output['argument_candidates']:
        p, _, s = old.key(item)
        edit = edits.get(p[0])
        if edit and p[1] >= edit.cue_end and s[0] == p[0] and s[1] < edit.cue_end:
            continue
        options[p].append(item)
    decisions = {tuple(item['predicate']): item for item in output['diagnostics']['rejected_predicates']}
    chosen = {tuple(e['predicate']) for e in output['events']}
    if len(decisions) != len(output['diagnostics']['rejected_predicates']) or len(chosen) != len(output['events']):
        raise ValueError('duplicate predicate decision')
    frames, gates = {}, {}
    for predicate in output['candidates']:
        p = tuple(predicate['predicate'])
        if p in frames:
            raise ValueError('duplicate predicate proposal')
        selected, rejected, _ = link.select_links(predicate, options[p])
        frames[p] = {(a['role'], tuple(a['span'])) for a in selected}
        if p in chosen:
            continue  # Published scores can include a post-selection confidence boost.
        decision = decisions[p]
        score = study.joint._frame_confidence(predicate, selected, rejected)
        if round(score, 6) != decision['confidence']:
            raise ValueError('rejected frame replay drift')
        gate = decision['reason']
        if gate == 'below_joint_threshold':
            threshold = study.joint.PREDICATE_THRESHOLD
            below = predicate['confidence'] < threshold
            if not below and score >= threshold:
                raise ValueError('unexpected rejection')
            gate = ('predicate_only' if score >= threshold else 'both' if below else 'frame_only')
        gates[p] = gate
    if (not options.keys() <= frames.keys() or set(decisions) != gates.keys() or chosen != frames.keys() - gates.keys()
            or {p: frames[p] for p in chosen} != old.audit.frames(output['events'])):
        raise ValueError('selected frame replay drift')
    return frames, gates


def activation(frames, gates):
    """Candidate-only ablations. No factuality decisions or permission to write."""
    selected = frames.keys() - gates.keys()
    support = {p for p in gates if gates[p] in ('predicate_only', 'frame_only', 'both')
               and any(s[0] < p[0] for _, s in frames[p])}
    return dict(guard=selected,
                history_and_frame=selected | {p for p in support if gates[p] == 'predicate_only'},
                history_without_overlap=selected | {p for p in support if not old.audit.overlaps(p, selected)},
                history_any=selected | support)


def compare_frames(row, frames, gates):
    """Measure frozen assignments for two oracle controls as well as unlabelled ablations."""
    arms = activation(frames, gates)
    truth = old.audit.frames(row['gold']['events'], gold=True)
    arms['oracle_remove_false'] = arms['guard'] & truth.keys()
    arms['oracle_predicates'] = frames.keys() & truth.keys()
    gold = old.audit.sets(truth)
    for arm, keys in arms.items():
        observed = {p: frames[p] for p in keys}
        actual = old.audit.sets(observed)
        counts = Counter(strict=sum(observed.get(p) == args for p, args in truth.items()))
        for field in gold:
            counts[field + '_hit'] = len(actual[field] & gold[field])
            counts[field + '_predicted'] = len(actual[field])
            counts[field + '_gold'] = len(gold[field])
        if row['domain'] == 'daily':
            counts.update(daily_role_hit=counts['role_hit'],
                          daily_total=counts['role_predicted'] + counts['role_gold'])
        yield arm, counts


def eligibility(data, missing):
    """Ask the existing engine about exact missing edges; never admit these into the pool."""
    turns, candidates, args, context = data
    proposed = {tuple(c['span']) for c in candidates}
    probes = [dict(predicate=list(p), role=r, span=list(s), confidence=.4, evidence=['diagnostic'])
              for p, r, s in sorted(missing) if p in proposed]
    return {old.key(item) for item, _ in link.examples(
        turns, candidates, args + probes, context, expand=False)} & missing


def diagnostic(row, output):
    turns = row['turns']
    chosen = {tuple(e['predicate']) for e in output['events']}
    emitted = {old.key(e) for e in output['triples']}
    pool = {old.key(e) for e in output['argument_candidates']}
    truth = old.gold(row)
    missing = {e for e in truth - pool if historical(e)}
    if not emitted <= pool or not {e[0] for e in emitted} <= chosen:
        raise ValueError('unbound prediction')
    if len(emitted) != len(output['triples']) or len(pool) != len(output['argument_candidates']):
        raise ValueError('duplicate edge')
    data = old.scene(turns)
    _, candidates, _, context = data
    proposed = {tuple(c['span']) for c in candidates}
    base = old.REFINE(*data, state_model=old.state_model(),
                      extra_states=old.extra_states(*data[:2], old.load_model()))
    offers = {old.key(a) for _, a, _ in prior.proposals(data, base)}
    if not {old.key(e) for e in base} <= pool <= {old.key(e) for e in base} | offers:
        raise ValueError('unexpected proposal route')
    eligible = eligibility(data, missing)
    sources = old.sources(candidates, base, 'all')
    source_keys = {(role, s) for group in sources.values() for _, role, s in group}
    local_keys = {(r, s) for p, r, s in pool if p[0] == s[0]}
    # Each source bank independently expands the uncapped offers. A larger bank
    # with role preservation need not dominate a smaller one allowing relabels.
    # These diagnostic relaxations never become candidates at inference.
    ceilings = {'exported': pool, 'before_slot_top1': pool | offers}
    for name, bank in (('source8', source_keys), ('local', local_keys)):
        for label in ('same_role', 'any_role'):
            pool_name = name + '_' + label
            spans = {s for _, s in bank}
            ceilings[pool_name] = pool | offers | {e for e in eligible
                if (e[1], e[2]) in bank or (label == 'any_role' and e[2] in spans)}
    ceilings['any_eligible_history'] = pool | eligible
    ceilings['ignore_history_veto'] = pool | {e for e in missing if e[0] in proposed}
    stats = {name: bounds(truth, available, emitted, chosen) for name, available in ceilings.items()}
    details = []
    for edge in sorted(e for e in truth if historical(e)):
        p, role, s = edge
        selected = p in chosen
        if edge in emitted:
            category = 'hit'
        elif edge in pool:
            category = 'reachable:' + lost_choice(edge, emitted) if selected else 'reachable'
        elif p not in proposed:
            category = 'no_predicate'
        elif edge not in eligible:
            category = 'blocked:' + old.blocked_reason(edge, turns, context)
        else:
            category = 'absent:' + old.fail_reason(edge, pool)
        details.append(dict(stage='selected' if selected else 'unselected', category=category,
                            role=role, speaker='same' if turns[p[0]]['speaker'] == turns[s[0]]['speaker']
                            else 'different', source=relation(s, [span for r, span in local_keys if r == role])))
    return stats, details


def aggregate(rows, outputs):
    ceilings, stages, roles = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    speaker, origins = defaultdict(Counter), defaultdict(Counter)
    controls, rejected = defaultdict(Counter), defaultdict(Counter)
    families = defaultdict(set)
    if len(rows) != len(outputs) or {row['id'] for row in rows} != outputs.keys():
        raise ValueError('unpaired dialogue')
    for row in rows:
        out = outputs[row['id']]
        frames, gates = replay_slots(row['turns'], out)
        for arm, counts in compare_frames(row, frames, gates):
            controls[arm].update(counts)
        available = {old.key(a) for a in out['argument_candidates']}
        for p, role, span in old.gold(row):
            if p not in gates or span[0] == p[0]:
                continue
            group = 'overlap' if old.audit.overlaps(p, frames.keys() - gates.keys()) else 'disjoint'
            outcome = ('would_hit' if (role, span) in frames[p] else
                       'in_pool' if (p, role, span) in available else 'absent')
            rejected[group + '/' + gates[p]][outcome] += 1
        stats, details = diagnostic(row, out)
        for name, values in stats.items():
            ceilings[name].update(values)
        for detail in details:
            stage, category = detail['stage'], detail['category']
            stages[stage][category] += 1
            label = stage + '/' + category
            roles[label][detail['role']] += 1
            speaker[label][detail['speaker']] += 1
            origins[label][detail['source']] += 1
            families[label].add(row['family'])
    return dict(ceilings=ceilings, stages=stages, roles=roles, speakers=speaker, same_role_source=origins,
                fixed_links=controls, unselected_history=rejected,
                families={k: len(v) for k, v in families.items()})


def experiment():
    files = study.inventory()
    raw = BASE.read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError('wrong reference')
    reference = json.loads(raw)
    if any(reference['files'].get(k) != v for k, v in files.items()):
        raise ValueError('implementation drift')
    _, train, dev = prior.manifest()
    start = process_time_ns()
    model = prior.fit_slots(prior.fit_rows(train)['active'], 'root')
    prior_raw = study.SNAPSHOT.read_bytes()
    if (sha256(prior_raw).hexdigest() != study.SHA
            or old.audit.digest(model) != json.loads(prior_raw)['weights']['active_root']):
        raise ValueError('training drift')
    fit_ms = round((process_time_ns() - start) / 1e6, 3)
    with study.guarded(True):
        inputs = [dict(id=row['id'], turns=row['turns']) for row in dev]
        outputs, timing = old.run(inputs, partial(prior.extend, weights=model))
    signature = old.reference.signature(outputs.values())
    expected = reference['arms']['guard']
    scored = prior.score_all(dev, [outputs[row['id']] for row in dev])
    scored['daily_f1'] = scored['by_domain']['daily']['role_f1']
    recount = old.audit.recount(dev, outputs, outputs)
    if (signature != expected['signature'] or recount['metrics'] != expected['metrics']
            or recount['counts'] != expected['counts']
            or any(scored[k] != v for k, v in expected['metrics'].items() if k in scored)):
        raise ValueError('guard replay drift')
    start = process_time_ns()
    report = aggregate(dev, outputs)
    counts = expected['counts']
    if (any(counts[k] != n for k, n in report['fixed_links']['guard'].items())
            or sum(sum(c.values()) for c in report['unselected_history'].values())
            != counts['historical_role_not_selected']
            or sum(sum(c.values()) for c in report['stages'].values()) != counts['historical_role_gold']
            or report['stages']['selected']['hit'] != counts['historical_role_hit']
            or report['ceilings']['exported']['pool'] != counts['oracle']
            or report['ceilings']['exported']['history_pool'] != sum(
                n for group in report['stages'].values() for k, n in group.items()
                if k == 'hit' or k == 'reachable' or k.startswith('reachable:'))):
        raise ValueError('count drift')
    if study.inventory() != files:
        raise ValueError('inputs changed')
    return dict(reference=SHA, signature=signature, weights=old.audit.digest(model), **timing,
                fit_cpu_ms=fit_ms, study_cpu_ms=round((process_time_ns() - start) / 1e6, 3),
                peak_kib=old.peak_rss_kib(), script=sha256(Path(__file__).read_bytes()).hexdigest(),
                train=old.audit.digest(train), dev=old.audit.digest(dev), calls=len(dev), generated=0, **report)


if __name__ == '__main__':
    print(json.dumps(experiment(), sort_keys=True, indent=2, allow_nan=False))
