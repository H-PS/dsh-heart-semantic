"""Train-only segment votes, argument vetoes and paired end-to-end dev replay."""
from collections import Counter
from hashlib import sha256
import json
from platform import python_version
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts import selector44 as study
from scripts.research_frame_v3 import check_route, manifest, verify_inputs
from scripts.research_segments11 import examples, train
from scripts.study_bio29 import check_partition
from scripts.type43_research import decode
from s90_lanes.argument.api import predict_arguments
from s90_lanes.predicate import api, competition, segments
from s90_lanes.ranking import coefficients

ALT = 'fusion:alternative'
GROUPS = ('t', 'p', 'a', 'tp', 'ta', 'pa', 'tpa')
VETO_WINDOWS = {'veto': 4, 'local_veto': 0}
ACTIONS = ('drop', 'add', 'swap', *VETO_WINDOWS, 'drop_add')


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def revise(pool, current, votes, action, protected=frozenset()):
    """Return one non-overlapping set. An abstention cannot erase a clause."""
    if not votes or action not in ACTIONS:
        raise ValueError('missing votes or invalid action')
    if not current or not all(votes):
        return current
    if action in ('drop', 'drop_add') or action in VETO_WINDOWS:
        keep = set.union(*votes)
        if keep < current:
            return keep | (protected & current)
        if action != 'drop_add':
            return current

    def overlaps(index, other):
        return competition._overlap(pool[index]['span'], pool[other]['span'])

    novel = set.intersection(*votes) - current
    adjacent = {index: {old for old in current if overlaps(index, old)} for index in novel}
    if action in ('add', 'drop_add'):
        return current | {index for index, old in adjacent.items() if not old}
    degree = Counter(old for index in set.union(*votes) - current for old in current if overlaps(index, old))
    swaps = {old: index for index, prior in adjacent.items() if len(prior) == 1
             for old in prior if degree[old] == 1}
    return (current - swaps.keys()) | set(swaps.values())


def predict(turns, models, action, calls):
    if not models or action not in ACTIONS or any(not model['prior'] or not model['structure'] for model in models):
        raise ValueError('invalid voting configuration')
    pool, base = api._ranked_pool(turns)
    if [(item['span'], item['kind']) for item in pool] != [(item['span'], item['kind']) for item in base]:
        raise RuntimeError('misaligned segment reference')
    output = list(base)
    protected = set()
    if action in VETO_WINDOWS:
        calls.update(argument_probes=1)
        support = {tuple(item['predicate']) for item in predict_arguments(
            turns, base, mode='selected', history_window=VETO_WINDOWS[action])}
        protected = {index for index, item in enumerate(base)
                     if ALT not in item['evidence'] and tuple(item['span']) in support}
        calls.update(protected=len(protected))
    visited = set()
    for members, paths in segments.lattice(turns, pool):
        current = {index for index in members if ALT not in base[index]['evidence']}
        if tuple(index for index in members if index in current) not in paths or visited.intersection(members):
            raise RuntimeError('invalid original segmentation')
        visited.update(members)
        calls.update(clauses=1, active=len(current), empty=int(not current))
        if not current:
            continue
        decisions = [segments.decide(paths, model['weights']) for model in models]
        if any(tuple(choice) not in paths for choice in decisions):
            raise RuntimeError('invalid voter path')
        votes = [set(choice) for choice in decisions]
        winner = revise(pool, current, votes, action, protected)
        if tuple(index for index in members if index in winner) not in paths or not winner:
            raise RuntimeError('illegal vote result')
        calls.update(votes=len(votes), abstentions=int(not all(votes)), changes=int(winner != current),
                     demoted=len(current - winner), promoted=len(winner - current))
        if action in VETO_WINDOWS:
            calls.update(vetoed=len(winner - revise(pool, current, votes, 'drop')))
        for index in current - winner:
            old = base[index]
            output[index] = dict(old, evidence=[*old['evidence'], ALT, 'study46:drop'], score=min(old['score'], .45))
        for index in winner - current:
            old = base[index]
            score = min(choice[index] for choice in decisions)
            evidence = [item for item in old['evidence'] if item != ALT]
            output[index] = dict(old, evidence=evidence + ['study46:promote'], score=round(score, 6))
    if visited != set(range(len(pool))):
        raise RuntimeError('study restricted to fully covered lattices')
    return output


def role_changes(rows, before, after):
    delta = Counter()

    def triples(result):
        return {(tuple(a['predicate']), a['role'], tuple(a['span'])) for a in result['triples']}

    for row, old, new in zip(rows, before, after, strict=True):
        gold = {(tuple(e['predicate']), role, tuple(span)) for e in row['gold']['events']
                for role, span in e['roles'].items()}
        prior, now = triples(old), triples(new)
        delta.update(gained=len((now - prior) & gold), lost=len((prior - now) & gold),
                     added_fp=len((now - prior) - gold), removed_fp=len((prior - now) - gold))
    return delta


def signature(outputs):
    # Exclude route metadata, but bind the selection, attributes and exact role spans.
    fields = ('predicate', 'status', 'factuality', 'source', 'source_span', 'memory_eligible',
              'negated', 'quoted', 'hypothetical', 'unresolved')
    return digest([dict(events=[{key: event.get(key) for key in fields} for event in output['events']],
                        roles=sorted((t['predicate'], t['role'], t['span']) for t in output['triples']),
                        candidates=[(c['predicate'], ALT in c['evidence']) for c in output['candidates']])
                   for output in outputs])


def run():
    fixed = manifest()
    dev = study.read_rows('dev')
    sources = study.sources()
    masked = [study.normalize(row, study.TARGET, i) for i, row in enumerate(dev)]
    checks = {key: check_partition(rows, masked) for key, rows in sources.items()}
    target = list(examples(sources.pop(study.TARGET)))
    auxiliary = [item for rows in sources.values() for item in examples(rows)]
    models, fits = {}, {}
    for name, batch in [('t', target), ('p', target + auxiliary), ('a', auxiliary)]:
        start = process_time_ns()
        model = train(batch)
        cpu = round((process_time_ns() - start) / 1e6, 2)
        if not model['prior'] or not model['structure'] or (name == 't' and model != coefficients('segments')):
            raise RuntimeError('segment model drift')
        payload = json.dumps(model, sort_keys=True, ensure_ascii=False).encode()
        models[name] = model
        fits[name] = dict(dialogues=len(batch), bytes=len(payload), sha256=sha256(payload).hexdigest(), cpu_ms=cpu)

    arms = {'base': None}
    for group in GROUPS:
        for action in ACTIONS:
            arms[group + '_' + action] = ([models[h] for h in group], action)
    names = list(arms)
    baseline = api.predict_engine_candidates
    batches = {name: ([], [], [], Counter()) for name in names}
    for i, row in enumerate(dev):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            outputs, cpu, wall, calls = batches[name]

            def choose(turns):
                calls.update(interventions=1)
                return predict(turns, *arms[name], calls)

            with patch.object(api, 'predict_engine_candidates', choose if arms[name] else baseline):
                started = perf_counter_ns()
                result, elapsed = decode(row['turns'], 'installed', None)
                wall.append((perf_counter_ns() - started) / 1e6)
            check_route(result)
            cpu.append(elapsed)
            outputs.append(result)
    summary = {}
    reference = batches['base'][0]
    for name, (outputs, cpu, wall, calls) in batches.items():
        if name != 'base' and calls['interventions'] != len(dev):
            raise RuntimeError('missing or duplicate selector call')
        arm = study.evaluate(dev, outputs, reference, cpu, wall)
        arm['paired_roles'] = delta = role_changes(dev, reference, outputs)
        arm['extra_argument_probes'] = calls['argument_probes']
        arm['operations'] = dict(calls)
        arm['signature'] = signature(outputs)
        base = summary.get('base', arm)
        if (arm['role_hit'] != base['role_hit'] + delta['gained'] - delta['lost'] or
                arm['role_predicted'] != base['role_predicted'] + delta['gained'] - delta['lost']
                + delta['added_fp'] - delta['removed_fp']):
            raise RuntimeError('inconsistent role count')
        summary[name] = arm
    verify_inputs(fixed)
    return dict(split='dev', engine=reference[0]['engine_version'], calls=len(dev)*len(summary), generated=0,
                dev_dialogues=len(dev), checks=checks, fits=fits, python=python_version(),
                inputs=digest(fixed), peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                arms=summary)


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))
