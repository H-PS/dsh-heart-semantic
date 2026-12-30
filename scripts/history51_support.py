"""Train/dev-only experiment: independent predicate, source-turn and antecedent support."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
import json
from math import sqrt
from time import process_time_ns
from unittest.mock import patch

from scripts import history49_slots as prior, research_frame_v3 as frame
from scripts.history49_slots import old
from s90_lanes.argument import link
from s90_lanes.joint import api as joint
from s90_lanes.predicate.competition import vectors
from s90_lanes.ranking import fit, probability


SNAPSHOT = prior.REFERENCE.parent / 'HISTORY49-slots-dev.json'
SHA = '64db72ec883f970e891b4bda2b882c00bb225cd719d1fb6fd50404835bc00893'
SUPPORT = 'history51:source'
HEADS = ('target', 'source')
MODES = ('target', 'source', 'both')


def inventory():
    files = frame.manifest()
    for name in ('scripts/history48_probe.py', 'scripts/history49_slots.py', 'scripts/history51_support.py',
                 'scripts/research_slots16.py', 'scripts/recount_selector45.py', 'scripts/recount_selector46.py',
                 'scripts/stress_selector49.py', 's90_lanes/crossturn/repairs.py', 's90_lanes/argument/subject.py',
                 's90_lanes/argument/subject_type.py', 's90_lanes/predicate/consensus.py',
                 's90_lanes/argument/state_path.json', 's90_lanes/argument/subject_type.json',
                 's90_lanes/predicate/segments_aux.json', 's90_lanes/integration/attribution38.py',
                 'scripts/audit_consensus48.py', 'scripts/study_history22.py'):
        files[name] = sha256((frame.ROOT / name).read_bytes()).hexdigest()
    return files


def signals(data, base, options):
    """One record per predicate and per eligible (predicate, source turn), never per vote."""
    turns, pool, _, _ = data
    targets = {tuple(c['span']): vec for c, vec in zip(pool, vectors(turns, pool), strict=True)}
    for item in base:
        p, role, span = old.key(item)
        if p[0] != span[0]:
            continue
        vec = targets[p]
        key = 'local:' + role
        vec[key] = max(vec.get(key, 0.), item['confidence'])
    sources = {}
    for _, item, edge in options:
        p, role, span = old.key(item)
        origin = span[0]
        if not 0 < p[0] - origin <= link._WINDOW:
            raise ValueError('out-of-window transfer')
        vec = sources.setdefault((p, origin), dict(targets[p]))
        for key in ('distance', 'same_speaker', 'source_question', 'question', 'source_predicate',
                    'local', 'active', 'self', 'human', 'addressee'):
            vec['turn:' + key] = max(vec.get('turn:' + key, 0.), edge[key])
        vec['offers:' + role] = max(vec.get('offers:' + role, 0.), edge['local'])
    return targets, sources


def supervised(targets, sources, events):
    """Conditional second head is trained only for true predicates, including missed boundaries."""
    truth = {tuple(e['predicate']): {s[0] for s in e['roles'].values()} for e in events}
    return dict(target=[(v, int(p in truth)) for p, v in targets.items()],
                source=[(v, int(i in truth[p])) for (p, i), v in sources.items() if p in truth])


def train(rows):
    samples = {name: [] for name in HEADS}
    slots = []
    for index, row in enumerate(rows):
        data = old.scene(row['turns'])
        base = old.REFINE(*data, state_model=old.state_model(),
                          extra_states=old.extra_states(*data[:2], old.load_model()))
        options = list(prior.proposals(data, base))
        examples = supervised(*signals(data, base, options), row['gold']['events'])
        for name, values in examples.items():
            samples[name].extend(values)
        true = old.gold(row)
        predicates = {tuple(e['predicate']) for e in row['gold']['events']}
        for k, item, vec in options:
            if k[0] in predicates or vec['target_active']:
                slots.append(((index, k), vec, int(old.key(item) in true)))
    models = {'slot': prior.fit_slots(slots, 'root')}
    counts = {'slot': Counter(s[2] for s in slots)}
    for name, records in samples.items():
        vectors_, labels = zip(*records)
        counts[name] = Counter(labels)
        if set(labels) != {0, 1}:
            raise ValueError('missing support class')
        ratio = counts[name][0] / counts[name][1]
        for variant, cost in [('equal', 1.), ('root', sqrt(ratio))]:
            models[name + '_' + variant] = fit(vectors_, labels, cost)
    return models, counts


def decision(models, features, variant):
    return {k: probability(models[name + '_' + variant], vec)
            for name, group in zip(HEADS, features, strict=True) for k, vec in group.items()}


def additions(options, slot_model, scores, mode):
    """Preserve the original winner and diagnostics. A veto returns its mass to NULL."""
    if mode not in MODES:
        raise ValueError('unexpected support policy')
    groups = defaultdict(list)
    for k, item, vec in options:
        groups[k].append((item, vec))
    for (p, _), group in groups.items():
        posteriors = prior.posterior(slot_model, [vec for _, vec in group])
        best = max(range(len(group)), key=lambda i: (posteriors[i], old.key(group[i][0])))
        item = group[best][0]
        origin = item['span'][0]
        veto = ((mode in ('target', 'both') and scores[p] <= .5)
                or (mode in ('source', 'both') and scores[p, origin] <= .5))
        yield dict(item, confidence=0. if veto else round(posteriors[best], 6),
                   evidence=[*item['evidence'], prior.MARK, SUPPORT, 'support:veto' if veto else 'support:pass'])


def extend(turns, candidates, arguments, context, *, models, mode, variant, **kwargs):
    data = turns, candidates, arguments, context
    base = old.REFINE(*data, **kwargs)
    options = list(prior.proposals(data, base))
    scores = decision(models, signals(data, base, options), variant)
    return base + list(additions(options, models['slot'], scores, mode))


@contextmanager
def guarded(enable):
    """Run in one isolated process. Re-select the same frame without weak one-hop options."""
    if not enable:
        yield
        return
    select, factuality = link.select_links, joint._factuality
    weak = set()

    def compare(predicate, items):
        p = tuple(predicate['predicate'])
        weak.discard(p)
        chosen, rejected, conflicts = select(predicate, items)
        if any(prior.MARK in a['evidence'] for a in chosen):
            original = [a for a in items if prior.MARK not in a['evidence']]
            accepted, ignored, _ = select(predicate, original)
            if joint._frame_confidence(predicate, accepted, ignored) < joint.PREDICATE_THRESHOLD:
                weak.add(p)
        return chosen, rejected, conflicts

    def restrict(turns, predicate, context):
        fact = factuality(turns, predicate, context)
        if tuple(predicate) in weak and fact['reason'] == 'speaker_assertion':
            fact.update(factuality='unknown', reason='history_without_independent_assertion',
                        unresolved=True, memory_eligible=False)
        return fact

    with patch.object(link, 'select_links', compare), patch.object(joint, '_factuality', restrict):
        yield


def paired(rows, outputs, baseline):
    counts = Counter()
    by_reason = Counter()
    by_origin = defaultdict(Counter)
    for row in rows:
        out, before = outputs[row['id']], baseline[row['id']]
        original = {tuple(e['predicate']): e for e in before['events']}
        actual = {tuple(e['predicate']): e for e in out['events']}
        truth = {tuple(e['predicate']): e for e in row['gold']['events']}
        exact = old.gold(row)
        for p, event in actual.items():
            previous = original.get(p)
            expected = truth.get(p, {})
            if previous:
                counts['factuality_changed_shared'] += int(previous['factuality'] != event['factuality'])
            else:
                by_reason[event['attribution']['reason']] += 1
                counts['new_eligible'] += int(event['memory_eligible'])
                counts['new_unresolved'] += int(event['unresolved'])
                counts['new_true_assertion_missed'] += int(
                    expected.get('factuality') == 'asserted' and event['factuality'] != 'asserted')
            if event['memory_eligible'] and not (previous and previous['memory_eligible']):
                raise ValueError('unsafe new memory eligibility')
        for change, source, other in [('in', out, before), ('out', before, out)]:
            additions_ = {old.key(item) for item in source['triples']} - {old.key(item) for item in other['triples']}
            for p, role, s in additions_:
                if p[0] != s[0]:
                    kind = 'tp' if (p, role, s) in exact else 'fp'
                    target = 'shared' if p in original and p in actual else 'changed'
                    by_origin[f'{kind}_{change}'][target + ':' + role] += 1
    return dict(activation=counts, reasons=by_reason, history=by_origin)


def variants(models):
    yield 'base', old.REFINE, False
    original = partial(prior.extend, weights=models['slot'])
    yield 'active_root', original, False
    yield 'guard', original, True
    for variant in ('equal', 'root'):
        for mode in MODES:
            yield mode + '_' + variant, partial(extend, models=models, mode=mode, variant=variant), True


def experiment():
    initial = inventory()
    _, rows, dev = prior.manifest()
    raw = SNAPSHOT.read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError('HISTORY49 drift')
    snapshot = json.loads(raw)
    start = process_time_ns()
    models, counts = train(rows)
    training = (process_time_ns() - start) / 1e6
    if old.audit.digest(models['slot']) != snapshot['weights']['active_root']:
        raise ValueError('slot model drift')
    arms = {}
    for name, strategy, guard in variants(models):
        with guarded(guard):
            outputs, cpu = old.run(dev, strategy)
        if name == 'base':
            baseline = outputs
        report = prior.evaluate(dev, outputs, baseline)
        if name in ('base', 'active_root'):
            published = snapshot['arms'][name]
            if any(old.audit.digest(value) != old.audit.digest(published[k]) for k, value in report.items()):
                raise ValueError('control drift: ' + name)
        arms[name] = report | cpu | dict(paired=paired(dev, outputs, baseline))
    if inventory() != initial:
        raise ValueError('input drift')
    return dict(files=initial, reference=SHA, train=old.audit.digest(rows), dev=old.audit.digest(dev),
                engine=baseline[dev[0]['id']]['engine_version'], calls=len(dev) * len(arms), generated=0,
                training_cpu_ms=round(training, 3), samples=counts, arms=arms, peak_kib=old.peak_rss_kib(),
                weights={name: dict(sha256=old.audit.digest(model), bytes=len(json.dumps(
                    model, ensure_ascii=False, sort_keys=True).encode())) for name, model in models.items()})


if __name__ == '__main__':
    print(json.dumps(experiment(), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))
