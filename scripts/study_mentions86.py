"""Train/dev only: independent theme spans with one-hop, null-aware attachment."""
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import nlargest
from importlib.metadata import version
import json
from math import ceil
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import utf16_offsets
from s90_lanes.argument import link, subject_type, transfer57
from s90_lanes.eval.api import score_all
from s90_lanes.ranking import probability
from scripts.research_slots16 import fit_slots
from scripts.study_link84 import family_audit, delta, proposal_changes, recount
from scripts.study_sources82 import inputs, lattice


WIDTH = 6
MARK = 'mention86:theme'
ARMS = ('base', 'pool', 'equal', 'root')
key = transfer57._key


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def truth(row):
    return {(tuple(event['predicate']), role, tuple(span)) for event in row['gold']['events']
            for role, span in event['roles'].items()}


def mentions(text, cut):
    """Original UTF-16 spans with POS and edge features, not word identities."""
    _, spans = lattice(text, cut)
    for span, fields in spans.items():
        if not fields['word'].isalnum():
            continue
        vector = {name + ':' + value: 1 for name, value in fields.items()
                  if name in ('pos', 'context', 'boundaries', 'width', 'left', 'right')}
        vector.update(aligned=int(span.aligned), initial=int(span.start == 0), final=int(span.end == len(text)))
        yield span.offsets, vector


def train_mentions(rows, cut):
    samples = []
    for row in rows:
        targets = {span for _, role, span in truth(row) if role == 'theme'}
        for index, turn in enumerate(row['turns']):
            for offsets, vector in mentions(turn['text'], cut):
                samples.append((len(samples), vector, int((index, *offsets) in targets)))
    return fit_slots(samples, 'equal')


def beam(text, cut, model):
    return nlargest(WIDTH, ((probability(model, vector), offsets)
                            for offsets, vector in mentions(text, cut)))


def groups(turns, candidates, context, pool, model, cut):
    """Reuse engine topic, speaker, revision and bounded look-back checks."""
    active = {tuple(item['span']): item['score'] for item in candidates if transfer57._active(item)}
    protected = set()
    priors, local, past, source = Counter(), Counter(), Counter(), Counter()
    for item in pool:
        predicate, role, span = key(item)
        if transfer57._LOCATION in item['evidence']:
            protected.add(predicate)
        if role != 'theme':
            continue
        priors[predicate, span] = item['confidence']
        if predicate[0] == span[0]:
            local[predicate] = max(local[predicate], item['confidence'])
            if predicate in active:
                source[span] = max(source[span], item['confidence'])
        else:
            past[predicate] = max(past[predicate], item['confidence'])

    bank, target, extra = {}, {}, []
    for predicate, strength in active.items():
        index, start, end = predicate
        if not index or predicate in protected:
            continue
        text = turns[index]['text']
        window = subject_type.window(text, utf16_offsets(text), start, end)
        target[predicate] = {name: val for name, val in subject_type.features(*window).items() if ':' not in name}
        target[predicate].update(target=strength, local=local[predicate], rival=past[predicate])
        for origin in range(max(0, index - link._WINDOW), index):
            if origin not in bank:
                bank[origin] = beam(turns[origin]['text'], cut, model)
            for score, offsets in bank[origin]:
                extra.append(dict(predicate=list(predicate), span=[origin, *offsets], role='theme',
                                  confidence=score, evidence=[MARK, link._MARKER]))

    result = defaultdict(list)
    for item, vector in link.examples(turns, candidates, extra, context, expand=False):
        predicate, _, span = key(item)
        if vector['personal'] or vector['mixed_person']:
            continue
        vector.update(target[predicate], original=priors[predicate, span], source=source[span])
        result[predicate].append((item, vector))
    return result


def admit(pool, options, weights, *, diagnostic=False):
    """One nominee per frame. Never evict local, transferred or competitive proposals."""
    slots = defaultdict(list)
    for index, item in enumerate(pool):
        if item['role'] == 'theme':
            slots[tuple(item['predicate'])].append(index)
    result = list(pool)
    for predicate, group in options.items():
        pick = transfer57._best(group, weights)
        pick['evidence'] = [MARK, link._MARKER]
        if diagnostic:
            pick['confidence'] = min(.5, pick['confidence'])
        indices = slots[predicate]
        found = next((index for index in indices if pool[index]['span'] == pick['span']), None)
        if found is not None:
            old = pool[found]
            if pick['confidence'] > old['confidence'] and transfer57._SLOT not in old['evidence']:
                result[found] = dict(pick, evidence=[*old['evidence'], MARK])
        elif len(indices) < link._LIMIT:
            result.append(pick)
        else:
            weak = [index for index in indices if pool[index]['span'][0] < predicate[0]
                    and pool[index]['confidence'] <= .5 and transfer57._SLOT not in pool[index]['evidence']]
            if weak:
                result[min(weak, key=lambda index: pool[index]['confidence'])] = pick
    return result


def infer(turns, cut, model=None, weights=None, *, diagnostic=False):
    """Single-process experiment. No consumer output or live configuration."""
    original = transfer57.refine
    observed = []

    def intervene(clean, candidates, arguments, context, **kwargs):
        pool = original(clean, candidates, arguments, context, **kwargs)
        options = groups(clean, candidates, context, pool, model, cut) if model else {}
        observed.append(options)
        return admit(pool, options, weights, diagnostic=diagnostic) if weights else pool

    with patch.object(transfer57, 'refine', intervene):
        out = decode_dialogue(turns, route='s90-engine-modal')
    if len(observed) != 1 or out['diagnostics']['errors']:
        raise RuntimeError('incomplete modal decode')
    return {name: out[name] for name in ('events', 'triples', 'candidates', 'argument_candidates')}, observed[0]


def train(rows, cut):
    families = sorted({row['family'] for row in rows})
    samples, folds = [], []
    for offset in range(4):
        held = set(families[offset::4])
        model = train_mentions([row for row in rows if row['family'] not in held], cut)
        folds.append(dict(families=len(held), weights=digest(model)))
        for row in rows:
            if row['family'] not in held:
                continue
            _, options = infer(row['turns'], cut, model)
            gold = truth(row)
            for predicate, group in options.items():
                for item, vector in group:
                    samples.append(((row['id'], predicate), vector, int(key(item) in gold)))
    weights = {method: fit_slots(samples, method) for method in ('equal', 'root')}
    model = train_mentions(rows, cut)
    return model, weights, dict(folds=folds, samples=len(samples), positives=sum(label for _, _, label in samples),
                                groups=len({owner for owner, _, _ in samples}),
                                models={name: dict(size=len(value), sha256=digest(value))
                                        for name, value in dict(weights, mention=model).items()})


def evaluate(rows, baseline, results):
    scores = score_all(rows, results)
    fields = ('predicate_hit', 'predicate_predicted', 'role_hit', 'role_predicted', 'role_f1',
              'argument_oracle_hit', 'historical_role_hit', 'historical_role_predicted', 'historical_role_recall',
              'historical_role_precision', 'strict_complete_event_accuracy', 'factuality_accuracy', 'role_misses')
    families = defaultdict(Counter)
    for row, old, new in zip(rows, baseline, results, strict=True):
        proposal_changes(old['candidates'], new['candidates'])
        gold = truth(row)
        counts = families[row['family']]
        for field in ('triples', 'argument_candidates'):
            before, after = (set(map(key, out[field])) for out in (old, new))
            for name, changes in (('added', after - before), ('lost', before - after)):
                counts[field + '_' + name + '_true'] += len(changes & gold)
                counts[field + '_' + name + '_false'] += len(changes - gold)
        for flag, value in (('memory_eligible', True), ('factuality', 'asserted')):
            prior, current = ({tuple(event['predicate']) for event in out['events'] if event[flag] == value}
                              for out in (old, new))
            counts['new_' + flag] += len(current - prior)
    return dict(metrics={field: scores[field] for field in fields},
                domains={name: group['role_f1'] for name, group in scores['by_domain'].items()},
                delta=sum(families.values(), Counter()), families={name: +value for name, value in families.items()},
                family_review=family_audit(rows, baseline, results), independent=recount(rows, results, scores),
                paired=delta(rows, baseline, results), signature=digest(results))


def run():
    if version('jieba') != '0.42.1':
        raise ValueError('unexpected tagger')
    start = perf_counter_ns()
    from jieba.posseg import cut
    list(cut('研究边界'))
    cold = (perf_counter_ns() - start) / 1e6
    training, dev, _ = inputs()
    start = process_time_ns()
    model, weights, info = train(training, cut)
    info['fit_cpu_ms'] = round((process_time_ns() - start) / 1e6, 4)
    results, timings = defaultdict(list), defaultdict(list)
    for index, row in enumerate(dev):
        shift = index % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            start = process_time_ns()
            output, _ = infer(row['turns'], cut, model if arm != 'base' else None,
                              weights.get('root' if arm == 'pool' else arm), diagnostic=arm == 'pool')
            timings[arm].append((process_time_ns() - start) / 1e6)
            results[arm].append(output)
    report = {}
    for arm in ARMS:
        samples = sorted(timings[arm])
        report[arm] = evaluate(dev, results['base'], results[arm])
        report[arm]['cpu_ms'] = [round(samples[ceil(len(samples)*fraction)-1], 4) for fraction in (.5, .95, .99)]
    return dict(training=info, dev=report, splits=[digest(rows) for rows in (training, dev)],
                cold_tagger_wall_ms=round(cold, 4), generated=0, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
