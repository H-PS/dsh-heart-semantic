"""Offline train/dev study of exact, cross-turn argument proposal failures."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
from heapq import nsmallest
import json
from math import sqrt
import re
from time import process_time_ns
from unittest.mock import patch

from s90_integrated.schema import utf16_offsets
from s90_lanes.argument import link
from s90_lanes.argument.spans import PLACE, TIME, animate
from s90_lanes.ranking import fit, probability
from scripts import research_slots16 as slots
from scripts.research_frame_v3 import ROOT, datasets, peak_rss_kib
from scripts.research_v3 import key, gold

BASE = '899ebf6b8b45fdf833f2bf6c0fce83f025ebae57eea39cc1b51a556bc789390e'
ORIGINAL = link.examples
BREAK = re.compile(r'[\s，。！？,!?；;：“”"…]')
SOURCES = ('mention', 'ngram', 'coarse')
WIDTH = 6
CHARS = 96
KEEP = 24
ROLES = ('theme', 'actor', 'experiencer', 'location', 'recipient')


def inputs():
    hashes = slots.inputs()
    for name in ('scripts/study_history22.py', 'scripts/research_mentions22.py',
                 's90_lanes/argument/mentions.py', 'scripts/research_links18.py', 'baselines/s89_b/lexicon.txt'):
        hashes[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return hashes


def digest(model):
    data = (json.dumps(model, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode()
    return {'bytes': len(data), 'sha256': sha256(data).hexdigest()}


def history(triples):
    return {(pred, label, s) for pred, label, s in triples if pred[0] > s[0]}


def route(row):
    turns = row['turns']
    candidates = slots.api.predict_engine_candidates(turns)
    arguments = slots.predict_arguments(turns, candidates)
    context = slots.resolve(turns, slots._seed_events(candidates, arguments))
    return turns, candidates, arguments, context


def fail_reason(triple, pool):
    p, label, (i, lo, hi) = triple
    others = [(r, s) for q, r, s in pool if q == p and s[0] == i]
    if any(span == (i, lo, hi) for _, span in others):
        return 'wrong_role'
    overlap = {r for r, (_, l, h) in others if lo < h and l < hi}
    if overlap:
        return 'boundary' if label in overlap else 'boundary_and_role'
    return 'disjoint' if others else 'no_origin'


def blocked_reason(triple, turns, context):
    predicate, _, (origin, lo, hi) = triple
    target = predicate[0]
    if target - origin > link._WINDOW:
        return 'window'
    if context['segments'][origin] != context['segments'][target]:
        return 'topic'
    if any(r['predicate'][0] == origin for r in context['revisions']):
        return 'revision'
    if any(e['predicate'][0] == origin and
           (e.get('status') == 'rejected' or e.get('source') in ('reported', 'hypothetical'))
           for e in context['events']) or link._REPORTED.search(turns[origin]['text']):
        return 'unsafe'
    word = turns[origin]['text'].encode('utf-16-le')[lo * 2:hi * 2].decode('utf-16-le')
    if word == '你':
        return 'addressee'
    if turns[target]['speaker'] != turns[origin]['speaker'] and re.search(r'[我你]|本人|自己', word):
        return 'cross_person'
    return 'other_gate'


def diagnose(rows, outputs):
    """Inject exact missing edges in a separate diagnostic pass, never into inference."""
    counts, by_role, by_stage = Counter(), defaultdict(Counter), defaultdict(Counter)
    families = defaultdict(set)
    for row, result in zip(rows, outputs, strict=True):
        turns, candidates, args, ctx = route(row)
        raw = set(map(key, args))
        uncut = {key(a) for a, _ in ORIGINAL(turns, candidates, args, ctx)}
        pool = set(map(key, result['argument_candidates']))
        emitted = set(map(key, result['triples']))
        predicates = {tuple(e['predicate']) for e in result['events']}
        proposed = {tuple(c['span']) for c in candidates}
        targets = history(gold(row))
        probes = [dict(predicate=list(p), role=r, span=list(s), confidence=.4, evidence=['probe'])
                  for p, r, s in sorted(targets - uncut) if p in proposed]
        allowed = {key(a) for a, _ in ORIGINAL(turns, candidates, args + probes, ctx, expand=False)}
        if not emitted <= pool <= uncut:
            raise AssertionError('unexpected baseline pool')
        for edge in targets:
            p, label, span = edge
            if p not in proposed:
                reason = 'missing_predicate'
            elif edge in pool:
                reason = 'raw_hit' if edge in raw else 'derived_hit'
            elif edge in uncut:
                reason = 'pruned'
            elif edge not in allowed:
                reason = 'blocked_' + blocked_reason(edge, turns, ctx)
            else:
                reason = fail_reason(edge, uncut)
            stage = 'matched' if edge in emitted else 'active' if p in predicates else 'inactive'
            counts[reason] += 1
            by_role[label][reason] += 1
            by_stage[stage][reason] += 1
            families[reason].add(row['family'])
    return dict(counts=counts, by_role=by_role, stage=by_stage,
                families={k: len(v) for k, v in families.items()})


def mentions(turns, candidates, arguments, source):
    """Score once per source turn. Never reuse a historical prediction as a new anchor."""
    if source not in SOURCES:
        raise ValueError('unknown proposal source')
    active = {tuple(c['span']) for c in candidates if 'fusion:alternative' not in c['evidence']}
    boundaries = defaultdict(set)
    for t, left, right in active:
        boundaries[t].update((left, right))
    prior = defaultdict(set)
    for arg in arguments:
        p, role, s = key(arg)
        if p in active and p[0] == s[0] and arg['confidence'] >= .5:
            prior[s].add(role)
    for index, turn in enumerate(turns):
        text = turn['text']
        offsets = utf16_offsets(text)
        choices = []
        for left in range(max(0, len(text) - CHARS), len(text)):
            for right in range(left + 1, min(len(text), left + WIDTH) + 1):
                if BREAK.fullmatch(text[right - 1]):
                    break
                span = index, offsets[left], offsets[right]
                support = prior.get(span, set()) if source != 'ngram' else set()
                if source == 'mention' and not support:
                    continue
                word = text[left:right]
                if TIME.fullmatch(word):
                    continue
                # Compare width plus clause edges with an active-frame boundary lattice.
                edge = int(not left or bool(BREAK.fullmatch(text[left - 1])))
                edge += int(right == len(text) or bool(BREAK.fullmatch(text[right])))
                adjacent = sum(x in boundaries[index] for x in span[1:]) if source != 'ngram' else 0
                human, place = animate(word), bool(PLACE.search(word))
                quality = edge + adjacent + 2 * bool(support) - .25 * abs(2 - len(word))
                choices.append((-quality, span, support, human, place, edge, adjacent))
        yield nsmallest(KEEP, choices)


def propose(turns, candidates, arguments, original_keys, source, budget):
    if type(budget) is not int or not 0 < budget <= KEEP:
        raise ValueError('invalid budget')
    banks = list(mentions(turns, candidates, arguments, source))
    for candidate in candidates:
        p = tuple(candidate['span'])
        t = p[0]
        choices = []
        for origin in range(max(0, t - link._WINDOW), t):
            for cost, span, support, human, place, edge, adjacent in banks[origin]:
                for i, role in enumerate(ROLES):
                    if (p, role, span) in original_keys:
                        continue
                    agrees = (role in support or
                              (role in link._SUBJECT and bool(link._SUBJECT & support)))
                    typed = human if role in (*link._SUBJECT, 'recipient') else place if role == 'location' else not human
                    rank = cost + t - origin - agrees - int(typed and source != 'ngram')
                    cues = {'source_overlap': int(bool(support)), 'source_role': int(agrees),
                            'typed': int(typed), 'boundary': adjacent, 'clause_edge': edge}
                    choices.append((rank, i, span, cues))
        for pos, (_, i, span, cues) in enumerate(nsmallest(budget, choices)):
            item = dict(predicate=list(p), role=ROLES[i], span=list(span),
                        confidence=.4, evidence=['study22:' + source])
            yield item, dict(cues, order=pos / budget, predicate_strength=candidate['score'])


def extra(inputs, original_keys, source, budget):
    turns, candidates, arguments, context = inputs
    extension = list(propose(turns, candidates, arguments, original_keys, source, budget))
    features = {key(item): vector for item, vector in extension}
    # Filter by the actual engine, without spawning secondary variants from the additions.
    augmented = arguments + [item for item, _ in extension]
    for item, vector in ORIGINAL(turns, candidates, augmented, context, expand=False):
        triple = key(item)
        if triple in features:
            yield item, vector | features[triple]


def train(rows, source, budget):
    """Only fit the incremental offers. The original local and historical scores stay fixed."""
    start = process_time_ns()
    vectors, labels = [], []
    for row in rows:
        data = route(row)
        base = {key(a) for a, _ in ORIGINAL(*data)}
        predicates = {tuple(e['predicate']) for e in row['gold']['events']}
        truth = history(gold(row))
        for item, vector in extra(data, base, source, budget):
            triple = key(item)
            if triple[0] in predicates:
                vectors.append(vector)
                labels.append(int(triple in truth))
    positives = sum(labels)
    if not 0 < positives < len(labels):
        raise ValueError('missing training class')
    ratio = (len(labels) - positives) / positives
    models = {'root': fit(vectors, labels, sqrt(ratio)), 'balanced': fit(vectors, labels, ratio)}
    return models, dict(positive=positives, total=len(labels), cpu_ms=round((process_time_ns()-start)/1e6, 3),
                        models={k: digest(v) for k, v in models.items()})


def expand(turns, candidates, arguments, context, *, source, budget, expand=True):
    """Preserve base features exactly and mark only new historical edges for separate scoring."""
    if not expand:
        raise ValueError('expected standard link route')
    inputs = turns, candidates, arguments, context
    base = set()
    for item, vector in ORIGINAL(*inputs):
        base.add(key(item))
        yield item, vector
    added = set()
    for item, vector in extra(inputs, base, source, budget):
        triple = key(item)
        if triple in base or triple in added or not vector['history']:
            raise AssertionError('duplicate or local offer')
        added.add(triple)
        yield item, dict(vector, incremental=True)


def evaluate(rows, weights, extractor, model):
    """The patched calls are scoped to a single offline, single-threaded experiment."""
    def score(base, vector):
        return probability(model if vector.get('incremental') else base, vector)

    with patch.object(link, 'examples', extractor), patch.object(link, 'probability', score):
        return slots.evaluate(rows, slots.api.predict_engine_candidates, weights)


def compare():
    from scripts.research_mentions22 import report
    before = inputs()
    training, dev = datasets()
    slots.check_auxiliary(training + dev)
    start = process_time_ns()
    reference = link.train()
    if digest(reference)['sha256'] != BASE:
        raise RuntimeError('retrained reference drift')
    baseline = slots.evaluate(dev, slots.api.predict_engine_candidates, reference)
    runs = {'reference': baseline}
    summary = {}
    for source in SOURCES:
        for budget in (8, KEEP):
            name = f'{source}_{budget}'
            models, summary[name] = train(training, source, budget)
            extractor = partial(expand, source=source, budget=budget)
            for method, model in models.items():
                runs[name + '_' + method] = evaluate(dev, reference, extractor, model)
    output = dict(inputs=before, reference=digest(reference), train=summary, dev=report(dev, runs),
                  diagnosis=diagnose(dev, baseline[0]), extra_generative_calls=0)
    if inputs() != before:
        raise RuntimeError('study inputs changed')
    return dict(output, cpu_ms=round((process_time_ns() - start)/1e6, 3), peak_rss_kib=peak_rss_kib())


if __name__ == '__main__':
    print(json.dumps(compare(), ensure_ascii=False, indent=2, sort_keys=True))
