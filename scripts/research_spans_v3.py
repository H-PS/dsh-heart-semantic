"""CPU train/dev ablation. Run with python -B -m scripts.research_spans_v3.

The first table describes *opportunities*, including unsafe historical candidates.
The second one measures actual candidate-route predictions after the same tracker,
role conflict solver, scope handling and links policy as the engine. Neither table
is an independent evaluation. No production files or models are updated.
"""

from collections import Counter, defaultdict
import hashlib
from itertools import zip_longest
import json
from math import ceil, sqrt
from pathlib import Path
import re
import resource
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_integrated.schema import utf16_offsets
from s90_lanes.argument import link
from s90_lanes.argument.api import predict_arguments
from s90_lanes.crossturn.api import resolve
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue, _seed_events
from s90_lanes.predicate.api import predict_candidates
from s90_lanes.ranking import coefficients, probability
from scripts.research_v3 import history_errors, key


BUDGETS = (4, 12, 24)
MAX_WIDTH = 6
MAX_SEEDS = 36
MAX_TEMPLATES = 96
BREAK = re.compile(r'[\s，,。！？!?；;：:“”"]')


def gold(row):
    return {(tuple(event['predicate']), role, tuple(span))
            for event in row['gold']['events'] for role, span in event['roles'].items()}


def geometry(turns):
    texts = [turn['text'] for turn in turns]
    offsets = [utf16_offsets(text) for text in texts]
    indices = [{offset: index for index, offset in enumerate(line)} for line in offsets]
    return texts, offsets, indices


def anchors(texts, current, left, right):
    yield 'before', current, left
    yield 'after', current, right
    for turn in range(current, max(-1, current - 3), -1):
        yield 'head', turn, 0
        yield 'tail', turn, len(texts[turn])


def edges(text, start, end):
    return (text[start - 1] if start else '^', text[end] if end < len(text) else '$')


def fit(rows):
    counts = Counter()
    margins = defaultdict(Counter)
    for row in rows:
        texts, _, indices = geometry(row['turns'])
        for predicate, role, span in sorted(gold(row)):
            current, left, right = predicate
            source, start, end = span
            start, end = indices[source][start], indices[source][end]
            if end - start > MAX_WIDTH:
                continue
            for name, turn, origin in anchors(texts, current, indices[current][left], indices[current][right]):
                if source != turn or max(abs(start - origin), abs(end - origin)) > 12:
                    continue
                key = (name, current - turn, start - origin, end - origin, role)
                counts[key] += 1
                for side, char in enumerate(edges(texts[source], start, end)):
                    margins[key][side, char] += 1
    return [(key, count, margins[key]) for key, count in counts.most_common(MAX_TEMPLATES)]


def edits(seeds, indices):
    for rank, (role, (turn, left, right)) in enumerate(seeds[:MAX_SEEDS]):
        start, end = indices[turn][left], indices[turn][right]
        for width in (2, 1, 3, 4):
            if end - start > width:
                yield rank + abs(2 - width), role, turn, start, start + width
                yield rank + abs(2 - width), role, turn, end - width, end
        yield rank + 2, role, turn, start - 1, end
        yield rank + 2, role, turn, start, end + 1


def transfer(texts, current, left, right, model):
    origins = {(name, current - turn): origin for name, turn, origin in anchors(texts, current, left, right)}
    for (name, age, begin, finish, role), count, margins in model:
        if age > current:
            continue
        origin = origins[name, age]
        turn = current - age
        start, end = origin + begin, origin + finish
        if 0 <= start < end <= len(texts[turn]):
            support = sum(margins[side, char] for side, char in enumerate(edges(texts[turn], start, end)))
            yield -(count + 2 * support), role, turn, start, end


def shortlist(proposals, layout, predicate, base):
    texts, offsets, _ = layout
    current, left, right = predicate
    result = []
    seen = set(base)
    for _, role, turn, start, end in sorted(proposals):
        if not (0 <= turn <= current and 0 <= start < end <= len(texts[turn])):
            continue
        if end - start > MAX_WIDTH or BREAK.search(texts[turn], start, end):
            continue
        span = turn, offsets[turn][start], offsets[turn][end]
        if turn == current and span[1] < right and span[2] > left:
            continue
        if (role, span) not in seen:
            seen.add((role, span))
            result.append((role, span))
            if len(result) == max(BUDGETS):
                break
    return result


def propose(turns, candidates, arguments, model, timings, source='mix'):
    if source not in ('edit', 'anchor', 'mix'):
        raise ValueError('unknown proposal source')
    started = process_time_ns()
    layout = geometry(turns)
    texts, _, indices = layout
    seeds = {tuple(item['span']): [] for item in candidates}
    for item in sorted(arguments, key=lambda item: -item['confidence']):
        seeds[tuple(item['predicate'])].append((item['role'], tuple(item['span'])))
    pools = {predicate: set(items) for predicate, items in seeds.items()}
    timings['prepare'].append(process_time_ns() - started)
    started = process_time_ns()
    local = {pred: [] if source == 'anchor' else shortlist(edits(seeds[pred], indices), layout, pred, pool)
             for pred, pool in pools.items()}
    timings['edit'].append(process_time_ns() - started)
    started = process_time_ns()
    learned = {}
    for pred, pool in pools.items():
        if source == 'edit':
            learned[pred] = []
            continue
        turn, left, right = pred
        proposals = transfer(texts, turn, indices[turn][left], indices[turn][right], model)
        learned[pred] = shortlist(proposals, layout, pred, pool)
    timings['anchor'].append(process_time_ns() - started)
    return pools, local, learned


def reason(role, span, pool):
    if (role, span) in pool:
        return 'hit'
    if any(other == span for _, other in pool):
        return 'label'
    overlaps = {label for label, other in pool if other[0] == span[0]
                and other[1] < span[2] and span[1] < other[2]}
    if overlaps:
        return 'boundary' if role in overlaps else 'both'
    if not any(label == role for label, _ in pool):
        return 'no_role'
    if not any(label == role and other[0] == span[0] for label, other in pool):
        return 'no_source'
    return 'disjoint'


def interleave(local, learned):
    return list(dict.fromkeys(item for pair in zip_longest(local, learned) for item in pair if item))


def variants(base, local, learned):
    yield 'base', base
    mixed = interleave(local, learned)
    for name, items in [('edit', local), ('anchor', learned), ('mix', mixed)]:
        for budget in BUDGETS:
            pool = base.union(items[:budget])
            assert len(pool) <= len(base) + budget
            yield f'{name}{budget}', pool


def quantiles(values):
    ordered = sorted(values)
    return [ordered[ceil(len(ordered) * fraction) - 1] for fraction in (.5, .95, .99, 1)]


def fold(row):
    return int.from_bytes(hashlib.sha256(row['family'].encode()).digest()[:4], 'big') % 5


def fit_templates(train):
    held_out = [fit(row for row in train if fold(row) != held) for held in range(5)]
    return held_out, fit(train)


def evaluate(rows, models):
    totals = Counter(rows=len(rows))
    diagnosis = defaultdict(Counter)
    by_role = defaultdict(Counter)
    scores = defaultdict(Counter)
    recovered = defaultdict(Counter)
    widths = defaultdict(list)
    timings = defaultdict(list)
    for row in rows:
        turns = row['turns']
        started = process_time_ns()
        candidates = predict_candidates(turns)
        arguments = predict_arguments(turns, candidates)
        timings['default'].append(process_time_ns() - started)
        pools, local, learned = propose(turns, candidates, arguments, models[fold(row)], timings)
        targets = defaultdict(list)
        expected = {tuple(event['predicate']) for event in row['gold']['events']}
        totals.update(turns=len(turns), predicates=len(pools), gold_predicates=len(expected),
                      hit_predicates=len(expected.intersection(pools)))
        for pred, role, span in gold(row):
            scope = 'history' if span[0] < pred[0] else 'current'
            bucket = reason(role, span, pools[pred]) if pred in pools else 'no_predicate'
            diagnosis[scope][bucket] += 1
            by_role[f'{scope}.{role}'][bucket] += 1
            if pred in pools:
                targets[pred].append((scope, role, span, bucket))
                if not any(label == role for label, _ in pools[pred]):
                    totals[f'{scope}_missing_role_anywhere'] += 1
                if bucket != 'hit':
                    pair = role, span
                    membership = (pair in local[pred], pair in learned[pred])
                    totals[{(True, True): 'shared', (True, False): 'edit_only',
                            (False, True): 'anchor_only', (False, False): 'neither'}[membership]] += 1
        for pred, pool in pools.items():
            for name, variant in variants(pool, local[pred], learned[pred]):
                widths[name].append(len(variant))
                for scope, role, span, bucket in targets[pred]:
                    if (role, span) in variant:
                        scores[name][scope] += 1
                        if bucket != 'hit':
                            recovered[name][bucket] += 1
                    if any(other == span for _, other in variant):
                        scores[name]['unlabeled'] += 1
    total = sum(counts.total() for counts in diagnosis.values())
    reachable = total - sum(counts['no_predicate'] for counts in diagnosis.values())
    totals.update(gold=total, reachable=reachable)
    summary = {}
    for name, values in widths.items():
        score = scores[name]
        hits = score['current'] + score['history']
        assert hits <= score['unlabeled'] <= reachable
        assert hits == scores['base']['current'] + scores['base']['history'] + recovered[name].total()
        summary[name] = dict(score, hits=hits, width=sum(values), added=sum(values) - sum(widths['base']),
                             coverage=round(hits / total, 6) if total else None,
                             conditional=round(hits / reachable, 6) if reachable else None,
                             perfect_selection_f1=round(2 * hits / (total + hits), 6) if total else None,
                             width_quantiles=quantiles(values))
    return dict(totals=totals, diagnosis=diagnosis, by_role=by_role, scores=summary, recovered=recovered,
                cpu_ms={name: [round(value / 1e6, 4) for value in quantiles(values)]
                        for name, values in timings.items()})


def extend(turns, candidates, arguments, model, budget, source='mix'):
    """Attach low-prior offers after tracker seeding. Never propagate edited links."""
    if source not in ('mix', 'edit', 'anchor', 'link') or (source == 'link' and budget):
        raise ValueError('unknown proposal source or incompatible budget')
    if type(budget) is not int or budget not in (0, *BUDGETS):
        raise ValueError('unknown span budget')
    if budget == 0:
        return arguments
    pools, local, learned = propose(turns, candidates, arguments, model, defaultdict(list), source)
    extra = []
    for pred in pools:
        for index, (role, span) in enumerate(interleave(local[pred], learned[pred])[:budget]):
            pair = role, span
            cues = ['span:edit'] if pair in local[pred] else []
            if pair in learned[pred]:
                cues.append('span:anchor')
            # Added spans must not qualify as explicit anchors or local vetoes.
            # A hard speaker, segment or revision veto remains in link.examples.
            extra.append(dict(predicate=list(pred), role=role, span=list(span),
                              confidence=.4 - index / 100, evidence=cues))
    return arguments + extra


def features(turns, candidates, arguments, context, model, budget, source='mix'):
    """Use bounded contextual evidence, never a family or example identifier."""
    additions = extend(turns, candidates, arguments, model, budget, source)
    if source == 'link':
        yield from link.examples(turns, candidates, additions, context)
        return
    texts, _, idx = geometry(turns)
    active = defaultdict(list)
    for c in candidates:
        if 'fusion:alternative' not in c['evidence']:
            t, lo, hi = c['span']
            active[t].append((idx[t][lo], idx[t][hi]))
    for item, v in link.examples(turns, candidates, additions, context):
        (t, pl, pr), role, (s, l, r) = key(item)
        start, end = idx[s][l], idx[s][r]
        left, right = idx[t][pl], idx[t][pr]
        before, after = edges(texts[s], start, end)
        if s == t:
            gap = left - end if end <= left else start - right
            v['gap'] = min(gap, 6)
            v['adjacent'] = int(gap == 0)
        v.update({cue: 1 for cue in item['evidence'] if cue.startswith('span:')})
        v['frame_left'] = int(any(pr == start for _, pr in active[s]))
        v['frame_right'] = int(any(pl == end for pl, _ in active[s]))
        for name, value in [('left', before), ('right', after), ('start', texts[s][start]),
                            ('end', texts[s][end - 1]), ('size', end - start)]:
            v[f'{name}={value}'] = 1
            v[f'{role}:{name}={value}'] = 1
        yield item, v


def train_rankers(rows, models, budget, *, source='mix', include_unmatched=False):
    """The boundary estimator never sees the current training family."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    samples = {'history': ([], []), 'local': ([], [])}
    started = process_time_ns()
    for row in rows:
        turns = row['turns']
        candidates = predict_candidates(turns)
        arguments = predict_arguments(turns, candidates)
        context = resolve(turns, _seed_events(candidates, arguments))
        positive = gold(row)
        predicates = {tuple(e['predicate']) for e in row['gold']['events']}
        for item, vector in features(turns, candidates, arguments, context, models[fold(row)], budget, source):
            if include_unmatched or tuple(item['predicate']) in predicates:
                examples, labels = samples['history' if vector['history'] else 'local']
                examples.append(vector)
                labels.append(int(key(item) in positive))
    weights = {'balanced': {}, 'sqrt': {}}
    stats = {}
    for scope, (examples, labels) in samples.items():
        positive_count = sum(labels)
        if not 0 < positive_count < len(labels):
            raise ValueError(f'{scope} needs both positive and negative samples')
        ratio = (len(labels) - positive_count) / positive_count
        stats[scope] = dict(total=len(labels), positives=positive_count)
        vectorizer = DictVectorizer()
        matrix = vectorizer.fit_transform(examples)
        # liblinear requires int32, including when DictVectorizer returns csr_array.
        if max(*matrix.shape, matrix.nnz) >= 2 ** 31:
            raise OverflowError('matrix exceeds liblinear index capacity')
        matrix.indices = matrix.indices.astype('int32', copy=False)
        matrix.indptr = matrix.indptr.astype('int32', copy=False)
        for name, cost in [('balanced', ratio), ('sqrt', sqrt(ratio))]:
            classifier = LogisticRegression(C=.35, solver='liblinear', random_state=90,
                                            class_weight={0: 1., 1: cost}, max_iter=500)
            classifier.fit(matrix, labels)
            coefs = dict(zip(vectorizer.get_feature_names_out(), classifier.coef_[0], strict=True))
            coefs['bias'] = classifier.intercept_[0]
            weights[name][scope] = {k: round(float(v), 8) for k, v in coefs.items()}
    stats['cpu_ms'] = round((process_time_ns() - started) / 1e6, 4)
    stats['models'] = {}
    for name, params in weights.items():
        data = json.dumps(params, sort_keys=True, ensure_ascii=False).encode()
        stats['models'][name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    return weights, stats


def ranked(turns, candidates, arguments, context, model, budget, weights, source='mix'):
    """Keep the same per-role limit and explicit null competitor as the engine."""
    proposals = defaultdict(list)
    for item, vector in features(turns, candidates, arguments, context, model, budget, source):
        score = probability(weights['history' if vector['history'] else 'local'], vector)
        proposals[key(item)[:2]].append(dict(item, confidence=round(score, 6),
                                             evidence=[*item['evidence'], link._MARKER]))
    return [a for slot in sorted(proposals) for a in
            sorted(proposals[slot], key=lambda a: (-a['confidence'], a['span']))[:link._LIMIT]]


def leave_one_out(families):
    """Micro F1 without each family, without averaging rounded family scores."""
    hits = sum(score['role_hit'] for score in families.values())
    denominator = sum(score['role_gold'] + score['role_predicted'] for score in families.values())
    return {family: 2 * (hits - score['role_hit']) / remaining
            for family, score in families.items()
            if (remaining := denominator - score['role_gold'] - score['role_predicted']) > 0}


def trial(rows, model, budget, weights, reference=None, *, source='mix'):
    original = link.refine
    calls = 0
    replay = []

    def refine(turns, candidates, arguments, context):
        nonlocal calls
        calls += 1
        if weights is None:
            extended = extend(turns, candidates, arguments, model, budget, source)
            replay.append((turns, candidates, extended, context))
            return original(turns, candidates, extended, context)
        return ranked(turns, candidates, arguments, context, model, budget, weights, source)

    results, cpu, wall = [], [], []
    with patch.object(link, 'refine', refine):
        for row in rows:
            wall_start = perf_counter_ns()
            start = process_time_ns()
            output = analyze_dialogue(row['turns'], {'mode': 'candidate'})
            cpu.append(process_time_ns() - start)
            wall.append(perf_counter_ns() - wall_start)
            diag = output['diagnostics']
            if (calls != len(results) + 1 or diag['errors'] or diag['selected'] != 'candidate'
                    or diag['role_decoder'] != link._MARKER):
                raise RuntimeError('degraded trial')
            results.append(output)
    scores = score_all(rows, results)
    metrics = {k: scores[k] for k in (
        'predicate_hit', 'predicate_predicted', 'predicate_f1', 'predicate_precision', 'predicate_recall',
        'role_f1', 'role_hit', 'role_predicted', 'role_precision', 'role_recall', 'by_role',
        'attribute_misses', 'factuality_accuracy', 'source_accuracy', 'memory_eligible_accuracy',
        'turn_accuracy', 'negative', 'negative_accuracy', 'negated_f1', 'quoted_f1', 'hypothetical_f1',
        'argument_oracle_hit', 'historical_role_hit', 'historical_role_predicted',
        'historical_role_precision', 'historical_role_recall', 'historical_wrong_reference_rate',
        'complete_event_accuracy', 'strict_complete_event_accuracy', 'role_misses', 'refusal_rate')}
    metrics['daily'] = scores['by_domain'].get('daily', {}).get('role_f1')
    metrics['domain_f1'] = {name: values['role_f1'] for name, values in scores['by_domain'].items()}
    reachable = scores['role_hit'] + scores['role_misses']['wrong_choice']
    metrics['fixed_predicate_f1_bound'] = (round(2 * reachable / (scores['role_gold'] + reachable), 6)
                                           if scores['role_gold'] else None)
    if replay:
        funnel = Counter()
        for row, inputs in zip(rows, replay, strict=True):
            raw = set(map(key, inputs[2]))
            eligible = {key(item) for item, _ in link.examples(*inputs)}
            expected = gold(row)
            funnel.update(raw=len(expected & raw), removed=len((expected & raw) - eligible),
                          generated=len((expected & eligible) - raw), before_limit=len(expected & eligible),
                          history_before_limit=sum(span[0] < pred[0] for pred, _, span in expected & eligible))
        metrics['funnel'] = funnel
    metrics['history'] = history_errors(rows, results)
    metrics['width'] = sum(len(r['argument_candidates']) for r in results)
    metrics['history_pool'] = sum(sum(1 for p, _, span in gold(row).intersection(map(key, result['argument_candidates']))
                                     if span[0] < p[0])
                                  for row, result in zip(rows, results, strict=True))
    metrics['cpu_ms'] = [round(value / 1e6, 4) for value in quantiles(cpu)]
    metrics['wall_ms'] = [round(value / 1e6, 4) for value in quantiles(wall)]
    metrics['dialogues_per_s'] = round(len(rows) * 1e9 / sum(wall), 2)
    family_scores = {}
    for family in sorted({r['family'] for r in rows}):
        indices = [i for i, r in enumerate(rows) if r['family'] == family]
        family_scores[family] = score_all([rows[i] for i in indices], [results[i] for i in indices])
    if reference is not None:
        prior, current = leave_one_out(reference), leave_one_out(family_scores)
        differences = [current[family] - prior[family] for family in current.keys() & prior.keys()]
        if differences:
            metrics['drop_one_family_f1_delta'] = [round(value, 6) for value in (min(differences), max(differences))]
        metrics['family_delta'] = {}
        for k in ('role_f1', 'historical_role_hit', 'strict_complete_event_accuracy'):
            delta = [family_scores[f][k] - reference[f][k] for f in family_scores]
            metrics['family_delta'][k] = dict(up=sum(d > 0 for d in delta), down=sum(d < 0 for d in delta),
                                              equal=delta.count(0))
    return metrics, family_scores


def experiments(train, dev, out_of_fold, full):
    report = {'fit': {}, 'trials': {}}
    analyze_dialogue(dev[0]['turns'], {'mode': 'candidate'})
    trials = report['trials']
    trials['v3'], reference = trial(dev, full, 0, None)
    for source, budget in [('link', 0), ('mix', 0), ('edit', 12), ('anchor', 12), ('mix', 12), ('mix', 24)]:
        route = f'{source}{budget}'
        if budget:
            trials[f'{route}_frozen'], _ = trial(dev, full, budget, None, reference, source=source)
        for include_unmatched in ([False, True] if source == 'mix' and not budget else [False]):
            prefix = route + ('_all' if include_unmatched else '')
            models, report['fit'][prefix] = train_rankers(
                train, out_of_fold, budget, source=source, include_unmatched=include_unmatched)
            for name, weights in models.items():
                trials[f'{prefix}_{name}'], _ = trial(dev, full, budget, weights, reference, source=source)
                if not budget:
                    for scope in ('history', 'local'):
                        hybrid = {**coefficients('role_rank'), scope: weights[scope]}
                        trials[f'{prefix}_{name}_{scope}'], _ = trial(
                            dev, full, budget, hybrid, reference, source=source)
    return report


def hashes():
    files = ['argument/link.py', 'argument/api.py', 'argument/spans.py', 'argument/rank.py',
             'argument/weights.json', 'role_rank.json', 'ranking.py', 'joint/api.py', 'joint/scope.py',
             'integration/api.py', 'integration/views.py', 'crossturn/api.py', 'predicate/api.py',
             'predicate/model.py', 'predicate/features.py', 'predicate/fusion.py',
             'predicate/data/synthetic_dialogues.py', 'research/core.py', 'research/spans.py',
             '../s90_integrated/schema.py', '../baselines/s89_b/lattice.py', '../scripts/research_v3.py',
             '../scripts/research_spans_v3.py', 'eval/api.py', 'eval/dataset.py',
             'eval/data/train/rows.jsonl', 'eval/data/dev/rows.jsonl']
    root = Path(__file__).resolve().parents[1] / 's90_lanes'
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}


def main():
    initial = hashes()
    train, dev = read_rows('train'), read_rows('dev')
    for field in ('family', 'id'):
        if {row[field] for row in train}.intersection(row[field] for row in dev):
            raise ValueError(f'train/dev {field} overlap')
    started = process_time_ns()
    out_of_fold, full = fit_templates(train)
    fit_ms = (process_time_ns() - started) / 1e6
    started = perf_counter_ns()
    analyze_dialogue(dev[0]['turns'], {'mode': 'candidate'})
    first_call_ms = (perf_counter_ns() - started) / 1e6
    report = {'fit_ms': round(fit_ms, 4), 'templates': len(full), 'input_sha256': initial,
              'first_call_wall_ms': round(first_call_ms, 4),
              'manifest_sha256': hashlib.sha256(json.dumps(initial, sort_keys=True).encode()).hexdigest(),
              'generation_calls': 0, 'families_per_fold': Counter(fold({'family': family}) for family
                                                                in {r['family'] for r in train}),
              'train': evaluate(train, out_of_fold), 'dev': evaluate(dev, [full] * 5),
              'joint': experiments(train, dev, out_of_fold, full),
              'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    if hashes() != initial:
        raise RuntimeError('inputs changed during experiment')
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
