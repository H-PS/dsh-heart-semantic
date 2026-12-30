"""Train/dev only: predicate-independent span beams and competitive attachment."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from math import ceil
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'reports/s90-final/v3/TAG76-dev.json'
ARMS = ('unary', 'flat', 'path', 'hard', 'cut')
PREDICATES, ARGUMENTS, LINKS = 4, 6, 4


def inputs():
    reference = json.loads(REFERENCE.read_text(encoding='utf8'))
    splits = []
    for split in ('train', 'dev'):
        path = ROOT / 's90_lanes/eval/data' / split / 'rows.jsonl'
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        canonical = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        if sha256(canonical.encode()).hexdigest() != reference['inputs'][split]:
            raise ValueError('not the same research split as the reference')
        splits.append(rows)
    train, dev = splits
    for field in ('family', 'id'):
        if {row[field] for row in train} & {row[field] for row in dev}:
            raise ValueError('train/dev overlap')
    return train, dev, reference['results']['base']['metrics']


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    offsets: tuple
    aligned: bool
    pos: str


def lattice(text, cut):
    offsets, tags, edges = [0], [], {0}
    for char in text:
        offsets.append(offsets[-1] + len(char.encode('utf-16-le')) // 2)
    for word, tag in cut(text):
        if not word or not tag or not text.startswith(word, len(tags)):
            raise ValueError('misaligned tokens')
        tags.extend([tag[0]] * len(word))
        edges.add(len(tags))
    if len(tags) != len(text):
        raise ValueError('incomplete tokens')
    tags = ''.join(tags)
    spans = {}
    for start in range(len(text)):
        for end in range(start + 1, min(len(text), start + 5) + 1):
            pos = tags[start:end]
            span = Span(start, end, (offsets[start], offsets[end]),
                        start in edges and end in edges, pos)
            spans[span] = dict(width=str(end - start), pos=pos, word=text[start:end],
                               left=text[start - 1] if start else '^', right=text[end:end + 1] or '$',
                               context=(tags[start - 1] if start else '^') + '/' + (tags[end:end + 1] or '$'),
                               boundaries=f'{int(start in edges)}{int(end in edges)}:{pos}',
                               first=text[start], last=text[end - 1])
    return tags, spans


def separate(first, second):
    return first.end <= second.start or second.end <= first.start


def pair_features(tags, spans, predicate, argument, path):
    left, right = sorted((predicate, argument), key=lambda item: item.start)
    side = 'before' if left == argument else 'after'
    features = dict(spans[argument], side=side, predicate=predicate.pos,
                    direction=side + ':' + argument.pos, gap=str(min(4, right.start - left.end)))
    if path:
        bridge = tags[left.end:right.start]
        features.update(bridge=side + ':' + bridge, attach=side + ':' + predicate.pos + '/' + argument.pos,
                        corridor=side + ':' + bridge + '/' + argument.pos)
    return features


def targets(events, index):
    predicates, links = set(), set()
    for event in events:
        turn, start, end = event['predicate']
        if turn != index:
            continue
        predicates.add((start, end))
        for role, (owner, left, right) in event['roles'].items():
            if owner == index:
                links.add(((start, end), role, (left, right)))
    return predicates, links


def fit(samples):
    features, labels = zip(*samples)
    vectorizer = DictVectorizer()
    model = LogisticRegression(max_iter=300, random_state=82)
    model.fit(vectorizer.fit_transform(features), labels)
    return vectorizer, model


def train_models(rows, cut):
    samples = defaultdict(list)
    for row in rows:
        for index, turn in enumerate(row['turns']):
            tags, spans = lattice(turn['text'], cut)
            predicates, links = targets(row['gold']['events'], index)
            arguments = {argument for _, _, argument in links}
            roles = {(predicate, argument): role for predicate, role, argument in links}
            if len(roles) != len(links):
                raise ValueError('multi-label pair outside this study')
            for span, features in spans.items():
                samples['argument'].append((features, span.offsets in arguments))
                if span.end - span.start <= 3:
                    samples['predicate'].append((features, span.offsets in predicates))
                if span.offsets not in predicates:
                    continue
                for argument in spans:
                    if separate(span, argument):
                        label = roles.get((span.offsets, argument.offsets), 'null')
                        for mode in ('flat', 'path'):
                            pair = pair_features(tags, spans, span, argument, mode == 'path')
                            samples[mode].append((pair, label))
    return {name: fit(items) for name, items in samples.items()}


def beam(model, spans, width, size):
    candidates = [span for span in spans if span.end - span.start <= width]
    if not candidates:
        return {}
    vectorizer, classifier = model
    matrix = vectorizer.transform([spans[span] for span in candidates])
    scores = dict(zip(candidates, classifier.predict_proba(matrix)[:, 1].tolist(), strict=True))
    return {span: scores[span] for span in sorted(scores, key=scores.get, reverse=True)[:size]}


def support(scores, links):
    """Split each argument's vote between plausible hosts, retaining a null vote."""
    totals, best = Counter(), Counter()
    for predicate, argument, _, weight in links:
        totals[argument] += weight
    for predicate, argument, _, weight in links:
        key = predicate, argument.end <= predicate.start
        best[key] = max(best[key], weight / (1 + totals[argument]))
    return {span: prior + (best[span, True] + best[span, False]) / 2
            for span, prior in scores.items()}


def propose(text, models, cut, arm):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    tags, spans = lattice(text, cut)
    if arm == 'hard':
        spans = {span: features for span, features in spans.items() if span.aligned}
    scores = beam(models['predicate'], spans, 3, PREDICATES)
    arguments = beam(models['argument'], spans, 5, ARGUMENTS)
    barriers = list(scores)[:2] if arm == 'cut' else []
    pairs = [(predicate, argument) for predicate in scores for argument in arguments
             if separate(predicate, argument) and all(separate(argument, other) for other in barriers)]
    links = []
    if pairs:
        use_path = arm != 'flat'
        vectorizer, classifier = models['path' if use_path else 'flat']
        features = [pair_features(tags, spans, pred, arg, use_path) for pred, arg in pairs]
        probabilities = classifier.predict_proba(vectorizer.transform(features))
        labels = list(classifier.classes_)
        probabilities[:, labels.index('null')] = 0
        for (predicate, argument), distribution in zip(pairs, probabilities, strict=True):
            selected = distribution.argmax()
            links.append((predicate, argument, labels[selected], float(distribution[selected])))
    ranking = scores if arm == 'unary' else support(scores, links)
    order = sorted(scores, key=ranking.get, reverse=True)
    triples = []
    for predicate in order:
        options = sorted((link for link in links if link[0] == predicate), key=lambda link: -link[3])
        triples.extend((predicate.offsets, role, argument.offsets) for _, argument, role, _ in options[:LINKS])
    return [span.offsets for span in order], {span.offsets for span in arguments}, set(triples), len(pairs)


def measure(prediction, predicates, links):
    order, arguments, triples, pairs = prediction
    counts = Counter(turns=1, candidates=len(order), hits=len(predicates.intersection(order)),
                     gold=len(predicates), triples=len(triples), local=len(links), pairs=pairs,
                     top1=len(predicates.intersection(order[:1])), top2=len(predicates.intersection(order[:2])),
                     top1_links=sum(item[0] in order[:1] for item in triples & links),
                     negative_offers=int(not predicates and bool(order)))
    for predicate, role, argument in links:
        if predicate not in order:
            counts['missing_predicate'] += 1
        elif argument not in arguments:
            counts['missing_argument'] += 1
        elif (predicate, role, argument) in triples:
            counts['exact'] += 1
        elif any(owner == predicate and span == argument for owner, _, span in triples):
            counts['wrong_type'] += 1
        else:
            counts['pruned'] += 1
    return counts


def study():
    if version('jieba') != '0.42.1':
        raise RuntimeError('unexpected jieba version')
    start = perf_counter_ns()
    from jieba.posseg import cut
    list(cut('研究边界'))
    cold_ms = (perf_counter_ns() - start) / 1e6
    train, dev, baseline = inputs()
    start = process_time_ns()
    models = train_models(train, cut)
    training_ms = (process_time_ns() - start) / 1e6
    counts, timings = defaultdict(Counter), defaultdict(list)
    changes = defaultdict(Counter)
    for row in dev:
        for index, turn in enumerate(row['turns']):
            shift = len(timings['path']) % len(ARMS)
            outputs = {}
            for arm in ARMS[shift:] + ARMS[:shift]:
                start = process_time_ns()
                outputs[arm] = propose(turn['text'], models, cut, arm)
                timings[arm].append((process_time_ns() - start) / 1e6)
            predicates, links = targets(row['gold']['events'], index)
            for arm, output in outputs.items():
                counts[arm].update(measure(output, predicates, links))
            for other in ('unary', 'flat', 'cut'):
                before, after = outputs[other], outputs['path']
                gain = len(predicates.intersection(after[0][:1])) - len(predicates.intersection(before[0][:1]))
                changes[other].update(gain=int(gain > 0), loss=int(gain < 0),
                                      new_links=len((after[2] - before[2]) & links),
                                      lost_links=len((before[2] - after[2]) & links))
    for arm, values in timings.items():
        ordered = sorted(values)
        counts[arm]['cpu_us_p50_p95'] = [round(1000 * ordered[ceil(len(values) * quantile) - 1])
                                          for quantile in (.50, .95)]
    if counts['path']['gold'] != baseline['predicate_candidates_gold'] or counts['path']['turns'] != baseline['turns']:
        raise ValueError('reference population differs')
    keys = ('predicate_candidate_precision', 'predicate_candidates_hit', 'candidate_pool_per_turn',
            'predicate_hit', 'role_misses', 'argument_oracle_hit', 'argument_oracle_gold')
    return dict(reference={key: baseline[key] for key in keys}, arms=dict(counts), path_vs=dict(changes),
                jieba_first_wall_ms=round(cold_ms, 2), fit_cpu_ms=round(training_ms, 2),
                coefficients_bytes={name: model.coef_.nbytes + model.intercept_.nbytes
                                    for name, (_, model) in models.items()},
                rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, generative_calls=0)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        print(json.dumps(study(), sort_keys=True, allow_nan=False, indent=2))
