"""Learn predicate boundaries from local shape and overlapping alternatives."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import json
import re

from baselines.s89_b.lattice import HUMAN, TIME
from s90_integrated.schema import utf16_offsets
from s90_lanes.ranking import fit, probability
from s90_lanes.research.spans import BOUNDARY, COMPLEMENTS, PARTICLES, select_intervals
from .fusion import _AUX, _CUES, _FUNCTION, _SUFFIX


_QUESTION = re.compile('怎么|多少|哪|谁|什么|吗|呢|没$')
_MODAL = re.compile('先|再|刚|想|才|又|不|没|未|别|要|能|会|请|在|把|给|被|让|帮|替|向|跟|对|从|到|就')


def _category(char):
    if not char:
        return 'boundary'
    if char in '了着过':
        return 'aspect'
    if char in '我你他她它':
        return 'personal'
    if char in '吗呢吧啊呀呗嘛的':
        return 'tail'
    if _MODAL.fullmatch(char):
        return 'modal'
    if char in COMPLEMENTS:
        return 'complement'
    if char in PARTICLES or char in _FUNCTION or char in _AUX:
        return 'function'
    return 'content'


def vectors(turns, candidates):
    by_turn = defaultdict(list)
    for item in candidates:
        by_turn[item['span'][0]].append(item['span'])
    layout = {}
    for index in by_turn:
        text = turns[index]['text']
        clauses = {position: match.span() for match in BOUNDARY.finditer(text)
                   for position in range(*match.span())}
        anchors = {match.end() for pattern in (HUMAN, TIME, _CUES) for match in pattern.finditer(text)}
        layout[index] = text, utf16_offsets(text), clauses, anchors
    for item in candidates:
        index, lower, upper = item['span']
        text, offsets, clauses, anchors = layout[index]
        start, end = bisect_left(offsets, lower), bisect_left(offsets, upper)
        begin, finish = clauses.get(start, (start, end))
        word = text[start:end]
        left, right = text[max(begin, start - 6):start], text[end:min(end + 6, finish)]
        first, last = _category(word[0]), _category(word[-1])
        before, after = _category(left[-1:]), _category(right[:1])
        width = str(len(word))
        spans = by_turn[index]
        features = {
            'seed': item['score'], 'kind:' + item['kind']: 1, 'width:' + width: 1,
            'cue': int(start in anchors), 'suffix': int(bool(_SUFFIX.match(right))),
            'query': int(bool(_QUESTION.search(right))), 'repeat': int(len(set(word)) < len(word)),
            'first:' + first: 1, 'last:' + last: 1, 'before:' + before: 1, 'after:' + after: 1,
            'prefix:' + str(min(4, start - begin)): 1, 'tail:' + str(min(4, finish - end)): 1,
            'left_shape:' + before + width: 1, 'right_shape:' + width + after: 1,
            'context:' + before + ':' + after: 1, 'shape:' + first + ':' + last: 1,
            'frame:' + width + ':' + str(start in anchors or start == begin) + ':' + after: 1,
            'inner': int(any(lower <= left_edge and right_edge <= upper and (left_edge, right_edge) != (lower, upper)
                             for _, left_edge, right_edge in spans)),
            'left_competitor': int(any(left_edge < lower < right_edge for _, left_edge, right_edge in spans)),
            'right_competitor': int(any(left_edge < upper < right_edge for _, left_edge, right_edge in spans)),
        }
        features.update(('origin:' + cue, 1) for cue in item['evidence'] if cue.startswith('fusion:'))
        yield features


def train(rows, *, pairwise=True):
    from .api import predict_candidates

    samples, labels = [], []
    for row in rows:
        turns = row['turns']
        gold = {tuple(event['predicate']) for event in row['gold']['events']}
        pool = predict_candidates(turns, rerank=False)
        group = [(tuple(item['span']), features) for item, features in zip(pool, vectors(turns, pool), strict=True)]
        for span, features in group:
            samples.append(features)
            labels.append(int(span in gold))
            if pairwise and span in gold:
                for other, rival in group:
                    if (other in gold or other[0] != span[0] or other[1] >= span[2] or other[2] <= span[1]):
                        continue
                    delta = {name: features.get(name, 0) - rival.get(name, 0) for name in features | rival}
                    samples.extend((delta, {name: -value for name, value in delta.items()}))
                    labels.extend((1, 0))
    return fit(samples, labels, positive_cost=2.)


def _overlap(first, second):
    return first[0] == second[0] and first[1] < second[2] and second[1] < first[2]


def compete(turns, candidates, model, *, mode='conserve'):
    if mode not in ('model', 'blend', 'union', 'replace', 'conserve'):
        raise ValueError('unknown competition mode')
    scores = []
    for item, features in zip(candidates, vectors(turns, candidates), strict=True):
        score = probability(model, features)
        if mode == 'blend':
            score = (score + item['score']) / 2
        if mode == 'union':
            score = max(score, item['score'])
        scores.append(dict(predicate=item['span'], confidence=score))
    active = {tuple(item['predicate']) for item in select_intervals(scores, .5)}
    if mode in ('replace', 'conserve'):
        original = {tuple(item['span']): item['score'] for item in candidates
                    if 'fusion:alternative' not in item['evidence']}
        if mode == 'conserve':
            active = {span for span in active if any(_overlap(span, prior) for prior in original)}
        active |= {prior for prior in original if not any(_overlap(prior, span) for span in active)}
        for prediction in scores:
            span = tuple(prediction['predicate'])
            if span in active:
                prediction['confidence'] = max(prediction['confidence'], original.get(span, 0))
    for item, prediction in zip(candidates, scores, strict=True):
        evidence = [cue for cue in item['evidence'] if cue != 'fusion:alternative']
        evidence.append('rank:competition')
        score = prediction['confidence']
        if tuple(item['span']) not in active:
            evidence.append('fusion:alternative')
            score = min(score, .45)
        yield dict(item, evidence=evidence, score=round(score, 6))


if __name__ == '__main__':
    from s90_lanes.eval.dataset import read_rows

    print(json.dumps(train(read_rows('train')), ensure_ascii=False, sort_keys=True, indent=2))
