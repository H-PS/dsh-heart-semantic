"""Exact conditional paths over the small, original-text predicate lattice."""
from bisect import bisect_left
from collections import Counter, defaultdict
from math import exp

from s90_integrated.schema import utf16_offsets, validate_span
from s90_lanes.argument.spans import MARK, PLACE, POST, RESULTATIVE, TIME, predicate_kind
from s90_lanes.research.spans import BOUNDARY
from .competition import _category, vectors
from .fusion import _PER_TURN


def _parts(turns, pool):
    groups = defaultdict(list)
    seen = set()
    for index, item in enumerate(pool):
        span = tuple(validate_span(item['span'], turns))
        if span in seen:
            raise ValueError('duplicate segment span')
        seen.add(span)
        groups[span[0]].append(index)
    for turn, indices in groups.items():
        if len(indices) > _PER_TURN:
            raise ValueError('unbounded segment lattice')
        text = turns[turn]['text']
        offsets = utf16_offsets(text)
        spans = {index: tuple(bisect_left(offsets, edge) for edge in pool[index]['span'][1:])
                 for index in indices}
        for match in BOUNDARY.finditer(text):
            members = [index for index, (start, end) in spans.items()
                       if match.start() <= start < end <= match.end()]
            if members:
                yield text, match.span(), {index: spans[index] for index in sorted(members, key=spans.get)}


def _local(text, bounds, edges, base, prior):
    start, end = edges
    left = text[max(bounds[0], start - 8):start]
    right = text[end:min(bounds[1], end + 8)]
    word = text[start:end]
    features = dict(base)
    if not prior:
        features.pop('seed')
        features.pop('origin:fusion:alternative', None)
    features.update({
        'type:' + predicate_kind(word): 1, 'verb_particle': int(bool(MARK.fullmatch(word))),
        'verb_location': int(bool(PLACE.search(word))), 'post': int(bool(POST.match(right))),
        'result': int(word[-1] in RESULTATIVE and len(word) > 1),
        'clause_mark': int(bool(MARK.search(left))), 'time': int(bool(TIME.fullmatch(word))),
        'left_bound:' + _category(left[-2:-1]) + ':' + _category(left[-1:]): 1,
        'right_bound:' + _category(right[:1]) + ':' + _category(right[1:2]): 1,
        'before_char:' + left[-1:]: 1, 'after_char:' + right[:1]: 1,
        'first_char:' + word[0]: 1, 'last_char:' + word[-1]: 1,
    })
    return features


def lattice(turns, pool, *, prior=True, structure=True):
    """Generate disjoint paths including the null path; at most 2**8 per clause."""
    yield from _paths(turns, pool, list(_parts(turns, pool)), prior, structure)


def _paths(turns, pool, parts, prior, structure):
    unary = list(vectors(turns, pool))
    for text, bounds, members in parts:
        paths = {(): Counter()}
        for index, edges in members.items():
            local = _local(text, bounds, edges, unary[index], prior)
            additions = {}
            for path, features in paths.items():
                if path and members[path[-1]][1] > edges[0]:
                    continue
                combined = features.copy()
                combined.update(local)
                if structure and path:
                    gap = edges[0] - members[path[-1]][1]
                    combined['gap:' + str(min(3, gap))] += 1
                additions[path + (index,)] = combined
            paths.update(additions)
        for path, features in paths.items():
            features['count'] = len(path)
            if structure:
                features['size:' + str(min(2, len(path)))] = 1
                if not path:
                    features['bare_length:' + str(min(6, bounds[1] - bounds[0]))] = 1
        yield tuple(members), paths


def decide(paths, weights):
    scores = {path: sum(value * weights.get(name, 0.) for name, value in features.items())
              for path, features in paths.items()}
    best = max(scores, key=scores.get)
    result = {}
    for index in best:
        other = max(score for path, score in scores.items() if index not in path)
        result[index] = 1 / (1 + exp(other - scores[best]))
    return result


def rerank(turns, pool, reference, model, *, policy='path'):
    if policy not in ('path', 'empty', 'backoff', 'union', 'agree', 'anchor'):
        raise ValueError('unknown segment policy')
    if len(pool) != len(reference) or any(item['span'] != prior['span'] for item, prior in zip(pool, reference)):
        raise ValueError('segment reference mismatch')
    output = list(reference)
    parts = list(_parts(turns, pool))
    covered = {index for _, _, members in parts for index in members}
    # A mixed-script seed can cross the edge of a Han segment. Retain its
    # original interval and never activate a conflicting alternative there.
    fixed = defaultdict(list)
    for index, item in enumerate(reference):
        if index not in covered and 'fusion:alternative' not in item['evidence']:
            t, start, end = item['span']
            fixed[t].append((start, end))
    if policy == 'empty':
        parts = [part for part in parts if all('fusion:alternative' in reference[index]['evidence']
                                                for index in part[2])]
        if not parts:
            return output
    for indices, paths in _paths(turns, pool, parts, model['prior'], model['structure']):
        if fixed:
            blocked = set()
            for index in indices:
                t, start, end = pool[index]['span']
                if any(left < end and start < right for left, right in fixed.get(t, ())):
                    blocked.add(index)
            if blocked:
                paths = {path: features for path, features in paths.items() if blocked.isdisjoint(path)}
        selected = decide(paths, model['weights'])
        original = {index for index in indices if 'fusion:alternative' not in reference[index]['evidence']}
        if policy == 'backoff' and not selected:
            continue
        if policy in ('agree', 'anchor') and original:
            if not selected or not original.issuperset(selected):
                continue
            if policy == 'anchor':
                for index in original - selected.keys():
                    if {'fusion:b-lexicon', 'lexicon_seed'}.intersection(reference[index]['evidence']):
                        selected[index] = reference[index]['score']
        for index in indices:
            item = reference[index]
            _, start, end = item['span']
            if policy == 'union' and index in original and not any(
                    start < pool[other]['span'][2] and pool[other]['span'][1] < end for other in selected):
                continue
            evidence = [cue for cue in item['evidence'] if cue != 'fusion:alternative']
            evidence.append('rank:segment')
            if index in selected:
                score = max(selected[index], item['score'])
            else:
                evidence.append('fusion:alternative')
                score = min(item['score'], .45)
            output[index] = dict(item, evidence=evidence, score=round(score, 6))
    return output
