"""Opt-in typed BIO competition. The inference path needs only the standard library."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import inf, log, ulp
from pathlib import Path

from s90_integrated.schema import utf16_offsets, validate_span, validate_turns
from s90_lanes.argument import spans
from .competition import _category


MODEL = Path(__file__).with_name('bio_guard.json')
MODEL_SHA256 = '1afd7c88dfb7723020f2e46031a20863bedbaf984668920ff08abaff39feba7b'
ALTERNATIVE = 'fusion:alternative'
POLICY = 'bio-forced-v1'
MAX_TURN = 256
MAX_TOTAL = 4096


@lru_cache(maxsize=1)
def load_model():
    """Only load the reviewed train artifact. Do not refit or read labels at inference."""
    raw = MODEL.read_bytes()
    if sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError('unexpected BIO artifact')
    return json.loads(raw)


def features(turns, pool, *, selected=None):
    """Use the unranked fusion lattice and unchanged code points, not gold boundaries."""
    anchors = defaultdict(dict)
    for proposal in pool:
        turn, left, right = proposal['span']
        for side, position in [('open', left), ('close', right)]:
            cell = anchors[turn, position]
            cell[side + str(min(right - left, 3))] = proposal['score']
            if ALTERNATIVE not in proposal['evidence']:
                cell[side + ':primary'] = 1.
    for index, turn in enumerate(turns):
        if selected is not None and index not in selected:
            yield []
            continue
        text = turn['text']
        offsets = utf16_offsets(text)
        marks = defaultdict(dict)
        for pattern, name in ((spans.TIME, 'time'), (spans.PERSON, 'person'),
                              (spans.CLASSIFIER, 'quantity'), (spans.MARK, 'case')):
            for match in pattern.finditer(text):
                for position in range(*match.span()):
                    marks[position][name + ('B' if match.start() == position else 'I')] = 1.
        shape = ['#', '#'] + [_category(char) if char.isalnum() else '#' for char in text] + ['#', '#']
        series = []
        for position in range(len(text)):
            row = {'bias': 1., 'initial': float(index == 0), **marks[position],
                   'left' + str(min(position, 4)): 1., 'right' + str(min(len(text)-position-1, 4)): 1.}
            for slot in range(5):
                at = position + slot - 2
                row[f'form{slot}:' + shape[position+slot]] = 1.
                if 0 <= at < len(text):
                    row[f'char{slot}:' + text[at]] = 1.
                if slot < 4:
                    row[f'pair{slot}:' + '/'.join(shape[position+slot:position+slot+2])] = 1.
            for side in range(2):
                row.update({f'{side}:{name}': value for name, value in anchors[index, offsets[position+side]].items()})
            series.append(row)
        yield series


def incoming(tags, transitions):
    return [[(index, transitions[index][dest]) for index, old in enumerate(tags)
             if new[0] != 'I' or (old != 'O' and old[1:] == new[1:])]
            for dest, new in enumerate(tags)]


def best_path(emissions, tags, edges, force=None, *, prefix=None):
    """Optionally retain the best score ending in BP at each character."""
    if force is not None and not 0 <= force[0] < force[1] <= len(emissions):
        raise ValueError('invalid predicate boundary')
    previous = []
    back = []
    begin = tags.index('BP') if prefix is not None else None
    for position, row in enumerate(emissions):
        scores = [-inf] * len(tags)
        parents = [0] * len(tags)
        for dest, tag in enumerate(tags):
            if force is not None:
                start, end = force
                if (start <= position < end and tag != ('BP' if position == start else 'IP')
                        or position == end and tag == 'IP'):
                    continue
            if not position:
                if not tag.startswith('I'):
                    scores[dest] = row[dest]
                continue
            best = -inf
            for source, weight in edges[dest]:
                value = previous[source] + weight
                if value > best:
                    best = value
                    parents[dest] = source
            scores[dest] = best + row[dest]
        previous = scores
        if prefix is not None:
            prefix.append(scores[begin])
        back.append(parents)
    total = max(previous)
    if force is not None:
        return total, []
    state = previous.index(total)
    path = []
    for parents in reversed(back):
        path.append(tags[state])
        state = parents[state]
    return total, path[::-1]


def _forced_scores(rows, tags, edges, transitions, prefix, queries):
    """Share the winner's BP prefixes and one reverse pass across exact spans."""
    begin, inside = tags.index('BP'), tags.index('IP')
    outgoing = [[] for _ in tags]
    for dest, incoming_edges in enumerate(edges):
        for source, weight in incoming_edges:
            outgoing[source].append((dest, weight))

    ends = {right for _, right in queries}
    suffix = {}
    tail = [0.] * len(tags)
    first = min(ends)
    for pos in range(len(rows) - 1, first - 1, -1):
        values = [x + y for x, y in zip(rows[pos], tail, strict=True)]
        if pos in ends:
            suffix[pos] = values
        if pos != first:
            for source, choices in enumerate(outgoing):
                best = -inf
                for dest, weight in choices:
                    value = values[dest] + weight
                    if value > best:
                        best = value
                tail[source] = best

    for left, right in queries:
        state = begin
        score = prefix[left]
        for pos in range(left + 1, right):
            score = (score + transitions[state][inside]) + rows[pos][inside]
            state = inside
        if right < len(rows):
            # Continuing IP at right would score a longer predicate.
            score += max(suffix[right][dest] + weight
                         for dest, weight in outgoing[state] if dest != inside)
        yield score


def _roundoff_bound(rows, transitions):
    # Each path sums <2T terms. Bound both summation orders by absolute
    # magnitudes, even when large positive and negative terms cancel.
    edge = max(max(map(abs, row)) for row in transitions)
    magnitude = len(rows) * edge + sum(max(map(abs, row)) for row in rows)
    return 16 * len(rows) * ulp(magnitude)


def _chunks(path):
    for start, tag in enumerate(path):
        if tag.startswith('B'):
            end = start + 1
            while end < len(path) and path[end] == 'I' + tag[1:]:
                end += 1
            yield tag[1:], start, end


def _emissions(series, weights, size):
    for features_at_position in series:
        row = [0.] * size
        for name, value in features_at_position.items():
            if value and name in weights:
                for index, weight in enumerate(weights[name]):
                    row[index] += weight * value
        yield row


def conflicts(text, series, active, model, edges):
    tags = model['tags']
    scores = list(_emissions(series, model['weights'], len(tags)))
    prefix = []
    total, path = best_path(scores, tags, edges, prefix=prefix)
    offsets = utf16_offsets(text)
    chunks = list(_chunks(path))
    if not any(role == 'P' and (offsets[left], offsets[right]) in active for role, left, right in chunks):
        return
    pending = []
    for role, left, right in chunks:
        if role == 'P':
            continue
        for (start, end), score in active.items():
            if score >= 1 or not offsets[left] <= start < end <= offsets[right]:
                continue
            threshold = model['scale'] * log(max(1., score / (1. - score)))
            pending.append((start, end, role, threshold))
    if not pending:
        return
    if len(pending) == 1:
        start, end, role, threshold = pending[0]
        forced, _ = best_path(scores, tags, edges, force=(offsets.index(start), offsets.index(end)))
        if total - forced > threshold:
            yield start, end, role
        return

    indices = {offset: i for i, offset in enumerate(offsets)}
    queries = [(indices[start], indices[end]) for start, end, _, _ in pending]
    transitions = model['transitions']
    bound = _roundoff_bound(scores, transitions)
    shared = _forced_scores(scores, tags, edges, transitions, prefix, queries)
    for (start, end, role, threshold), exact, forced in zip(pending, queries, shared, strict=True):
        if abs((total - forced) - threshold) <= bound:
            # Reverse accumulation can break a tie. Retain the original order.
            forced, _ = best_path(scores, tags, edges, force=exact)
        if total - forced > threshold:
            yield start, end, role


def _active(turns, pool, ranked):
    """Validate both lattices, including inactive alternatives, before pruning work."""
    if not isinstance(pool, list) or not isinstance(ranked, list) or len(pool) != len(ranked):
        raise ValueError('BIO reference mismatch')
    active = defaultdict(dict)
    seen = set()
    for proposal, item in zip(pool, ranked, strict=True):
        for candidate in (proposal, item):
            if not isinstance(candidate, dict):
                raise ValueError('invalid BIO proposal')
            score = candidate.get('score')
            evidence = candidate.get('evidence')
            if (type(score) not in (int, float) or not 0 <= score <= 1
                    or not isinstance(evidence, list) or not all(isinstance(x, str) for x in evidence)):
                raise ValueError('invalid BIO score or evidence')
        span = tuple(validate_span(proposal.get('span'), turns))
        if span in seen or tuple(validate_span(item.get('span'), turns)) != span:
            raise ValueError('duplicate or mismatched BIO span')
        seen.add(span)
        if ALTERNATIVE not in item['evidence']:
            turn, left, right = span
            active[turn][left, right] = item['score']
    return active


def guard(turns, pool, ranked, model):
    """Demote conflicts to diagnostic alternatives, never promote a new span."""
    turns = validate_turns(turns)
    active = _active(turns, pool, ranked)
    selected = set()
    remaining = MAX_TOTAL
    skipped = 0
    for index in sorted(active, reverse=True):
        if len(active[index]) < 2:
            continue
        length = len(turns[index]['text'])
        if length > min(MAX_TURN, remaining):
            skipped += 1
            continue
        selected.add(index)
        remaining -= length
    cuts = {}
    edges = incoming(model['tags'], model['transitions'])
    for index, series in enumerate(features(turns, pool, selected=selected)):
        if series:
            for left, right, role in conflicts(turns[index]['text'], series, active[index], model, edges):
                cuts[index, left, right] = role
    result = []
    for item in ranked:
        role = cuts.get(tuple(item['span']))
        if role:
            item = dict(item, score=min(item['score'], .45),
                        evidence=[*item['evidence'], f'{POLICY}:{role}', ALTERNATIVE])
        result.append(item)
    return result, dict(policy=POLICY, decoded_turns=len(selected), skipped_turns=skipped, demoted=len(cuts))
