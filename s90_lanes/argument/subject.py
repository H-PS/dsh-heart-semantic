"""Experimental predicate-conditioned competition for overt local subjects."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from s90_integrated.schema import utf16_offsets
from s90_lanes.ranking import probability
from .link import _LIMIT, _MARKER, _SUBJECT, _TRAILING
from .spans import BODY, DECORATION, MODAL, PERSON, PLACE, PUNCT, THIRD, TIME, animate, predicate_kind


MARKER = 'rank:subject-v1'
STATE_MARKER = 'rank:state-path-v2'
STATE_MODEL = Path(__file__).with_name('state_path.json')
STATE_SHA256 = 'b8f22db7a75f9ef30d03a8859e478c9577fde34a82a380be0378c6ea6b7a8c4a'
_PREFIX = 24
_PARTICLE = re.compile(r'[的了着过很就也都却才是没不在]')
_OBLIQUE = re.compile(r'(?:跟|为|对|向|给|替|和|帮|把|陪|找)$')


def state_model():
    """Bind this intervention to the train-only grouped fit, never a runtime fit."""
    raw = STATE_MODEL.read_bytes()
    if sha256(raw).hexdigest() != STATE_SHA256:
        raise ValueError('unexpected state subject model')
    return json.loads(raw)


def state_diagnostics(arguments):
    """Count only exported, rescored edges after normalization and role caps."""
    return dict(status='RUN', policy=STATE_MARKER, model_sha256=STATE_SHA256,
                rescored=sum(STATE_MARKER in a['evidence'] for a in arguments))


def _local_spans(text, begin, start, boundaries):
    for match in PERSON.finditer(text, begin, start):
        yield match.span()
    stop = start
    while stop > begin:
        modifier = MODAL.search(text, begin, stop)
        if modifier:
            stop = modifier.start()
            continue
        time = next((match for match in TIME.finditer(text, begin, stop) if match.end() == stop), None)
        if not time:
            break
        stop = time.start()
    for left in sorted({begin, *boundaries}, reverse=True):
        if left < stop and stop - left <= 8:
            word = text[left:stop]
            if word.isalnum() and not TIME.fullmatch(word) and (left != begin or '的' in word or animate(word)):
                yield left, stop


def _path_features(word, gap, before, features):
    head = word.rsplit('的', 1)[-1]
    aligned = not gap or MODAL.fullmatch(gap) or _TRAILING.fullmatch(gap) or TIME.fullmatch(gap)
    nominal = animate(head) and not word.startswith('的') and not BODY.search(head)
    return {
        'nominal': int(nominal), 'body': int(bool(BODY.search(word))),
        'genitive': int(nominal and features['possessive']),
        'owner': int(bool(BODY.fullmatch(gap.removeprefix('的')))),
        'internal': int(word.startswith('的') or before.endswith('的')),
        'aligned': int(bool(aligned) and features['clause']),
        'local_pronoun': int(bool(aligned) and features['third']),
        'adverb': int(bool(_TRAILING.search(word))),
        'span_boundary': int(bool(aligned) and (features['boundary'] or features['start'])),
        'comparison': int(gap.startswith('比')), 'standard': int(before.endswith('比')),
        'intervening': int(not aligned and bool(PERSON.search(gap)) and not gap.startswith('比')),
    }


def _options(predicate, links, text, offsets, active, expand, states_only, typed=False):
    turn, lower, upper = predicate
    start = bisect_left(offsets, lower)
    end = bisect_left(offsets, upper)
    role = 'experiencer' if typed or predicate_kind(text[start:end]) == 'state' else 'actor'
    if states_only and role != 'experiencer':
        return
    prefix = max(0, start - _PREFIX)
    begin = max((match.end() for match in PUNCT.finditer(text, prefix, start)), default=prefix)
    boundaries = {position for position in range(begin + 1, start) if position in active}
    if states_only:
        decoration = DECORATION.match(text[begin:start])
        if decoration:
            begin += decoration.end()
    choices = {(item['role'], tuple(item['span'])): item for item in links
               if item['role'] in _SUBJECT and item['span'][0] == turn and item['span'][2] <= lower}
    if expand:
        for left, right in _local_spans(text, begin, start, boundaries):
            span = turn, offsets[left], offsets[right]
            choices.setdefault((role, span), dict(role=role, span=list(span), predicate=list(predicate),
                                                  confidence=0., evidence=[_MARKER, 'subject:boundary']))
    for (label, span), item in choices.items():
        left, right = bisect_left(offsets, span[1]), bisect_left(offsets, span[2])
        word = text[left:right]
        gap = text[max(right, prefix):start]
        before = text[max(0, left - 2):left]
        in_clause = left >= begin
        possessive = '的' in word and not word.endswith('的')
        features = {
            'prior': item['confidence'], 'compatible': int(label == role),
            'state:' + label: int(role == 'experiencer'), 'animate': int(animate(word)),
            'width:' + str(min(len(word), 5)): 1, 'third': int(word in THIRD),
            'clause': int(in_clause), 'start': int(left == begin),
            'boundary': int(left in boundaries), 'adjacent': int(right == start),
            'distance': min(8, start - right), 'oblique': int(bool(_OBLIQUE.search(before))),
            'embedded': int(any(right < pos <= start for pos in boundaries)),
            'contains': int(any(left < pos <= right for pos in boundaries)),
            'possessive': int(possessive), 'head': int(before.endswith('的')),
            'possessor': int(gap.startswith('的')), 'modifier': int(bool(MODAL.search(word))),
            'particle': int(bool(_PARTICLE.search(word)) and not possessive),
            'place': int(bool(PLACE.search(word))), 'time': int(bool(TIME.search(word))),
            'human_gap': int(bool(PERSON.search(gap))), 'time_gap': int(bool(TIME.search(gap))),
            'modal_gap': int(bool(MODAL.fullmatch(gap))),
        }
        features.update((cue, 1) for cue in item['evidence'] if cue.startswith(('frame:', 'link:', 'subject:')))
        if states_only:
            features.update(_path_features(word, gap, before, features))
        yield item, features


def groups(turns, candidates, arguments, *, expand=True, states_only=False, extra_states=()):
    offsets = [utf16_offsets(turn['text']) for turn in turns]
    active = defaultdict(set)
    for candidate in candidates:
        turn, _, end = candidate['span']
        if 'fusion:alternative' not in candidate['evidence']:
            active[turn].add(bisect_left(offsets[turn], end))
    by_predicate = defaultdict(list)
    if states_only and expand:
        for candidate in candidates:
            if 'fusion:alternative' not in candidate['evidence']:
                by_predicate[tuple(candidate['span'])] = []
    for item in arguments:
        by_predicate[tuple(item['predicate'])].append(item)
    for predicate, links in by_predicate.items():
        turn = predicate[0]
        options = list(_options(predicate, links, turns[turn]['text'], offsets[turn], active[turn],
                                expand, states_only, predicate in extra_states))
        yield predicate, links, options


def _scores(model, choices, margin):
    if not margin:
        return [probability(model, vector) for _, vector in choices]
    # Compare to the strongest other edge or the zero-score null. A tie
    # leaves both below the solver's strict admission rule.
    logits = []
    first = second = 0.
    for _, features in choices:
        score = model['bias'] + sum(model.get(k, 0.) * value for k, value in features.items())
        logits.append(score)
        if score >= first:
            first, second = score, first
        elif score > second:
            second = score
    return [probability({'bias': score - (second if score == first else first)}, {}) for score in logits]


def rerank(turns, candidates, arguments, model, *, expand=True, states_only=False, margin=False,
           extra_states=()):
    output = []
    marker = STATE_MARKER if states_only else MARKER
    from .subject_type import MARKER as type_marker
    if extra_states and not states_only:
        raise ValueError("subject types require local state ranking")
    for pred, links, choices in groups(turns, candidates, arguments, expand=expand, states_only=states_only,
                                       extra_states=extra_states):
        if not choices:
            output.extend(links)
            continue
        scored = {id(item) for item, _ in choices}
        subjects = defaultdict(list)
        for item in links:
            if item['role'] not in _SUBJECT:
                output.append(item)
            elif id(item) not in scored:
                subjects[item['role']].append(item)
        markers = [marker, type_marker] if pred in extra_states else [marker]
        for (item, _), value in zip(choices, _scores(model, choices, margin), strict=True):
            score = round(value, 6)
            subjects[item['role']].append(dict(item, confidence=score, evidence=[*item['evidence'], *markers]))
        for pool in subjects.values():
            output.extend(sorted(pool, key=lambda item: (-item['confidence'], item['span']))[:_LIMIT])
    return output
