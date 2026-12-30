"""Offline experiment: bounded cross-turn mention detection before slot competition."""
from __future__ import annotations

from collections import defaultdict
from functools import partial
from heapq import nlargest
import re

from s90_integrated.schema import utf16_offsets
from s90_lanes.predicate.competition import _category
from s90_lanes.ranking import fit, probability
from . import link
from .spans import PLACE, PUNCT, THIRD, TIME, animate, predicate_kind

# Ref idea: https://github.com/kentonl/e2e-coref/blob/master/coref_model.py
_WIDTH = 6
_TAIL = 64
_TOP = 4
_ROLES = ("theme", "actor", "experiencer", "location", "recipient")
_BASE = link.examples


def category(char):
    return 'boundary' if PUNCT.fullmatch(char) else _category(char)


def vectors(turns, candidates, arguments):
    """Substrings are proposed once per source turn and stay in original UTF-16 units."""
    active = {tuple(c['span']) for c in candidates if 'fusion:alternative' not in c['evidence']}
    starts, ends = {p[:2] for p in active}, {(p[0], p[2]) for p in active}
    roles = defaultdict(set)
    for arg in arguments:
        s = tuple(arg['span'])
        if arg['predicate'][0] == s[0] and tuple(arg['predicate']) in active and arg['confidence'] >= .5:
            roles[s].add(arg['role'])
    for i, turn in enumerate(turns[:-1]):
        text = turn['text']
        off = utf16_offsets(text)
        for left in range(max(0, len(text) - _TAIL), len(text)):
            before = category(text[max(0, left - 1):left])
            first = category(text[left])
            for right in range(left + 1, min(len(text), left + _WIDTH) + 1):
                word = text[left:right]
                if not word[-1].isalnum():
                    break
                if word in THIRD or TIME.fullmatch(word):
                    continue
                span = i, off[left], off[right]
                after = category(text[right:right + 1])
                last = category(word[-1])
                width = str(len(word))
                features = {
                    'left:' + before: 1, 'right:' + after: 1, 'width:' + width: 1,
                    'first:' + first: 1, 'last:' + last: 1,
                    'context:' + before + ':' + after: 1,
                    'shape:' + first + ':' + last: 1,
                    'prefix:' + before + ':' + width: 1, 'suffix:' + width + ':' + after: 1,
                    'animate': int(animate(word)), 'place': int(bool(PLACE.search(word))),
                    'given': int(span in roles), 'predicate': int(span in active),
                    'before_pred': int((i, off[right]) in starts),
                    'after_pred': int((i, off[left]) in ends),
                    'modifier': int(bool(link._TRAILING.search(word) or link._DECORATION.match(word))),
                    'quantity': int(bool(link._QUANTITY.search(word))),
                    'mixed': int(len(word) > 1 and bool(re.search('[我他你她它]', word))),
                    'function': sum(category(ch) != 'content' for ch in word),
                }
                features.update(('local:' + role, 1) for role in sorted(roles.get(span, ())))
                yield span, features


def train_detector(scenes):
    """Mention supervision includes local and historical occurrences, never dialogue IDs."""
    samples, labels = [], []
    for row, pool, args, _ in scenes:
        known = {tuple(s) for e in row['gold']['events'] for role, s in e['roles'].items() if role in _ROLES}
        for span, vector in vectors(row['turns'], pool, args):
            samples.append(vector)
            labels.append(int(span in known))
    positive = sum(labels)
    if not 0 < positive < len(labels):
        raise ValueError('both mention classes required')
    return fit(samples, labels, (len(labels) - positive) / positive)


def mentions(turns, candidates, arguments, detector, top):
    if type(top) is not int or not 1 <= top <= _TOP:
        raise ValueError('invalid mention budget')
    by_turn = defaultdict(list)
    for span, vector in vectors(turns, candidates, arguments):
        by_turn[span[0]].append((probability(detector, vector), span))
    return {t: nlargest(top, values) for t, values in by_turn.items()}


def examples(turns, candidates, arguments, context, *, detector, top=_TOP, expand=True):
    """Supplement only historical slots. Reuse all revision, topic and person vetoes."""
    if not expand:
        yield from _BASE(turns, candidates, arguments, context, expand=False)
        return
    pool = mentions(turns, candidates, arguments, detector, top)
    strength = {s: score for values in pool.values() for score, s in values}
    extra = []
    raw = [t['text'].encode('utf-16-le') for t in turns]

    def surface(span):
        t, lo, hi = span
        return raw[t][2 * lo:2 * hi].decode('utf-16-le')

    kind = {}
    for candidate in candidates:
        p = tuple(candidate['span'])
        kind[p] = predicate_kind(surface(p))
        target = p[0]
        for i in range(max(0, target - link._WINDOW), target):
            for score, span in pool.get(i, ()):
                for role in _ROLES:
                    extra.append(dict(predicate=list(p), role=role, span=list(span),
                                      confidence=.4 * score, evidence=['link:mention']))
    # No supplemental edge is fed back into tracker state or anchor creation.
    for item, vector in _BASE(turns, candidates, arguments + extra, context):
        if vector['history']:
            p, s, role = tuple(item['predicate']), tuple(item['span']), item['role']
            vector.update({'mention': strength.get(s, 0.), 'found': int(s in strength),
                           'type:' + kind[p] + ':' + role: 1,
                           'predicate_repeated': int(surface(p) in turns[s[0]]['text']),
                           'personal:' + role: vector['personal'], 'human:' + role: vector['human'],
                           'question:' + role: vector['question'], 'slot:' + role: vector['local_slot']})
        yield item, vector


def extractor(detector, top=_TOP):
    return partial(examples, detector=detector, top=top)
