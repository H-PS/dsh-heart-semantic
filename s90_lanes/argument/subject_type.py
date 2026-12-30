"""A train-only predicate type classifier for the optional local subject reranker."""
from __future__ import annotations

from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import re

from s90_integrated.schema import utf16_offsets
from s90_lanes.ranking import probability
from .spans import PUNCT, predicate_kind

MARKER = 'rank:subject-type-v1'
MODEL = Path(__file__).with_name('subject_type.json')
MODEL_SHA256 = '4399f5b234f6bcff3c8b2ea002141da32b3af43f32eafbf3e86cdeebf18b0c56'
_DEGREE = re.compile(r'(?:格外|十分|很|最|有点|特别|这么|那么|相当|非常|更|挺|太|极其)$')
_ASPECT = re.compile(r'^[了着过]')
_SUFFIX = re.compile(r'^(?:[了过吗呢啊呀吧啦的嘛]|起来|极了)*$')


def features(word, left, right):
    """Only local orthography and argument structure, no entity or speaker identity."""
    vector = {'word:' + word: 1, 'first:' + word[0]: 1, 'last:' + word[-1]: 1}
    vector.update(('char:' + char, 1) for char in word)
    vector.update({
        'degree': int(bool(_DEGREE.search(left))),
        'aspect': int(bool(_ASPECT.match(right))),
        'final': int(bool(_SUFFIX.fullmatch(right))),
        'disposal': int('把' in left or '被' in left),
        'modality': int(left.endswith(('能', '想', '要', '打算', '准备', '请'))),
    })
    return vector


def window(text, offsets, lower, upper):
    start, end = bisect_left(offsets, lower), bisect_left(offsets, upper)
    # Bound both scans even in a single unpunctuated turn.
    left = PUNCT.split(text[max(0, start - 8):start])[-1]
    right = PUNCT.split(text[end:end + 8], maxsplit=1)[0]
    return text[start:end], left, right


def load_model():
    raw = MODEL.read_bytes()
    if sha256(raw).hexdigest() != MODEL_SHA256:
        raise ValueError('unexpected subject type model')
    return json.loads(raw)


def diagnostics(arguments):
    return dict(status='RUN', policy=MARKER, model_sha256=MODEL_SHA256,
                rescored=sum(MARKER in item['evidence'] for item in arguments))


def extra_states(turns, candidates, model):
    """Extend only active predicates. An alternative cannot change local state."""
    offsets = {}
    added = set()
    for item in candidates:
        if 'fusion:alternative' in item['evidence']:
            continue
        turn, start, end = item['span']
        text = turns[turn]['text']
        if turn not in offsets:
            offsets[turn] = utf16_offsets(text)
        word, left, right = window(text, offsets[turn], start, end)
        if predicate_kind(word) == 'action' and probability(model, features(word, left, right)) > .5:
            added.add((turn, start, end))
    return added
