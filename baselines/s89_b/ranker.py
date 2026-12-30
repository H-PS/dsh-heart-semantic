"""Route B: sparse character encoder and cross-turn frame compatibility model."""

import json
from pathlib import Path

from .lattice import ASPECT, BOUND, prior


MODELS = Path(__file__).with_name('models')


def span_features(text, cue):
    left = '^' + text[:cue.start]
    right = text[cue.end:] + '$'
    word = cue.word
    head = left[-1] if not BOUND.match(left[-1]) else '^'
    tail = right[0] if not BOUND.match(right[0]) else '$'
    kind = cue.kind
    shape = 'lex' if kind != 'open' else 'open'
    pattern = '+'.join(cue.signals)
    return ('bias', f'k={kind}', shape, f'word={word}', f'first={word[0]}', f'last={word[-1]}',
            f'L={head}', f'R={tail}', f'LL={left[-2:]}', f'RR={right[:2]}', f'edge={head}{tail}',
            f'biL={head}{word[0]}', f'biR={word[-1]}{tail}', f'n={shape}:{len(word)}',
            f'context={shape}:{pattern}', f'prior={prior(text, cue) > 0}',
            f'begin={shape}:{head}', f'end={shape}:{tail}', f'aspect={shape}:{tail in ASPECT}',
            *(f'sig={signal}' for signal in cue.signals))


def pair_features(cue, slots, subject, obj, state, turn):
    previous = state.last or {}
    roles = previous.get('roles', {})
    shape = f'{subject.origin}/{obj.origin}'
    features = [f'pair={shape}', f'valence={cue.kind}:{shape}', f'predicate={cue.word}:{shape}',
                f'shift={previous.get("kind")}:{cue.kind}:{shape}', f'correct={slots.corrected}:{shape}',
                f'status={slots.flags["factuality"]}:{shape}', f'voice={slots.flags["quoted"]}:{shape}']
    aligned = []
    for key, option, options, observed in [('s', subject, slots.subjects, slots.subject_cue),
                                           ('o', obj, slots.objects, slots.object_cue)]:
        ref = option.ref
        tag = f'{key}:{option.origin}'
        link = next((name for name, span in roles.items() if ref and span == ref.span), '-')
        aligned.append(link)
        distance = min(4, turn - ref.span[0]) if ref else -1
        features.extend((tag, f'{tag}:gap={distance}', f'{tag}:rank={options.index(option)}',
                         f'{tag}:input={bool(observed)}', f'{tag}:top={options[0].origin}',
                         f'{tag}:mention={ref.kind if ref else "-"}', f'{tag}:role={link}',
                         f'{tag}:kind={cue.kind}', f'{tag}:verb={cue.word}', f'{tag}:copy={"echo" in cue.signals}'))
    features.extend([f'bound={aligned[0]}:{aligned[1]}', f'align={shape}:{aligned[0]}:{aligned[1]}',
                     f'cooccur={shape}:{bool(subject.ref and obj.ref and subject.ref.span[0] == obj.ref.span[0])}'])
    return tuple(features)


def dot(weights, features):
    return sum(weights.get(key, 0.0) for key in features)


class Ranker:
    def __init__(self, model):
        if model.get('version') != 's89-pa-1':
            raise ValueError('not an S89 frame ranker')
        self.spans = model['spans']
        self.frames = model['frames']

    @classmethod
    def load(cls, path=MODELS / 'B.json'):
        return cls(json.loads(Path(path).read_text(encoding='utf-8')))

    def predicate(self, text, cue):
        margin = dot(self.spans, span_features(text, cue))
        return 1.6 * margin + 0.55 * prior(text, cue)

    def frame(self, cue, slots, subject, obj, state, turn, rule):
        features = pair_features(cue, slots, subject, obj, state, turn)
        return 2.0 * dot(self.frames, features) + 0.2 * rule
