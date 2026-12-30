"""Joint path and frame inference. Each branch owns its discourse state."""

from itertools import product

from .lattice import Cue, KINDS, paths, propose
from .memory import State, Utterance, extract
from .scope import SWITCH


OPTIONAL = set('看见 看 听到 听见 看到 说 帮 参加 做 决定 申请 等 通过 喜欢 担心 知道 发现 见到 想起'.split())


def compatible(subject, obj):
    if not subject.ref or not obj.ref:
        return True
    person, thing = subject.ref.span, obj.ref.span
    return (subject.ref.identity != obj.ref.identity and
            (person[0] != thing[0] or person[2] <= thing[1] or thing[2] <= person[1]))


def frame_score(cue, slots, subject, obj, state, turn):
    score = 0.0
    for pos, option, pool in [('subject', subject, slots.subjects), ('object', obj, slots.objects)]:
        if option.origin == 'local':
            score += 3.0
        elif pool[0].origin == 'local':
            score -= 4.0
        elif option.ref:
            distance = turn - option.ref.span[0]
            score += (2.4 if option.origin == 'pronoun' else 1.1) - pool.index(option) * 0.8
            score -= 0.35 * max(0, distance - 1)
            if pos == 'object' and option.origin == 'carry' and cue.word in OPTIONAL:
                score -= 2.2
            if pos == 'subject' and slots.flags['factuality'] == 'unknown' and not slots.subject_cue:
                score -= 0.4
    if state.last:
        prior = state.last['roles']
        aligned = subject.ref and subject.ref.span in (prior.get('actor'), prior.get('experiencer'))
        same_thing = obj.ref and obj.ref.span == prior.get('theme')
        if aligned and same_thing:
            score += 0.75
        if same_thing and subject.origin == 'local' and not slots.corrected and not slots.object_cue:
            score -= 0.5
    return score


def relation(state, cue, slots, prefix, turn):
    if not state.last:
        return None
    if slots.corrected:
        label = 'corrects'
    elif 'echo' in cue.signals:
        label = 'inherits'
    elif slots.flags['hypothetical'] and state.last['hypothetical'] and '就' in prefix:
        label = 'conditional_on'
    elif '所以' in prefix or '因此' in prefix:
        label = 'caused_by'
    elif state.last['predicate'][0] == turn:
        label = 'follows'
    elif any(option[0].origin in ('carry', 'pronoun') for option in (slots.subjects, slots.objects)):
        label = 'continues'
    else:
        return None
    return {'type': label, 'target': state.last['predicate']}


def decode_path(state, utterance, path, ranker=None, raw=False, collect=None):
    turn = utterance.turn
    state = state.fork()
    events, pools = [], {}
    support = 0.0
    for index, cue in enumerate(path):
        left = path[index - 1].end if index else 0
        right = path[index + 1].start if index + 1 < len(path) else len(utterance.text)
        pred = cue.span(turn, utterance.offsets)
        slots = extract(utterance, state, cue, left, right, raw)
        pools[pred] = {role: [opt.ref.span for opt in options if opt.ref]
                       for role, options in [(slots.principal, slots.subjects), ('theme', slots.objects)]}
        candidates = []
        for subject, obj in product(slots.subjects, slots.objects):
            if not compatible(subject, obj):
                continue
            score = frame_score(cue, slots, subject, obj, state, turn)
            if ranker:
                score = ranker.frame(cue, slots, subject, obj, state, turn, score)
            candidates.append((score, subject, obj))
        if collect is not None:
            collect(cue, pred, slots, candidates, state, turn)
        if not candidates:
            continue
        candidates.sort(key=lambda item: -item[0])
        score, subject, obj = candidates[0]
        assigned = {slots.principal: subject, 'theme': obj}
        roles = {role: opt.ref.span for role, opt in assigned.items() if opt.ref}
        origins = {role: opt.origin for role, opt in assigned.items() if opt.ref}
        roles.update({role: ref.span for role, ref in slots.fixed.items()})
        implicit = 'echo' in cue.signals
        if implicit and not state.last:
            continue
        supported = bool(origins) or cue.kind == 'weather'
        support += min(1.2, score / 5) if supported else -0.8
        if not supported and cue.kind == 'open':
            support -= 2.0
            continue
        explicit_self = (subject.origin == 'local' and subject.ref.text == '我'
                         and subject.ref.span[0] == turn and not slots.flags['quoted'])
        eligible = bool(explicit_self and slots.flags['factuality'] == 'asserted' and not slots.corrected
                        and not implicit and cue.kind != 'open' and obj.origin not in ('carry', 'pronoun'))
        relation_to = relation(state, cue, slots, utterance.text[left:cue.start], turn)
        if relation_to and relation_to['type'] == 'continues' and not set(origins.values()) & {'carry', 'pronoun'}:
            relation_to = None
        margin = score - candidates[1][0] if len(candidates) > 1 else 0
        confidence = round(min(.96, .56 + .08 * margin) if supported else .35, 4)
        event = dict(predicate=pred, lemma=state.last['lemma'] if implicit else cue.word,
                     kind=cue.kind, implicit=implicit, roles=roles, origins=origins,
                     speaker=utterance.speaker, source_span=slots.source_span,
                     relation=relation_to, confidence=confidence, memory_eligible=eligible,
                     unresolved=not supported, **slots.flags)
        events.append(event)
        if not raw:
            for option in (obj, subject):
                if option.ref:
                    state.remember(option.ref)
            state.last = event
    if not raw:
        state.finish(utterance, events)
    return support, state, events, pools


def forced_path(utterance, path, forced):
    start, end = (utterance.offsets.index(offset) for offset in forced[1:])
    if any(cue.start == start and cue.end == end for cue in path):
        return path
    word = utterance.text[start:end]
    retained = [cue for cue in path if cue.end <= start or cue.start >= end]
    retained.append(Cue(start, end, word, KINDS.get(word, 'open'), ('oracle',)))
    return tuple(sorted(retained, key=lambda cue: cue.start))


def triples_for(events, legacy=False):
    return [dict(predicate=list(event['predicate']), role=role, span=list(span),
                 confidence=event['confidence'])
            for event in events for role, span in event['roles'].items()
            if not legacy or role in ('actor', 'theme')]


class Engine:
    def __init__(self, ranker=None, raw=False):
        self.ranker = ranker
        self.raw = raw

    def run(self, turns, oracle=None):
        state = State()
        events, candidates, pools = [], [], {}
        for turn, item in enumerate(turns):
            utterance = Utterance(turn, item)
            if self.raw or SWITCH.match(utterance.text):
                state = State() if self.raw else state
                state.reset()
            cues = propose(utterance.text, state.last, explore=bool(self.ranker))
            candidates.extend(dict(predicate=cue.span(turn, utterance.offsets), evidence=cue.signals)
                              for cue in cues)
            chart = paths(utterance.text, cues, self.ranker)
            branches = []
            for score, path in chart:
                support, memory, selected, pool = decode_path(state, utterance, path, self.ranker, self.raw)
                branches.append((score + support, memory, selected, pool, path))
            _, winner, current, pool, best_path = max(branches, key=lambda branch: branch[0])
            if oracle and turn == oracle[0]:
                path = forced_path(utterance, best_path, oracle)
                return decode_path(state, utterance, path, self.ranker, self.raw)[3].get(tuple(oracle), {})
            state = winner
            events.extend(current)
            pools.update(pool)
        return dict(schema='heart.events.v1', events=events, candidates=candidates,
                    triples=triples_for(events, True), entities=list(state.entities.values())), pools
