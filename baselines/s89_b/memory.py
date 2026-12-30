"""Causal mention store and argument proposals. Spans are immutable evidence."""

import re
from dataclasses import dataclass, field, replace

from .lattice import ADVERB, BOUND, HUMAN, NAME, RESULT, TAIL, TIME
from .scope import CORRECT, REPORT, SWITCH, inside_quote, scope


PERSON = 'person'
THING = 'thing'
FIRST = {'我', '我们', '咱们', '咱'}
SECOND = {'你', '您', '你们'}
THIRD = {'他', '她', '他们', '她们', '那个人', '那位', '对方', '人家', '那人', '这人'}
IT = {'它', '它们', '这个', '那个', '那件', '这件', '这东西', '那东西'}
ALIAS = re.compile(f'({NAME.pattern})(?:也叫|又叫|就是|外号叫?|小名叫?|又名|绰号是?)({NAME.pattern})')
GROUP = re.compile(f'(?:{NAME.pattern})(?:和|跟|与|、|还有)(?:{NAME.pattern})|同名|都叫|另一个')
OBJECT_HEAD = re.compile('件|物|书|票|表|信|伞|箱|盒|鞋|包|款|钱|锁|车|笔|画|饭|菜|衣|裤|文件|照片|手机|电脑|快递|订单|合同|钥匙|行李|报告|作业|材料|礼物|蛋糕|杯子|帽子|药|行程|车次|航班|会议|比赛|项目')
INVALID = re.compile(r'^(?:谁|什么|哪儿|哪里|怎么样|有|这|那|一下|一遍|怎么|一点|这里|那儿|我俩|真的|没有|吗|么|好|就|了|的|这么|这样|之前|后来|以后|之后|结果|不对|咋|据说|听说|说|在|是|这次|事|才|又|还|[嗯哦呀啊吧呢哈]+)$')


@dataclass(frozen=True)
class Ref:
    span: tuple
    text: str
    kind: str
    identity: str


@dataclass(frozen=True)
class Option:
    ref: Ref | None
    origin: str


EMPTY = Option(None, 'null')


@dataclass
class State:
    people: tuple = ()
    things: tuple = ()
    last: dict | None = None
    ambiguous: bool = False
    aliases: dict = field(default_factory=dict)
    entities: dict = field(default_factory=dict)

    def fork(self):
        return replace(self, entities=self.entities.copy(), aliases=self.aliases.copy())

    def reset(self):
        self.people = self.things = ()
        self.last = None
        self.aliases = {}
        self.ambiguous = False

    def remember(self, ref):
        if ref.kind not in (PERSON, THING) or ref.text in THIRD | IT:
            return
        attr = 'people' if ref.kind == PERSON else 'things'
        existing = getattr(self, attr)
        others = [item for item in existing if item.identity != ref.identity]
        setattr(self, attr, tuple([ref] + others[:7]))
        self.entities[ref.span] = dict(id=ref.identity, kind=ref.kind, span=ref.span, text=ref.text)

    def finish(self, utterance, found):
        text = utterance.text
        if GROUP.search(text):
            self.ambiguous = True
            self.aliases.clear()
        elif not found:
            mentions = list(NAME.finditer(text))
            if len(mentions) == 1:
                self.ambiguous = False
            for match in mentions:
                self.remember(utterance.ref(*match.span(), PERSON, self))
        for match in ALIAS.finditer(text):
            if not self.ambiguous and not text[:match.start()].endswith(('不是', '不')):
                primary = utterance.ref(*match.span(1), PERSON, self)
                self.aliases = {**self.aliases, match[1]: primary.identity, match[2]: primary.identity}
                self.remember(primary)
                self.remember(utterance.ref(*match.span(2), PERSON, self))
        if not found and (match := re.match(r'(?:那个|至于|说到)?([\u4e00-\u9fffA-Za-z]{2,9})(?:呢|在哪|怎么样)[？?。]*$', text)):
            if not HUMAN.search(match[1]) and not INVALID.match(match[1]):
                self.remember(utterance.ref(*match.span(1), THING, self))


class Utterance:
    def __init__(self, turn, item):
        self.turn, self.text, self.speaker = turn, item['text'], item['speaker']
        self.offsets = [0]
        for char in self.text:
            self.offsets.append(self.offsets[-1] + (2 if ord(char) > 65535 else 1))

    def ref(self, start, end, kind, state):
        word = self.text[start:end]
        span = self.turn, self.offsets[start], self.offsets[end]
        identity = state.aliases.get(word, f'm:{self.turn}:{span[1]}:{span[2]}')
        if word in FIRST:
            identity = f'speaker:{self.speaker}'
        return Ref(span, word, kind, identity)

    def noun(self, start, end, kind, state, strip=True):
        text = self.text
        while start < end:
            part = text[start:end]
            match = TIME.match(part) or (strip and ADVERB.match(part)) or re.match(r'^[^\w]+', part)
            if not match:
                break
            start += match.end()
        trimmed = TAIL.sub('', text[start:end])
        if not trimmed or INVALID.fullmatch(trimmed) or len(trimmed) > 16:
            return None
        return self.ref(start, start + len(trimmed), kind, state)


def argument_options(state, utterance, ref, kind, raw, blocked=False):
    if raw:
        return [Option(ref, 'local')] if ref else [EMPTY]
    is_person = kind == PERSON
    if blocked:
        return [EMPTY]
    pronoun = ref and ref.text in THIRD | IT
    local = [Option(ref, 'local')] if ref and not pronoun else []
    if is_person and state.ambiguous and not local:
        return [EMPTY]
    choices = state.people if is_person else state.things
    options = local.copy()
    for candidate in choices:
        if candidate.span[0] + 12 < utterance.turn:
            continue
        if ref and candidate.span == ref.span:
            continue
        if (candidate.text in SECOND and candidate.span[0] != utterance.turn) or (candidate.text in FIRST and (pronoun or candidate.identity != f'speaker:{utterance.speaker}')):
            continue
        if ref and ref.text in THIRD and candidate.kind != PERSON:
            continue
        if len(options) >= 4:
            break
        options.append(Option(candidate, 'pronoun' if pronoun else 'carry'))
    return options + [EMPTY]


@dataclass
class Slots:
    principal: str
    subjects: list
    objects: list
    fixed: dict
    flags: dict
    source_span: tuple | None
    corrected: bool
    subject_cue: str
    object_cue: str


def extract(utterance, state, cue, left, right, raw=False):
    text = utterance.text
    flags, speaker = scope(text, cue, left)
    before = text[left:cue.start]
    correction = bool(CORRECT.search(before))
    if SWITCH.search(before):
        state.reset()
    if GROUP.search(before):
        state.ambiguous = True
    intro = left + max([0] + [match.end() for match in BOUND.finditer(before)])
    for match in REPORT.finditer(text, intro, cue.start):
        intro = match.end()
    after = text[cue.end:right]
    end = cue.end + len(BOUND.split(after, maxsplit=1)[0])
    temporal = list(TIME.finditer(text, intro, cue.start))
    fixed = {}
    if temporal:
        fixed['time'] = utterance.ref(*temporal[-1].span(), 'time', state)
    result = RESULT.match(text, cue.end, end)
    tail = cue.end
    if result and cue.kind in ('action', 'open'):
        fixed['result'] = utterance.ref(*result.span(), 'result', state)
        tail = result.end()
    while tail < end and text[tail] in '了着过的':
        tail += 1
    principal = 'experiencer' if cue.kind in ('feeling', 'mental') else 'actor'
    object_state = cue.kind == 'condition'
    prefix = text[intro:cue.start]
    marker = re.search('(?<![一两三四五这那几])把|被|将(?!要|会)', prefix)
    topic = None
    if marker:
        passive = marker[0] == '被'
        topic = utterance.noun(intro, intro + marker.start(), THING if passive else PERSON, state)
        inside = utterance.noun(intro + marker.end(), cue.start, PERSON if passive else THING, state, passive)
        subject, obj = (inside, topic) if passive else (topic, inside)
    elif object_state:
        subject, obj = None, utterance.noun(intro, cue.start, THING, state)
    else:
        copula = re.search('(?<!不)是', prefix)
        if copula and copula.start() and not correction and text[cue.end:].startswith('的'):
            topic = utterance.noun(intro, intro + copula.start(), THING, state)
            intro += copula.end()
        subject = utterance.noun(intro, cue.start, PERSON, state)
        obj = topic or utterance.noun(tail, end, THING, state, False)
    if subject and TIME.search(subject.text):
        subject = utterance.noun(intro, temporal[-1].start(), PERSON, state)
    if subject and GROUP.search(subject.text):
        subject = None
    if subject and not HUMAN.fullmatch(subject.text):
        people = list(HUMAN.finditer(text, intro, cue.start))
        if people:
            subject = utterance.ref(*people[-1].span(), PERSON, state)
        elif not obj and OBJECT_HEAD.search(subject.text) and cue.kind in ('action', 'open'):
            obj = replace(subject, kind=THING)
            subject = None
    if subject and state.last and subject.span == state.last['roles'].get('theme'):
        subject = None
    source = utterance.ref(*speaker, PERSON, state) if speaker else None
    if flags['quoted']:
        if inside_quote(text[:cue.start]) and (not subject or subject.text in FIRST):
            subject = source
        elif subject and subject.text in THIRD and source and source.text not in FIRST | SECOND:
            subject = source
    if subject and subject.text == '谁':
        subject = None
    if obj and obj.text in THIRD | FIRST | SECOND:
        obj = replace(obj, kind=PERSON)
    if cue.kind == 'weather':
        obj = None
    if cue.kind in ('motion', 'feeling'):
        obj = None
    if subject and subject.text in IT and not object_state:
        subject = None
    if subject and subject.text not in THIRD and not GROUP.search(before):
        state.ambiguous = False
    subjects = argument_options(state, utterance, subject, PERSON, raw,
                                object_state or cue.kind == 'weather' or (flags['quoted'] and not subject))
    disconnected = state.last and not state.last['roles'].get('theme') and not obj
    objects = argument_options(state, utterance, obj, obj.kind if obj else THING, raw,
                               cue.kind in ('motion', 'feeling', 'weather') or disconnected)
    return Slots(principal, subjects, objects, fixed, flags, source.span if source else None,
                 correction, subject.text if subject else '', obj.text if obj else '')
