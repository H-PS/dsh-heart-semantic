"""Bind a speech edit to a claim, separately from cancelling an action."""
from __future__ import annotations

from dataclasses import dataclass
import re

from s90_integrated.schema import utf16_length
from s90_lanes.joint.scope import proposition_scope

from .controls import HORIZON, match_object, named_targets


_EDIT = re.compile(
    r"\s*(?:我|本人)?(?:刚才|刚刚|刚|方才)?(?:我)?\s*"
    r"(?:(?P<withdraw>撤回|收回)了?(?:我)?(?:(?P<sentence>[上前]一?句话?)|"
    r"(?P<message>[上前]一?条(?:消息|发言)?)|(?P<own>刚才(?:说的|的)(?:那句)?话))"
    r"|(?P<repair>说错|讲错|记错|写错|打错|口误|笔误)了?)"
    r"(?=$|[\s，,。.!！；;：:])"
)
_TOPIC = re.compile(r"(?:关于)?([^，,。！？!?；;：:\s]{1,32}?)(?:其实是|不是|是)")
_STOP = re.compile(r"[。！？!?.\n]")
_UNSURE = re.compile(r"[?？吗]|是否|能否|如果|假如|要是|听说|据说|[‘’“”「」『』＂\"]")
_CLAUSE = re.compile(r"[^，,。！？!?；;：:\r\n]+")
_OPERATION = r"撤回|收回|说错|讲错|记错|写错|打错|口误|笔误"
_DESCRIPTION = (
    r"(?:我?(?:刚才|刚刚|之前|开头|最开始)?(?:说过?|提到)的?)?"
    r"(?P<description>\S{2,64}?)(?:的?[那这](?:一?句话?|件事|条消息)|的事)"
)
_AFTER = re.compile(rf"{_DESCRIPTION}(?:我|本人)?(?P<doubt>可能|好像|似乎|也许)?(?:{_OPERATION})了?")
_BEFORE = re.compile(rf"(?:我|本人)?(?:撤回|收回)了?{_DESCRIPTION}")
_REPORT = re.compile(r"转述|告诉我|假设|万一|假若|倘若|要是|即使|[：:\r\n]")
_DAY = re.compile(r"(?:星期|礼拜|周)[一二三四五六日天]|(?:今|明|昨|前|后)天|\d{1,2}月\d{1,2}[日号]")
_PAUSE = re.compile(r"[\s\U0001f300-\U0001faff\ufe0f]*(?:(?:啊|哎呀?|唉|呃|噢|哦|不对|等等)[，,。！!\s]+)?")
_BOUNDARY = re.compile(r"[，,。；;！!]")
_FILLER = re.compile(r"啊|哎呀?|唉|呃|噢|哦")
_RESTART = re.compile(rf"(?:{_FILLER.pattern})?(?:不对|(?:我|本人)?(?:更正|纠正)(?:一下)?)")
_FIRST = re.compile(r"[\s\U0001f300-\U0001faff\ufe0f]*(?:我|本人)(?![们的])")


@dataclass(frozen=True)
class ClaimReference:
    bounds: tuple[int, int]

    def link(self, turns, turn, predicate, original):
        """Align a whole description to the same frame, not just a shared noun."""
        prior, start, end = predicate
        if prior != original[0] or not 0 < turn - prior < HORIZON:
            return None
        raw = turns[prior]['text'].encode('utf-16-le')
        verb = raw[2 * start:2 * end].decode('utf-16-le')
        term = raw[2 * original[1]:2 * original[2]].decode('utf-16-le')
        text = turns[turn]['text']
        left, right = self.bounds
        day = _DAY.match(text, left, right)
        if day:
            prefix = raw[:2 * start].decode('utf-16-le')
            if not re.search(r'(?:^|[，,。；;])我?' + re.escape(day.group()) + r'我?$', prefix):
                return None
            left = day.end()
        if text.startswith('我', left, right):
            prefix = raw[:2 * start].decode('utf-16-le')
            if not prefix.endswith('我'):
                return None
            left += 1
        description = text[left:right]
        if description != term:
            if description in (verb + term, verb + '了' + term, verb + '过' + term):
                left = right - len(term)
            elif description in (term + verb, term + verb + '了', term + verb + '过'):
                right = left + len(term)
            else:
                return None
        return match_object(turns, turn, (left, right), original)


@dataclass(frozen=True)
class SpeechEdit:
    kind: str
    cue_end: int
    origin: int | None = None
    sentence_start: int = 0
    topic: tuple[int, int] | None = None
    verb: str | None = None
    reference: ClaimReference | None = None
    pending: bool = False
    cue_start: int = 0
    restart_action: tuple[int, int] | None = None

    def covers(self, predicate):
        return predicate[1] < self.cue_end and self.cue_start < predicate[2]

    def accepts(self, turns, predicate):
        if predicate[0] != self.origin or predicate[1] < self.sentence_start:
            return False
        if self.kind == 'inline' and predicate[2] > self.cue_start:
            return False
        if self.restart_action:
            start, end = self.restart_action
            return predicate[1] == start and predicate[2] in (end - 1, end)
        if not self.verb:
            return True
        raw = turns[self.origin]["text"].encode("utf-16-le")
        return raw[2 * predicate[1]:2 * predicate[2]].decode("utf-16-le") == self.verb

    def evidence(self, turn, text):
        if self.kind == 'inline':
            return [turn, self.cue_start, self.cue_end]
        return [turn, 0, utf16_length(text)]

    def targets(self, turns, turn, segment, records, anchors):
        if self.topic:
            return named_targets(turns, turn, self.topic, anchors, claim=True, reference=self.reference)
        return [(record, None) for record in records if record.active
                and record.event["segment"] == segment and record.event["source"] == "speaker"
                and record.event["speaker"] == turns[turn]["speaker"]
                and self.accepts(turns, record.event["predicate"])]


def _named_edit(turns, turn):
    text = turns[turn]['text']
    if _REPORT.search(text) or len(re.findall(_OPERATION, text)) != 1:
        return None
    for clause in _CLAUSE.finditer(text):
        match = _AFTER.fullmatch(text, *clause.span()) or _BEFORE.fullmatch(text, *clause.span())
        if not match:
            continue
        start = utf16_length(text[:match.start()])
        end = utf16_length(text[:match.end()])
        scope = proposition_scope(turns, [turn, start, end])
        if scope['quoted'] or scope['hypothetical'] or re.search(r'说|转告|发来|写道|回复|念|示例', text[:match.start()]):
            return None
        bounds = match.span('description')
        pending = bool(match.groupdict().get('doubt'))
        return SpeechEdit('reference', end, topic=bounds, reference=ClaimReference(bounds),
                          pending=pending, cue_start=start)
    return None


def _restart(turns, turn):
    """Require an aligned first-person restatement for an otherwise ambiguous cue."""
    text = turns[turn]['text']
    if _REPORT.search(text) or re.search(r'说|写道|回复|发来|转告|示例', text):
        return None
    clauses = [part for part in _CLAUSE.finditer(text) if part.group().strip()]
    markers = [i for i, part in enumerate(clauses) if _RESTART.fullmatch(part.group().strip())]
    if len(markers) != 1 or not 0 < markers[0] < len(clauses) - 1:
        return None
    i = markers[0]
    # A single filled pause may precede the cue. Never skip a content
    # clause, and cite only the marker itself as evidence for withdrawal.
    # https://aclanthology.org/D14-1009/
    previous = i - 1
    if _FILLER.fullmatch(clauses[previous].group().strip()):
        if not previous or not re.fullmatch(r'\s*[,，]\s*', text[clauses[previous].end():clauses[i].start()]):
            return None
        previous -= 1
    before, cue, after = clauses[previous], clauses[i], clauses[i+1]
    old = _FIRST.match(before.group())
    new = _FIRST.match(after.group())
    if not old or not new:
        return None
    left, right = before.group()[old.end():].strip(), after.group()[new.end():].strip()
    # A bare disagreement or identical repetition is not a correction. Keep the
    # shared action anchored to the left of the changed complement.
    action = re.match(r'([\u3400-\u9fff]{1,4}?[了过着])(?=.)', left)
    if (not action or not right.startswith(action[1])
            or re.search(r'没|不|未|要|让|叫|请', action[1])):
        return None
    old_value, new_value = (s[action.end():].strip().rstrip('啊呀哦啦呢吧嘛').strip()
                            for s in (left, right))
    if not old_value or not new_value or old_value == new_value:
        return None
    lo = cue.start() + len(cue.group()) - len(cue.group().lstrip())
    hi = cue.start() + len(cue.group().rstrip())
    start, end = utf16_length(text[:lo]), utf16_length(text[:hi])
    scope = proposition_scope(turns, [turn, start, end])
    if scope['quoted'] or scope['hypothetical']:
        return None
    head = before.start() + old.end()
    offset = utf16_length(text[:text.index(left, head, before.end())])
    return SpeechEdit('inline', end, turn, utf16_length(text[:before.start()]), cue_start=start,
                      restart_action=(offset, offset + utf16_length(action[1])))


def _inline_edit(turns, turn):
    text = turns[turn]['text']
    if _REPORT.search(text) or len(re.findall(_OPERATION, text)) != 1:
        return None
    previous = 0
    for stop in _BOUNDARY.finditer(text):
        start = _PAUSE.match(text, stop.end()).end()
        marker = _EDIT.match(text, start)
        if marker and marker['repair']:
            clause = text[previous:stop.start()].strip()
            if not _FIRST.match(clause):
                return None
            left = utf16_length(text[:start])
            right = utf16_length(text[:marker.end()])
            scope = proposition_scope(turns, [turn, left, right])
            if scope['quoted'] or scope['hypothetical'] or re.search(r'说|写道|回复|发来|转告', text[:start]):
                return None
            return SpeechEdit('inline', right, turn, utf16_length(text[:previous]), cue_start=left)
        previous = stop.end()
    return None


def speech_edit(turns, turn):
    """Resolve relative references against messages, not the last surviving event."""
    text = turns[turn]["text"]
    if _UNSURE.search(text):
        return None
    if not re.search(_OPERATION, text):
        return _restart(turns, turn) if _RESTART.search(text) else None
    marker = _EDIT.match(text, _PAUSE.match(text).end())
    if not marker:
        return _named_edit(turns, turn) or _inline_edit(turns, turn)
    start = marker.start("withdraw" if marker["withdraw"] else "repair")
    end = utf16_length(text[:marker.end()])
    scope = proposition_scope(turns, [turn, utf16_length(text[:start]), end])
    if any(scope[key] for key in ("quoted", "hypothetical", "negated", "double_negation")):
        return None
    origin = turn - 1
    kind = marker.lastgroup
    verb = None
    if marker["repair"]:
        tail = re.match(r"[\s，,。.!！；;：:]*", text[marker.end():]).end() + marker.end()
        topic = _TOPIC.match(text, tail)
        if topic and not text.startswith(("是", "不是"), tail):
            if topic[1].endswith("的"):
                verb = topic[1].removeprefix("我")[:-1]
            elif topic[1] not in {"我", "其实", "应该", "正确的"}:
                return SpeechEdit("topic", end, topic=topic.span(1))
    if kind in {"own", "repair"}:
        limit = HORIZON if kind == "own" else 3
        while origin >= 0 and turns[origin]["speaker"] != turns[turn]["speaker"] and turn - origin < limit:
            origin -= 1
        if turn - origin >= limit:
            origin = -1
    if origin < 0 or turns[origin]["speaker"] != turns[turn]["speaker"]:
        return SpeechEdit(kind, end)
    sentence_start = 0
    if kind == "sentence":
        previous = turns[origin]["text"].rstrip("。！？!?.\n \t\r")
        boundary = max((stop.end() for stop in _STOP.finditer(previous)), default=0)
        sentence_start = utf16_length(previous[:boundary])
    return SpeechEdit(kind, end, origin, sentence_start, verb=verb)
