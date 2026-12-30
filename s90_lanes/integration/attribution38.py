"""Turn-local evidence links for unmarked speech in consumer views."""
from bisect import bisect_left
import re
from typing import NamedTuple

from s90_integrated.schema import utf16_offsets


_LINE_BREAK = re.compile(r"[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]")
_PAIRS = {"“": "”", "‘": "’", "「": "」", "『": "』", '"': '"', "＂": "＂"}
_RECORD = r"(?:(?:原[话文句]|留言|[来回短]信|邮件|语音|答复|回复|发言|引文|的消息|日记|信件|便条)(?:内容)?|消息内容)"
_SPEECH = r"(?:写着|回答|转述|转发|告诉我|发来一句|(?<!老实)(?<!实话)(?<!我来)(?<!我想)(?<![小解假如再])说)"
_HEADING = re.compile(
    rf"(?:(?:{_RECORD}\s*(?:如下|是这样的|是|里?写着)|[写说问]道)\s*[：:]?"
    rf"|(?:{_RECORD}|{_SPEECH}|发来(?:一[条封])?(?:消息|私信|信))\s*[：:])\Z"
)
# Only a singular inline utterance can end at a sentence break. Letters,
# multiline records and explicit passages continue to use block boundaries.
_INLINE = re.compile(r"(?:(?:原话|原句)(?:是)?|发来一句)\s*[：:]\s*\Z")
_PIVOT = re.compile(
    r"(?:至于我|换我(?:来说|说|了)|说回我|我(?:倒是|则|呢(?=[，,])|[：:])"
    r"|我(?:自己)?的(?:感受|看法|想法)(?:是|如下)?\s*[：:])"
)
_LIVE = re.compile(
    r"(?:(?:现在|接下来|下面)?(?:轮到|换|该)我(?:来)?(?:讲|说|谈|发言|答复|回答|回复)"
    r"(?:说|讲|谈)?(?:我?自己(?:的事)?)?了?\s*[，,。！!：:]?"
    r"|(?:现在我|我(?:现在|当场|此刻|来))(?:当场|亲自|来)?(?:说|发言|答复|回答|回复)\s*[：:])"
)
_FINISH = re.compile(r"(?:引[文用述]|原文|转[发述]|摘录)(?:到此为止|(?:到此)?(?:结束|完毕|完))")
# Aggregate captions can seal a block. Singular captions only attach to the
# nearest sentence. Require a complete attribution, not a mention or question.
_CAPTION = re.compile(
    rf"(?:(?P<all>以上|上面|上述|前面)(?:(?P<many>几段|几句)|这些|内容)?(?:都|全)?(?:是|为|来自)"
    rf"|这(?:一?[句段](?:话|文字)?)?(?:是|出自|来自))"
    rf"(?:(?:[\w·]{{1,16}}的)?(?:{_RECORD}|话|消息)(?:全文|原文)?"
    rf"|[\w·]{{1,16}}(?:[说讲写发]|转述|转发)的)"
)
_CREDIT = re.compile(
    rf"(?:摘自|转自|引自|节选自|出自)[\w·]{{1,24}}"
    rf"|(?!这|以上|上面|前面|上述)[\w·]{{1,12}}(?:[说写问]道?|的{_RECORD})"
)
_DOUBT = re.compile(r"不是|并非|没[有说写讲]|未[曾说写讲]|想说|据说|听说|[？?吗]")
_SUFFIX = re.compile(r"(?:—{2,}|-{2,}|[（(])\s*")
_SPLIT = re.compile(r"\ufffc+|[，,。！？!?；;：:]+|(?<!—)(?=——)|(?<!-)(?=--)|(?=[（(])")
_END = "，,。！!；;）)"


class _Cue(NamedTuple):
    kind: str
    start: int
    end: int
    indent: int | None


class _Link(NamedTuple):
    start: int
    end: int
    head: _Cue | None
    tail: _Cue | None


def _outside_quotes(line, stack):
    visible = []
    for char in line:
        if stack and stack[-1] == char:
            stack.pop()
        elif char in _PAIRS:
            stack.append(_PAIRS[char])
        elif not stack:
            visible.append("\ufffd" if char == "\ufffc" else char)
            continue
        visible.append("\ufffc")
    return "".join(visible)


def _clauses(line):
    """Keep every boundary in original code points, even across nested quotes."""
    start = 0
    for mark in _SPLIT.finditer(line):
        if mark[0].startswith("\ufffc"):
            if mark.start() > start:
                yield start, mark.start()
            yield mark.span()
        elif mark.end() > start:
            yield start, mark.end()
        start = mark.end()
    if start < len(line):
        yield start, len(line)


def _kind(clause, front, tail, recover):
    if clause[0] == "\ufffc":
        return "quote"
    if tail and not _DOUBT.search(clause):
        prefix = _SUFFIX.match(clause)
        caption = clause[prefix.end() if prefix else 0:].rstrip(_END).rstrip()
        match = _CAPTION.fullmatch(caption)
        if match:
            if match["many"]:
                return "many"
            return "all" if match["all"] else "last"
        if prefix and _CREDIT.fullmatch(caption):
            return "last"
        if _FINISH.fullmatch(caption):
            return "end"
    if recover and _LIVE.fullmatch(clause):
        return "live"
    if _PIVOT.match(clause):
        return "pivot"
    if front and _HEADING.search(clause):
        return "head"
    return "text"


def _cues(text, front, tail, recover):
    offset = 0
    stack = []
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip()
        body = line.lstrip()
        indent = len(line) - len(body)
        if not body:
            yield _Cue("blank", offset, offset + len(raw), 0)
        elif body.startswith((">", "＞")) and not stack:
            yield _Cue("marked", offset, offset + len(raw), indent)
        else:
            visible = _outside_quotes(line, stack)
            for left, right in _clauses(visible):
                clause = visible[left:right].strip()
                if clause:
                    yield _Cue(_kind(clause, front, tail, recover), offset + left, offset + right, indent)
                    indent = None
        offset += len(raw)


def _links(text, *, front=True, tail=True, bridge=True, recover=True, cues=None):
    """Resolve forward and backward edges in reading order.

    Retain both possible ends of an open block until a new source, explicit
    boundary or message end. Only a paired aggregate caption licenses bridging.
    A standalone credit cannot cross a prior credit, heading or quoted line.
    """
    head = first = stop = None
    passage = paragraph = sentence = None
    gap = new_sentence = True
    single_line = not _LINE_BREAK.search(text.rstrip())
    inline_stop = None
    terminated = False
    for cue in cues if cues is not None else _cues(text, front, tail, recover):
        kind = cue.kind
        if kind in ("head", "marked", "end", "all", "many", "last"):
            aggregate = kind in ("all", "many")
            # A closing block marker is stronger than a tentative sentence
            # boundary. A real speaker change still ends the report.
            limit = stop if kind == "end" or inline_stop is None else inline_stop
            linked = first is not None and (aggregate or (kind == "last" and limit is None))
            if first is not None:
                end = cue.start if (bridge and aggregate) or limit is None else limit
                yield _Link(first.start, end, head, cue if linked else None)
            # A local signature after a soft end can start a separate report.
            if (aggregate or kind == "last") and not linked:
                start = passage if kind == "many" else paragraph if aggregate else sentence
                if start is not None and (first is None or (limit is not None and start >= limit)):
                    yield _Link(start, cue.start, None, cue)
            if kind == "marked":
                yield _Link(cue.start, cue.end, cue, None)
            head = cue if kind == "head" else None
            first = stop = passage = paragraph = sentence = None
            inline_stop = None
            terminated = False
            gap = new_sentence = True
            continue

        if kind == "blank":
            if first is not None and stop is None:
                stop = cue.start
            # Delay resetting the paragraph until actual prose arrives.
            # A caption may be separated from its content by a blank line.
            gap = new_sentence = True
            continue
        if kind == "quote":
            if first is None:
                head = None
            passage = paragraph = sentence = None
            gap = new_sentence = True
            continue

        if first is not None and stop is None:
            dedent = cue.indent is not None and cue.indent < (first.indent or 0)
            if dedent or kind in ("pivot", "live"):
                stop = cue.start
            elif (terminated and single_line and inline_stop is None and head is not None
                  and _INLINE.search(text, head.start, head.end)):
                inline_stop = cue.start
        elif head is not None and first is None:
            first = cue
        if kind == "live":
            passage = paragraph = sentence = None
            gap = new_sentence = True
            continue
        if passage is None:
            passage = cue.start
        if gap:
            paragraph = cue.start
            gap = False
        if new_sentence or cue.indent is not None:
            sentence = cue.start
        # The caption cursor also resets on quotations. Only an actual
        # unquoted terminator may close an unmarked inline utterance.
        terminated = new_sentence = text[cue.end - 1] in "。！？!?；;"

    if first is not None:
        limit = inline_stop if inline_stop is not None else stop
        yield _Link(first.start, limit if limit is not None else len(text), head, None)


def _decode(text, **features):
    if not (_LINE_BREAK.search(text) or text.lstrip().startswith((">", "＞"))
            or re.search(r"[：:（(]|——|--|以上|上述|上面|前面|这", text)):
        return ()
    links = list(_links(text, **features))
    if not links:
        return ()
    offsets = utf16_offsets(text)
    return tuple((offsets[edge.start], offsets[edge.end]) for edge in links)


def report_ranges(text):
    """Sorted, disjoint UTF-16 half-open intervals for this message only."""
    return _decode(text)


def in_report(span, reports):
    turn, start, end = span
    ranges = reports[turn]
    position = bisect_left(ranges, (end,))
    return start < end and position > 0 and ranges[position - 1][1] > start
