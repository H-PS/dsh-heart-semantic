"""Local proposition operators, independent of factuality and memory policy."""
from __future__ import annotations

import re

from s90_integrated.schema import ContractError, utf16_offsets


_WINDOW = 192
_PAIRS = {"“": "”", "‘": "’", "「": "」", "『": "』", "＂": "＂", '"': '"', "'": "'"}
_MARK = re.compile(r'''(?<!\\)(?:[“”‘’「」『』＂"]|(?<![A-Za-z])'|'(?![A-Za-z]))''')
_STOP = re.compile(r"[。！？!?；;.\r\n…—]|但是|不过|而是|可是|然而|其实|实际上|事实上|反而|后来|随后|却|但")
_PAUSE = re.compile(r"[，,：:、]+")
_CONDITION = re.compile(
    r"如果|假如|假若|假使|假设|倘若|倘使|如若|万一|除非|一旦|只要|即使|即便|要不是|"
    r"(?<![主要重])要是|(?<![仿宛恍如])若(?!干|无其事)"
)
_REPORT = re.compile(
    r"听说|据说|据报道|据悉|据称|传闻|听闻|转述|告诉(?:我们|他们|她们|[我你他她])?|"
    r"表示|提到|透露|声称|宣称|宣布|写道|说道|问道|回答|回复|回忆说|"
    r"(?<!老实)(?<!实话)(?<!比如)(?<![小解假如再])说(?!真的|句?实话|白了|起来|到底|不定|明|完|法|服|话)"
)
_REPORT_TAIL = re.compile(r"(?:过|了)?[ \t　，,：:]*")
# A record label needs a content delimiter. Bare topics, times and good news
# can also introduce a colon, and must not change the owner of a proposition.
_RECORD = re.compile(r"(?:原话|原文|原句|留言|回信|来信|短信|语音|答复|发言)(?:内容)?|(?:消息|回复)内容")
_RECORD_TAIL = re.compile(r"(?:是这样的|是|如下|里?写着)?[ \t　]*[：:][ \t　]*")
_RECORD_SOURCE = re.compile(
    r"(?:^|[^\w])(?:这是|那是)?(?P<name>[\u3400-\u9fffA-Za-z·]{1,8}?)"
    r"(?:(?:刚刚|刚|昨天|今天)?(?:发来|寄来|留下|写下))?的?[ \t　]*$"
)
_COLON = re.compile(r"[：:]")
_REPORT_SHIFT = re.compile(r"[，,][ \t　]*(?:至于我|换我(?:来说|说|了)|我(?:倒是|则|呢(?=[，,])))")
_NEGATION = re.compile(
    r"并不是|并非|并未|并没有|从来没(?:有)?|从未|未曾|不曾|毫不|不是|没有|"
    r"无需|无法|无从|未尝|未(?!来|必|知数)|没|"
    r"(?<!要)不(?!但|仅|只|光|妨|如|论|管|料|知不觉|得了|一定|见得)|"
    r"(?<![特别分区识告离级性])别(?!人|名|的|处|针|墅|致)|(?<![小老阿])莫(?!名|非)|勿"
)
_MODIFIER = re.compile(
    r"打算|准备|愿意|想要|可能|真的|真正|完全|及时|按时|准时|马上|已经|成功|继续|决定|来得及|"
    r"[\s还又再曾敢能肯想会愿去来要让给把被太真很都也就常先多好已能在]"
)
_OBJECT = re.compile(r"(?:把|将|给|被|向|对|跟|和|在|用|让)[^就却才又]{1,12}")
_NESTING = re.compile(r"\s*(?:能|会|得|敢|可能|可以|完全|真的|愿意|想|从来|[我你他她谁人])?\s*")
_COMPLEMENT = re.compile(r"不(?=[了到住下开动出见懂成好完掉清起上着对过])")
_INTERROGATIVE = re.compile(r"[吗呢？?]")


def _context(turns, predicate):
    if (not isinstance(predicate, (list, tuple)) or len(predicate) != 3
            or any(type(value) is not int for value in predicate)):
        raise ContractError("predicate must be an integer UTF-16 triple")
    turn, start, end = predicate
    if not isinstance(turns, list) or not 0 <= turn < len(turns) or not isinstance(turns[turn], dict):
        raise ContractError("invalid predicate turn")
    text = turns[turn].get("text")
    if not isinstance(text, str) or not 0 <= start < end <= 2 * len(text):
        raise ContractError("invalid predicate bounds")
    try:
        raw = text[:end + _WINDOW].encode("utf-16-le")
        if 2 * end > len(raw):
            raise ContractError("predicate outside UTF-16 bounds")
        target = raw[2 * start:2 * end].decode("utf-16-le")
    except UnicodeError as exc:
        raise ContractError("invalid UTF-16 boundary") from exc
    before = raw[2 * max(0, start - _WINDOW):2 * start].decode("utf-16-le", "ignore")
    after = raw[2 * end:2 * (end + _WINDOW)].decode("utf-16-le", "ignore")
    if len(target) > _WINDOW:
        target, after = target[:_WINDOW], ""
    return before + target + after, len(before), len(before) + len(target)


def _last(pattern, text, start, end):
    last = None
    for match in pattern.finditer(text, start, end):
        last = match
    return last


def _report_before(text, boundary):
    left = max(0, boundary - 20)
    if text[left:boundary].rstrip().endswith(("：", ":")):
        label = _last(_RECORD, text, left, boundary)
        if label and _RECORD_TAIL.fullmatch(text, label.end(), boundary):
            return label
    match = _last(_REPORT, text, left, boundary)
    if match and _REPORT_TAIL.fullmatch(text, match.end(), boundary):
        return match
    return None


def _continued_report(text, left, start):
    """A colon licenses continuation across pauses, not a new speaker.

    Search the bounded local sentence at the target's quote depth. Ordinary
    speech verbs without a colon retain their existing clause-local scope.
    """
    if not _COLON.search(text, left, start):
        return None
    for shift in _REPORT_SHIFT.finditer(text, left):
        if shift.start() >= start:
            break
        # Inspect the whole transition even if the target is its subject.
        left = shift.end()
    for colon in reversed(list(_COLON.finditer(text, left, start))):
        cue = _report_before(text, colon.end())
        if cue and cue.start() >= left:
            return cue
    return None


def _quote_scope(text, start, end):
    """Return enclosing marks and the nearest boundary at the target's depth."""
    stack, evidence = [], []
    boundary = 0
    for mark in _MARK.finditer(text):
        if mark.end() <= start:
            boundary = mark.end()
        if stack and _PAIRS[stack[-1].group()] == mark.group():
            opening = stack.pop()
            if opening.end() <= start and end <= mark.start():
                evidence.extend((opening.span(), mark.span()))
        elif mark.group() in _PAIRS:
            stack.append(mark)
    for opening in stack:
        if opening.end() <= start and not _STOP.search(text, opening.end(), start):
            evidence.append(opening.span())
    for left, right in tuple(evidence):
        if right <= start:
            reporter = _report_before(text, left)
            if reporter:
                evidence.append(reporter.span())
    return evidence, boundary


def _clauses(text, start, end, boundary):
    stop = _last(_STOP, text, boundary, start)
    sentence_start = stop.end() if stop else boundary
    previous = current = sentence_start
    for pause in _PAUSE.finditer(text, current, start):
        previous, current = current, pause.end()

    condition = _last(_CONDITION, text, previous, start)
    if not condition:
        suffix = re.search(r"的话(?=\s*[,，:：。！？!?；;]|$)", text[previous:end + 16])
        if suffix:
            left = previous + suffix.start()
            if left < current or not re.search(r'''[，,。！？!?；;：“”「」『』\n]''', text[end:left]):
                condition = re.compile("的话").match(text, left)

    origin = previous if condition and condition.start() < current else current
    reporter = (_last(_REPORT, text, origin, start) or _report_before(text, origin)
                or _continued_report(text, sentence_start, start))
    if reporter:
        current = max(current, reporter.end())
    if condition and condition.end() <= start:
        current = max(current, condition.end())
    return current, reporter, condition


def _negations(text, boundary, start, end):
    """Only compose adjacent operators licensing the same predicate."""
    candidates = []
    for match in _NEGATION.finditer(text, max(boundary, start - 24)):
        if match.start() > start:
            break
        # A standalone 没有 can carry the entire elliptical negative claim.
        if match.start() == start and match.end() >= end and match.group() != "没有":
            break
        left, right = match.span()
        if left > boundary and text[left - 1] == text[left + 1:left + 2] and text[left] in "没不":
            stop = _STOP.search(text, end)
            limit = stop.end() if stop else len(text)
            if text[left - 1:left + 1] != "还没" or _INTERROGATIVE.search(text, end, limit):
                continue
        candidates.append(match)

    cues = []
    if candidates:
        nearest = candidates[-1]
        gap = text[nearest.end():start]
        if not _MODIFIER.sub("", gap) or _OBJECT.fullmatch(gap):
            cues.append(nearest.span())
            if len(candidates) > 1:
                outer = candidates[-2]
                if _NESTING.fullmatch(text[outer.end():nearest.start()]):
                    cues.insert(0, outer.span())

    complement = _COMPLEMENT.search(text, start + 1, end + 2)
    if complement and text[complement.start() - 1] != text[complement.end()]:
        cues.append(complement.span())
    return cues


def proposition_scope(turns: list[dict], predicate: list[int], *, contrast_targets=None) -> dict:
    """Resolve three independent flags at a UTF-16 half-open predicate span.

    Evidence contains original cue spans in text order, including both cancelled
    operators under ``negated``. Quotation marks and speech verbs are separate
    cues. No prior turn, speaker identity, or event status is inferred.
    """
    text, start, end = _context(turns, predicate)
    quotes, boundary = _quote_scope(text, start, end)
    boundary, reporter, condition = _clauses(text, start, end, boundary)
    if reporter:
        quotes.append(reporter.span())
    negatives = _negations(text, boundary, start, end)
    offsets = utf16_offsets(text)
    base = predicate[1] - offsets[start]

    kind, qualifiers = None, []
    if contrast_targets is not None:
        from .contrast import resolve

        kind, negatives, qualifiers = resolve(text, boundary, start, end, negatives, offsets,
                                              base, contrast_targets.get(predicate[0], ()))

    def spans(cues):
        return [[predicate[0], base + offsets[left], base + offsets[right]]
                for left, right in sorted(set(cues))]

    return {
        **({"contrast": kind} if kind else {}),
        "negated": len(negatives) % 2 == 1,
        "quoted": bool(quotes),
        "hypothetical": condition is not None,
        "double_negation": len(negatives) == 2,
        "evidence": {
            "negated": spans(negatives),
            **({"qualification": spans(qualifiers)} if qualifiers else {}),
            "quoted": spans(quotes),
            "hypothetical": spans([condition.span()] if condition else []),
        },
    }


def report_details(turns, evidence):
    """Identify explicit, adjacent sources only. A speech verb is not a name."""
    direct = False
    reports = []
    source = None
    for turn, start, end in evidence:
        raw = turns[turn]["text"].encode("utf-16-le")
        mention = raw[2 * start:2 * end].decode("utf-16-le")
        if mention in _PAIRS or mention in _PAIRS.values():
            direct = True
            continue
        reports.append(mention)
        # A nested statement has its own attribution, even if unattributed.
        source = None
        if mention in {"据说", "据悉", "听说", "听闻", "传闻", "据报道", "据称"}:
            continue
        prefix = raw[2 * max(0, start - 32):2 * start].decode("utf-16-le", "ignore")
        if _RECORD.fullmatch(mention):
            match = _RECORD_SOURCE.search(prefix)
        else:
            prefix = re.split(r"[听据]", prefix)[-1]
            match = re.search(
                r"(?:^|[^\w])(?:昨天|刚才|今天|后来)?"
                r"(?P<name>[\u3400-\u9fffA-Za-z·]{1,8}?)(?:里|昨天|今天|曾经|刚才|刚|曾|也|还|又|没|没有)?\s*$",
                prefix)
        if match:
            name = match["name"]
            if name in {"谁", "有人", "别人", "据", "听", "昨天", "之前", "刚才"}:
                continue
            lower = start - utf16_offsets(prefix[match.start("name"):])[-1]
            source = [turn, lower, lower + utf16_offsets(name)[-1]]
    return direct, reports, source


def inside_open_quote(text):
    """Guard memory when the opening mark lies outside the local cue window."""
    stack = []
    for match in _MARK.finditer(text):
        mark = match.group()
        if stack and stack[-1] == mark:
            stack.pop()
        elif mark in _PAIRS:
            stack.append(_PAIRS[mark])
    return bool(stack)
