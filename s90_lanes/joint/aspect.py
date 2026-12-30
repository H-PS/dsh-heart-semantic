"""Bound prospective readings to the action they modify in tracked dialogue."""
from __future__ import annotations

import re

from s90_integrated.schema import utf16_offsets

from .scope import _context, _MARK, _PAUSE, _STOP


_BOUNDARY = re.compile(f"(?:{_STOP.pattern})|(?:{_PAUSE.pattern})|(?:{_MARK.pattern})")
_DEFER = re.compile(r"(?:等|待|过|一)会儿?(?!议|计|员|长|场|谈)|稍后|晚一?点儿?|回头再|过几天")
_FUTURE = re.compile(r"明天|明早|明晚|后天|明年|下(?:周|星期|个?月)|将要|即将|就要|快要")
_INTENT = re.compile(r"打算|计划|准备|想要|希望|决定|答应|(?<![回猜联思感设理])想(?!起|到|念|象|法|象力)")
_PAST = re.compile(r"已经|曾经|刚才|刚刚|昨天|昨日|昨晚|前天|去年|上周|上个月|之前|当时|刚|已")
_ASPECT = re.compile(r"(?:好|完|到|掉|走|下|出|回来|出去)?(?:了|过|啦)")
_END_PARTICLE = re.compile(r"了[呀啊哟]?$")
_OFFER = re.compile(r"(?:那|要不)我|(?:替|帮|给|为)(?:你|他|她|您)们?|先(?!生|前)|马上|这就|再(?!次)|(?<![记觉获值懂显难取])得|(?<![需重主])要")
_REQUEST = re.compile(r"^你们?(?:先(?!天|前)|帮忙|帮|去(?!年)|给|把|来)|^(?:请你?|麻烦你|让[他她你])")
_SOFTENER = re.compile(r"(?:一下|一点|点)?[吧呗]$")
_ADV = re.compile(r"还(?:没(?:有)?|未|不曾|在|正在|要|想|会|能|得(?!起))")
_SCHEDULE = re.compile(r"(?:周[一二三四五六日天末]|星期[一二三四五六天日]|早上|下午|晚上|今晚|今天|中午)再")
_SELF = re.compile(r"(?:^|那|要不|现在|\W)(?:我|咱)们?(?!的|家)")
_ACCEPT = re.compile(r"(?:^|\W)(行|好(?:的)?|没问题)[，,]\s*$")


def _right_edge(text, end):
    stop = _BOUNDARY.search(text, end, end + 32)
    return stop.start() if stop else min(len(text), end + 32)


def _modifier(text, start, end, right):
    for pattern in (_ADV, _DEFER):
        modifier = pattern.match(text, start, right)
        if (modifier and modifier.end() > end
                and (pattern is _ADV or modifier.end() < right)):
            return modifier.span()
    return None


def is_adverbial(turns, predicate):
    text, start, end = _context(turns, predicate)
    return _modifier(text, start, end, _right_edge(text, end)) is not None


def _reading(text, start, end):
    left = max(0, start - 48)
    for boundary in _BOUNDARY.finditer(text, left, start):
        left = boundary.end()
    right = _right_edge(text, end)
    modifier = _modifier(text, start, end, right)
    if modifier:
        return "adverbial", [modifier]

    prefix = text[left:start]
    suffix = text[end:right]
    subject = _SELF.search(prefix)
    strong = _DEFER.search(text, left, start) or _FUTURE.search(text, left, start)
    if strong:
        return "prospective", [strong.span()]

    modal = _INTENT.search(text, left, start)
    if modal and not text[modal.end():start].startswith(("了", "好", "过")):
        return "intention", [modal.span()]
    if (_INTENT.fullmatch(text, start, end) and suffix
            and not suffix.startswith(("了", "好", "过", "起", "到", "念", "象", "法"))):
        return "intention", [(start, end)]

    complete = _ASPECT.match(text, end, right)
    if complete:
        return "perfective", [complete.span()]
    if text[end - 1] == "了" and end - start > 1:
        return "perfective", [(end - 1, end)]
    past = _PAST.search(text, left, start)
    if past:
        return "previous", [past.span()]
    final = _END_PARTICLE.search(text, end, right)
    if final:
        return "sentence_final", [final.span()]

    schedule = _SCHEDULE.search(text, left, start)
    if schedule:
        return "prospective", [schedule.span()]
    request = _REQUEST.search(text[left:right])
    if request:
        return "directive", [(left + request.start(), left + request.end())]
    soften = _SOFTENER.search(text, end, right)
    if soften:
        return ("proposal" if subject or text.startswith("那", left) else "directive"), [soften.span()]
    if subject:
        if text[start:end] in {"去", "来"} and not _ASPECT.search(suffix):
            recipient = re.search(r"(?:给|替|帮|为)[他她您你]", suffix)
            if recipient:
                return "offer", [(end + recipient.start(), end + recipient.end())]
        offer = _OFFER.search(text, left + subject.start(), start)
        if offer:
            return "offer", [offer.span()]
        acceptance = _ACCEPT.search(text, max(0, left - 8), left)
        if acceptance:
            return "offer", [acceptance.span(1)]
        if suffix.startswith("一下"):
            return "offer", [(end, end + 2)]
    return None, []


def apply_aspect(turns, predicate, factual):
    """Annotate a fresh factuality decision and flag adverb-only predicates.

    The caller may reject an adverbial frame, retaining its proposal for
    diagnostics. A time/aspect reading can restrict an assertion, never
    establish a fact or override a source, polarity or question guard.
    """
    text, start, end = _context(turns, predicate)
    reading, cues = _reading(text, start, end)
    if not reading:
        return False
    offsets = utf16_offsets(text)
    base = predicate[1] - offsets[start]
    scope = factual["scope"]
    scope["evidence"]["aspect"] = [
        [predicate[0], base + offsets[left], base + offsets[right]] for left, right in cues
    ]
    factual["cues"]["aspect"] = reading
    if reading == "adverbial":
        factual.update(factuality="unknown", reason="adverbial_context",
                       unresolved=True, memory_eligible=False)
        return True
    if (scope["quoted"] or scope["negated"] or scope["hypothetical"]
            or factual["cues"]["question"] or factual["cues"]["imperative"]):
        return False
    if reading == "directive" and factual["factuality"] in ("asserted", "possible"):
        factual.update(factuality="not_asserted", reason="directive", memory_eligible=False)
    elif reading in {"prospective", "intention", "offer", "proposal"} and factual["factuality"] == "asserted":
        factual.update(factuality="possible", reason=reading, unresolved=True, memory_eligible=False)
    return False
