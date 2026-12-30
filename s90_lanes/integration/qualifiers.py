"""Recognize complete, short discourse operators in original Python coordinates.

These are additional readings for the qualified journal. A partial parse is
never a license to reach across a message boundary. Scope and attribution
remain with the journal, which also owns version checks and UTF-16 projection.
"""
import re

from s90_lanes.joint import modality
from s90_lanes.joint.scope import _CONDITION

_LIMIT = 64
# One time phrase may occur before or after the speaker. A short sequence
# of aspect and focus particles is distinct from an arbitrary word prefix.
_TIME = re.compile(
    r"(?:(?:大?[前后]天|[昨今明]天|那天|当天|上周[一二三四五六日天]?|那年)"
    r"(?:凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|半夜)?"
    r"|[昨前当今]晚|昨夜|今早|那时(?:候)?|当时|刚刚|刚才|之前|以前|曾经|先前|原先|一开始)"
)
_SELF = re.compile(r"我(?:自己)?|本人")
_ASPECT = re.compile(r"原本|原来|本来|一直|一度|还|也|又|曾|刚|就|才|总|正")
_DELIMITER = re.compile(r"(?:了|过)?\s*[:：]")
# A backward reading requires an actual reference. A comma may separate the
# topic from its comment, but cannot skip another topic, speaker or sentence.
_TOPIC = re.compile(
    r"(?:关于|至于)?(?:我(?:刚才|刚刚|之前)?(?:说|讲|提到|写)的|上面|刚才|刚刚|前面)?"
    r"(?:[这那](?:一?(?:点|件事|回事|句(?:话)?|段(?:话)?)|事(?:儿)?|个|些)?|上(?:一)?句(?:话)?)"
    r"(?:吧|呢|啊|呀)?"
)
_PAUSE = re.compile(r"[，,]")
_ASIDE = re.compile(r"其实|说实话|老实说|坦白说|说真的|实话说|坦率地说")
_STANCE = re.compile(r"其实|实在|真的|现在|已经|也|还|并|真|仍然|仍|确实")
_COPULA = re.compile(r"仅仅是|不过是|只是|纯属|是")
_OWNER = re.compile(r"我(?:自己)?的")
_DOUBT = re.compile(r"记不准|记不太清(?:楚)?|记不太准|没(?:有)?把握|不能肯定|不太敢肯定|不一定记得清")


class _Cursor:
    """Bounded left-to-right matcher. Never search past unmatched material."""

    def __init__(self, text, left, right):
        self.text, self.at, self.end = text, left, right
        self._space()

    def _space(self):
        while self.at < self.end and self.text[self.at].isspace():
            self.at += 1

    def take(self, pattern):
        match = pattern.match(self.text, self.at, self.end)
        if match:
            self.at = match.end()
            self._space()
        return match

    def modifiers(self, pattern):
        for _ in range(3):
            if not self.take(pattern):
                break


def opening(text, left, right):
    if right - left > _LIMIT:
        return None
    c = _Cursor(text, left, right)
    time = c.take(_TIME)
    subject = c.take(_SELF)
    if subject and not time:
        c.take(_TIME)
    # A conditional needs a delimiter. Do not consume a standalone question
    # or a topic such as “假设的前提”, or allow a missing proposition twice.
    if not subject:
        condition = c.take(_CONDITION)
        if condition:
            return condition if text[c.at:right] in (":", "：") else None
    c.modifiers(_ASPECT)
    cue = c.take(modality._CUE)
    if not cue or cue.lastgroup not in ("belief", "imagined", "uncertain"):
        return None
    if c.at == right:
        return cue if cue.lastgroup == "belief" else None
    if c.take(_DELIMITER) and c.at == right:
        return cue
    return None


def evaluation(text, left, right):
    if right - left > _LIMIT:
        return None
    c = _Cursor(text, left, right)
    if not c.take(_TOPIC):
        return None
    c.take(_PAUSE)
    if c.take(_ASIDE):
        c.take(_PAUSE)
    c.take(_SELF)
    c.modifiers(_STANCE)
    copula = c.take(_COPULA)
    owner = c.take(_OWNER)
    cue = c.take(_DOUBT) or c.take(modality._CUE)
    if not cue or not modality._BACK_END.fullmatch(text, c.at, right):
        return None
    if cue.re is _DOUBT or cue.lastgroup == "uncertain":
        return cue if not owner and not copula else None
    if cue.group() in modality._BACK_CUE and (copula or owner):
        return cue
    return None
