"""Optional clause readings on the journal's original code-point windows.

The journal supplies the last unquoted fragment or the first complete
sentence and checks attribution afterwards. A match is only a reason to
suspend a personal reading. It never identifies a speaker or a true claim.
"""
import re

from s90_lanes.joint import modality
from s90_lanes.joint.scope import _REPORT, _REPORT_TAIL
from . import attribution38, qualifiers as q


# A relative interval can be deictic or measured from the current turn.
# Match the longer date before bare times such as 上周 or 昨晚.
_COUNT = r"(?:[零一二两三四五六七八九十百半几]{1,4}|[0-9]{1,3})"
_INTERVAL = r"(?:分钟|小时|天|星期|礼拜|周|个月|年)"
_RELATIVE = re.compile(
    rf"(?:{_COUNT}{_INTERVAL}(?:以|之)?前|前{_COUNT}{_INTERVAL}"
    r"|[前那这]一?(?:段时间|阵子?|段日子)|上上?(?:个月[初底末]?|周[一二三四五六日天末]?|星期[一二三四五六日天末]?)"
    r"|[去前]年(?:[初底末]|冬天|夏天|秋天|春天)?|最近|前些日子)"
    r"(?:凌晨|早上|早晨|上午|中午|下午|傍晚|晚上|夜里|半夜)?"
)
_PHASE = re.compile(r"(?:临睡|睡觉|入睡|出门|起床)(?:之)?前|(?:醒来|到家|起床)(?:之)?后")
_DISTANCE = re.compile(r"曾经|一向|仍然|居然|竟然|甚至|竟|" + q._ASPECT.pattern)
_COLON = re.compile(r"[:：]")
_PERSON = re.compile(r"让(?:我们?|咱们)|我们?|咱们")
_INVITATION = re.compile(r"不妨|可以|请")
_FIRST = re.compile(r"先")
_PROPOSE = re.compile(r"来")
_LIGHT_VERB = re.compile(r"(?:做|作|有|提|提出)一?个")
_SCENARIO = re.compile(r"假设|设想")
_ANALOGY = re.compile(r"打一?个")
_COMPARISON = re.compile(r"比方")
_IMPERATIVE = re.compile(r"试想|假设|设想|想象|想像|假想|假定")
_BRIEF = re.compile(r"一下|一番")
_PARTICLE = re.compile(r"吧")

_REFERENCE = re.compile(r"(?:我?(?:刚才|刚刚|刚|前面|上面|之前)(?:说|讲|提到|写)的)")
_MESSAGE = re.compile(r"(?:[这那上]一?条(?:消息|信息)|[这那]件事情)(?:吧|呢|啊|呀)?")
_POSSIBILITY = re.compile(r"有可能|可能|也许|大概|恐怕|没准儿?|说不准|说不定|或许|好像")
_MISTAKE = re.compile(r"(?:记|想)(?:错|混|岔|反|串)|记不(?:大|很|太)?(?:清楚|清|准确|准|真切)|不太记得")


def _valid(text, left, right):
    return (0 <= left < right <= len(text) and right - left <= q._LIMIT
            and not attribution38._LINE_BREAK.search(text, left, right))


def _time(cursor):
    date = cursor.take(_RELATIVE) or cursor.take(q._TIME)
    return cursor.take(_PHASE) or date


def _prompt(cursor):
    """Separate a nominal hypothesis from a verb taking an open complement."""
    cursor.take(_PERSON)
    cursor.take(_INVITATION)
    cursor.take(_FIRST)
    cursor.take(_PROPOSE)
    if cursor.take(_LIGHT_VERB):
        cue = cursor.take(_SCENARIO)
    elif cursor.take(_ANALOGY):
        cue = cursor.take(_COMPARISON)
    else:
        cue = cursor.take(_IMPERATIVE)
        cursor.take(_BRIEF)
    cursor.take(_PARTICLE)
    if cue and cursor.take(_COLON) and cursor.at == cursor.end:
        return cue
    return None


def opening(text, left, right):
    """Recognize an unfinished final operator. Never scan past a subject."""
    if not _valid(text, left, right):
        return None
    c = q._Cursor(text, left, right)
    time = _time(c)
    prompt = _prompt(q._Cursor(text, c.at, right))
    if prompt:
        return prompt
    if c.take(q._SELF) and not time:
        _time(c)
    c.modifiers(_DISTANCE)
    cue = c.take(modality._CUE)
    if not cue or cue.lastgroup not in ("belief", "imagined", "uncertain"):
        return None
    if c.at == right:
        return cue if cue.lastgroup == "belief" else None
    return cue if c.take(q._DELIMITER) and c.at == right else None


def evaluation(text, left, right):
    """A first-sentence retrospective needs a topic and no new complement."""
    if not _valid(text, left, right):
        return None
    c = q._Cursor(text, left, right)
    c.take(_REFERENCE)
    if not (c.take(_MESSAGE) or c.take(q._TOPIC)):
        return None
    c.take(q._PAUSE)
    if c.take(q._ASIDE):
        c.take(q._PAUSE)
    subject = c.take(q._SELF)
    c.modifiers(q._STANCE)
    possibility = c.take(_POSSIBILITY)
    copula = c.take(q._COPULA)
    if not subject and (possibility or copula):
        c.take(q._SELF)
    cue = c.take(_MISTAKE) or c.take(q._DOUBT) or c.take(modality._CUE)
    if not cue or not modality._BACK_END.fullmatch(text, c.at, right):
        return None
    if cue.re in (_MISTAKE, q._DOUBT) or cue.lastgroup == "uncertain":
        return cue
    return None


_RELAY = re.compile(r"(?:转告|转达)(?:我们?|你们?|他们?|她们?)?|(?:对|跟|向)(?:我们?|你们?|他们?|她们?)讲")
_BARRIER = re.compile(r"[。.!！;；?？:：，,\r\n\v\f\x1c-\x1e\x85\u2028\u2029“”‘’「」『』\"＂']")


def owner_unknown(text, after, start):
    """Look back over at most two time/aside clauses to a reporting verb.

    A comma cannot certify that a quotation ended. Do not cross the journal's
    closure or skip arbitrary clauses, new speakers, quotes or line breaks.
    """
    if not 0 <= after < start <= len(text):
        return False
    left = max(after, start - q._LIMIT)
    prefix = text[left:start].rstrip(" \t　")
    for _ in range(3):
        if not prefix.endswith(("，", ",")):
            break
        body = prefix[:-1]
        split = max((m.end() for m in _BARRIER.finditer(body)), default=0)
        clause = body[split:].strip()
        if not clause or (not split and left > after):
            break
        if attribution38._PIVOT.match(clause) or attribution38._LIVE.fullmatch(clause):
            break
        if not q._ASIDE.fullmatch(clause):
            if any(_REPORT_TAIL.fullmatch(clause, cue.end())
                   for pattern in (_REPORT, _RELAY) for cue in pattern.finditer(clause)):
                return True
            cursor = q._Cursor(clause, 0, len(clause))
            if not _time(cursor) or cursor.at != cursor.end:
                break
        prefix = body[:split]
    return False
