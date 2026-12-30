"""Local frame hypotheses for the opt-in joint predictor.

Keep proposal priors intact. A reading carries the log odds of the entire
binding relative to no bindings, including dependencies between slots.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace
from functools import lru_cache
from math import log
from operator import itemgetter
import re
from typing import NamedTuple

from baselines.s89_b.lattice import ADVERB, KINDS
from s90_lanes.joint.aspect import _DEFER, _SOFTENER
from s90_lanes.joint.scope import _REPORT, report_details
from s90_lanes.predicate.fusion import _INTERJECTION

from .link import _DECORATION, _QUANTITY, _SLOTS, _TRAILING
from .spans import (
    CLOCK, DECORATION, EXIST, MARK, NUMBER, PERIOD, PLACE, THIRD, TIME, TOOL,
    Frame, Proposal, animate, trim,
)
from .subject_type import _DEGREE

LIMIT = 16
_POLAR_END = re.compile(r"(?:一?点儿?|些)?了?(?:吗|没(?:有)?)?[?？]$")
_POLAR_TAIL = re.compile(r"没(?:有)?[呀啊呢]?\s*$")
_PERIOD = re.compile(r"[本这下]个?(?:周|星期|礼拜|月|季度)|(?:年|月|季|周)(?:初|中|底|末)")
_MONTH_DAY = rf"[上这下本]个?月(?:{NUMBER}[号日]|[初中底末])"
_DURATION = re.compile(rf"{NUMBER}个?半?(?:小时|分钟|秒钟?|星期|月|天|周|年)")
_DATE = rf"(?:{TIME.pattern}|{_MONTH_DAY}{PERIOD}?{CLOCK}?)"
_ENDPOINT = rf"(?:{_DATE}|(?:{_PERIOD.pattern}){PERIOD}?{CLOCK}?|{_DURATION.pattern})"
_RANGE_END = rf"(?:\s*(?:到|至|[-~～—])\s*{_ENDPOINT})?(?:左右|前后|[以之]?(?:前(?!往)|后(?!来)|内))?"
_CALENDAR = re.compile(_ENDPOINT + _RANGE_END)
# A single scan keeps 到 inside a range and 在 inside 在线…的方式.
# Leave bare periods (月底再…) to the reply alignment's subject check.
_PREFIX = re.compile(
    rf"(?P<time>{_DATE}{_RANGE_END})(?!的)"
    r"|(?P<method>(?<![所可难])以(?!为)|通过|借助|利用|(?<![信食日])用)"
    r"(?![了过])[^把将被，。！？]{1,24}?的(?:方式|形式|方法|手段|速度)"
    r"|(?P<manner>(?:(?P<unit>[\u4e00-\u9fff])(?P=unit)|小心|认真|仔细|工整|熟练|迅速|飞快|用力|耐心)地)"
    rf"(?=$|{MARK.pattern})"
    rf"|{MARK.pattern}"
)
_OUTAGE = re.compile(r"[停断][水电气网暖]|停[课运业]")
_CONTENT = re.compile(r'\s*(?:[：:]\s*|[“「『"])(?=\S)')
_INCHOATIVE = re.compile(r"(?:变|发)?[黄绿黑白红暗软硬干湿凉酸臭霉蔫枯萎烂松紧瘪涨缩]|枯萎|凋谢|腐烂|融化|褪色")
_ARRIVAL = re.compile(r"[寄送运递发]?到|[到抵送寄运]达")
_CARGO = re.compile(r"(?:件|包裹|货物?|快递|外卖|订单|行李|邮件|信封|文件|材料|餐|饭|茶|咖啡|饮料)$")
_PICKUP_REQUEST = re.compile(
    r"了[，,](?:(?:(?:请|麻烦)[你您]?|[你您])(?:帮忙|帮我)?|帮忙|帮我)(?:去|来)?"
    r"(?:取(?:回[来去]?|走)?|领取|签收)(?:一下)?[吧啊]?[。！!]?"
)
_REMINDER = re.compile(r"(?:请)?(?:记得|记住|务必|一定要|麻烦|劳烦|赶紧)")


def _site(word):
    return PLACE.search(word) or word.endswith(("宿舍", "小区", "社区", "校区", "园区", "公寓", "堂", "房", "房间"))


def _located_subject(text, left, end):
    """Return the site and bearer cuts before an optional iterative 又."""
    if end - left > 48:
        return None
    decoration = DECORATION.match(text[left:end])
    start = left + decoration.end() if decoration else left
    phrase = text[start:end].removesuffix("又")
    site, _, noun = phrase.partition("的")
    if (not noun or not _site(site) or "的" in noun or animate(noun)
            or MARK.search(phrase) or TIME.search(phrase) or re.search(r"[了过着]", phrase)):
        return None
    return start, start + len(site), start + len(phrase)


class Reading(NamedTuple):
    arguments: tuple[Proposal, ...]
    score: float


def condition_question(frame):
    return ((frame.word == "好" or KINDS.get(frame.word) == "feeling")
            and frame.start <= 1 and frame.text[:frame.start] in ("", "还", "又")
            and _POLAR_END.fullmatch(frame.text, frame.end) is not None)


def _report_source(frame):
    """A channel followed by 里 introduces a message, not a speaking actor."""
    if not (frame.start and frame.text[frame.start - 1] == "里" and _CONTENT.match(frame.text, frame.end)):
        return
    cue = _REPORT.match(frame.text, frame.start)
    if not cue or cue.end() != frame.end:
        return
    _, _, source = report_details(frame.dialogue.turns, [frame.predicate])
    if not source or source[2] + 1 != frame.predicate[1]:
        return
    # Preserve the probes for audit. A separate speaker before a locative
    # adjunct ("小林在群里说") has a different span and remains available.
    channel = (frame.turn, source[1], frame.predicate[1])
    for key, item in frame.options.items():
        if item.span == channel and item.frame in ("subject", "subject-alt", "fronted"):
            frame.options[key] = replace(item, frame="report-source", cue=frame.word)


def _argument_right(frame, right):
    """Cut a final polarity question before parsing case and object spans."""
    text = frame.text
    if right >= len(text) or text[right] not in "？?":
        return right
    tail = _POLAR_TAIL.search(text, max(frame.end, right - 8), right)
    if tail and tail.start() > frame.end:
        # V + NP + 了没, or V + 过 + NP + 没有. In the latter position
        # require the full marker so a lexical final 没 can stay in the NP.
        if text[tail.start() - 1] in "了过" or (text[frame.end] in "了过" and tail[0].startswith("没有")):
            return tail.start()
    return right


_CHANGE_STEMS = {"改", "改写", "换", "变", "转", "调整", "设"}
_TARGET_STEMS = {"定", "约", "安排", "改", "推迟", "推延", "延长", "等", "移", "留", "搬"}


def _embedded_marker(frame, patient):
    """A final character can be a case marker or part of a lexical verb."""
    word = frame.word
    if len(word) < 2:
        return None
    stem, cue = word[:-1], word[-1]
    if cue in "在到进入" and (frame.kind == "motion" or patient or stem in _TARGET_STEMS):
        return cue
    if cue == "为" and stem in _CHANGE_STEMS:
        return cue
    if cue == "成" and (stem in {"变", "改", "换", "转"} or patient and stem not in {"完", "达", "造"}):
        return cue
    if cue == "得" and stem not in {"记", "觉", "认", "懂", "获", "取", "值", "舍", "显", "赢"}:
        return cue
    return None


def _composed_suffix(frame, right):
    """Recover the same complement for V + case and V-case predicate cuts."""
    # Only a preceding NP can license a patient frame. A following
    # object (e.g. 收到 + 包裹) must not license its own reinterpretation.
    patient = frame.passive or frame.has("theme")
    cue = _embedded_marker(frame, patient)
    frame.suffix(right)
    text = frame.text
    start = frame.end
    if not cue:
        # Most separate markers already have the right cut. 得 must
        # retain the polarity of its degree phrase, e.g. 擦得不太干净.
        cue = text[start:start + 1]
        if not (cue == "得" or cue == "入" and patient or cue == "为" and frame.word in _CHANGE_STEMS):
            return
        start += 1
    if start < right and text[start] == "了" and cue != "得":
        start += 1
    start, stop = trim(text, start, right, lead=False)
    if not 0 < stop - start <= 48:
        return
    role = "result" if cue in "成为得" or text[start:stop] == "一起" else "location"
    # Use the ordinary postposition analysis, including the subsequent
    # calendar check. Preserve competing probes in the exported pool.
    offsets = frame.dialogue.offsets[frame.turn]
    span = frame.turn, offsets[start], offsets[stop]
    frame.add(role, start, stop, "postposition", .94, cue)
    if (role, span) not in frame.options:
        return
    for key, item in frame.options.items():
        if key == (role, span):
            frame.options[key] = replace(item, frame="postposition", cue=cue)
        elif item.span[1] >= frame.predicate[2]:
            frame.options[key] = replace(item, frame="complement-probe")


def _rank_subject(frame, fronted, right):
    """Use subject evidence for a theme already present at the same cut.

    An adjective, a change of state or a shipment arriving can license
    a non-agentive subject. Keep the actor analysis and use the ordinary
    nominal-head prior before pruning, without adding spans or slots.
    """
    subject = frame.options.get(("actor", fronted.span))
    if (not subject or subject.frame != "subject" or frame.gaps
            or right - frame.end > 5 or not re.fullmatch(r"了?[吗呢吧呀啊]?", frame.text[frame.end:right])):
        return
    noun = subject.surface.rsplit("的", 1)[-1]
    if not noun or animate(noun) or noun in THIRD:
        return
    word = frame.word
    if _ARRIVAL.fullmatch(word):
        # An unfamiliar name is also a possible traveller. Require
        # positive evidence of cargo from the NP or the next clause.
        measure = _QUANTITY.match(noun)
        if (_CARGO.search(noun) or measure and measure.end() < len(noun)
                and measure[0][-1] not in "个位只家" and not animate(noun[measure.end():])):
            cue = "arrival"
        elif not measure and _PICKUP_REQUEST.fullmatch(frame.text, frame.end):
            # An adjacent request to collect an omitted object is evidence
            # for the arriving item. Never look into a later turn.
            cue = "pickup"
        else:
            return
    elif _INCHOATIVE.fullmatch(word) and frame.text.startswith("了", frame.end):
        cue = "change-of-state"
    elif len(word) <= 2 and word not in KINDS and frame.kind == "action":
        end = bisect_left(frame.dialogue.offsets[frame.turn], subject.span[2])
        gap = frame.text[end:frame.start]
        if gap != "好" and not _DEGREE.fullmatch(gap):
            return
        cue = "degree"
    else:
        return
    if any(a is not subject and a.prior > .5 and a.role != "time" and not a.frame.startswith("adjacent-")
           for a in frame.options.values()):
        return
    frame.options["theme", fronted.span] = replace(fronted, prior=subject.prior, frame="nominal-head", cue=cue)


def _rank_vocative(frame, address, left):
    """An isolated addressee can control an immediately following request."""
    text = frame.text
    if (address.role != "actor" or address.surface in THIRD or address.surface in ("我", "我们", "自己")
            or _site(address.surface)
            or not left or text[left - 1] not in "，," or frame.passive
            or text.startswith(("过", "着"), frame.end) or not frame.has("theme")):
        return
    offsets = frame.dialogue.offsets[frame.turn]
    start = bisect_left(offsets, address.span[1])
    if (address.span[2] != offsets[left - 1] or start > 48
            or start and not DECORATION.fullmatch(text, 0, start)):
        return
    marker = _REMINDER.match(text, left, frame.start)
    if not marker:
        return
    if marker.end() == frame.start and text.startswith("了", frame.end):
        return
    # Accept a marked patient between the reminder and the action,
    # never a second overt subject or a fragment of another clause.
    if marker.end() != frame.start and not any(
            a.role == "theme" and a.cue == "把" and a.span[1:] == (offsets[marker.end() + 1], frame.predicate[1])
            for a in frame.options.values()):
        return
    for key, item in frame.options.items():
        if offsets[left] <= item.span[1] and item.span[2] <= offsets[marker.end()]:
            frame.options[key] = replace(item, frame="directive-marker")
    frame.options[address.role, address.span] = replace(address, frame="vocative", cue=marker[0])


def _marked_arguments(frame, bounds):
    """Reopen boundaries fixed by prefix/suffix parsing, before slot search."""
    text = frame.text
    left, right = bounds
    offsets = frame.dialogue.offsets[frame.turn]
    prefix = DECORATION.sub("", text[max(left, frame.start - 80):frame.start])
    _report_source(frame)
    if KINDS.get(frame.word) == "condition":
        cuts = _located_subject(text, left, frame.start)
        if cuts:
            start, marker, end = cuts
            frame.add("location", start, marker, "nominal-head", .94, "的")
            frame.add("theme", marker + 1, end, "nominal-head", .74, "的")
    prohibition = re.fullmatch(r"(?:别|不要|勿)(?:再)?", prefix)
    compound = (len(frame.word) == 2 and frame.kind == "action"
                and re.fullmatch(r"[了过着](?:没(?:有)?|吗|吧|呢)?", text[frame.end:right]))
    purpose = (frame.word in TOOL and text[right:right + 1] in ("？", "?")
               and re.search(r"(?:干嘛|[做干]什么)$", text[frame.end:right]))
    change = False
    for a in list(frame.options.values()):
        if a.frame in ("object", "complement") and _DURATION.fullmatch(a.surface):
            frame.options[a.role, a.span] = replace(a, frame="calendar-alt")
            frame.options["time", a.span] = replace(a, role="time", frame="time")
            continue
        if a.frame != "postposition":
            continue
        if a.role == "result":
            change = True
        elif (a.role == "location" and a.cue in ("在", "到")
              and _CALENDAR.fullmatch(a.surface)):
            # 在/到 can introduce a date. Keep the raw probe, but don't
            # let it occupy a place slot alongside a competing date.
            frame.options[a.role, a.span] = replace(a, frame="calendar-alt")
            frame.options["time", a.span] = replace(a, role="time")
            change = True
    for a in list(frame.options.values()):
        if a.frame == "fronted":
            _rank_subject(frame, a, right)
            continue
        if a.frame == "adjacent-subject":
            _rank_vocative(frame, a, left)
            continue
        if a.frame == "object" and condition_question(frame):
            # The degree and polarity operators are not referential NPs.
            frame.options[a.role, a.span] = replace(a, frame="degree-marker")
            continue
        if a.frame == "object" and re.search(r".的.", a.surface):
            # In V + 过/了 + 没有…的 + N, 没有 modifies the noun. The
            # ordinary leading-adverb trim has removed it along with 过/了.
            start = bisect_left(offsets, a.span[1])
            if re.fullmatch(r"[了过]没有", text[frame.end:start]):
                frame.add("theme", frame.end + 1, bisect_left(offsets, a.span[2]),
                          "nominal-head", a.prior, "没有")
        if a.span[2] == frame.predicate[1]:
            start = bisect_left(offsets, a.span[1])
            cue = text[start-1] if start > left else ""
            if change and cue in ("把", "将") and a.frame == "time":
                # A temporal expression can be the value being replaced.
                frame.add("theme", start, frame.start, "preposition", a.prior, cue)
            elif (change and cue in ("把", "将") and a.role == "theme"
                  and a.frame == "preposition" and ADVERB.fullmatch(a.surface)):
                # 计划 in 把计划改成… is the value being changed.
                frame.options[a.role, a.span] = replace(a, frame="changed-value")
            elif (compound and a.role == "recipient" and a.cue == "给"
                  and a.surface not in THIRD and not animate(a.surface)
                  and not frame.has("theme")):
                # 给 + patient + incorporated verb/object vs. a dative NP
                # ending inside that compound. Keep the recipient alternative.
                frame.add("theme", start, frame.start, "affected", a.prior, cue)
        elif purpose and a.frame == "object" and offsets[frame.end + purpose.start()] < a.span[2]:
            # In 用 + NP + 干嘛 the suffix parser can strand 干 inside
            # the NP. Keep the raw alternative and expose the uncut tool.
            start = bisect_left(offsets, a.span[1])
            frame.add("theme", start, frame.end + purpose.start(), "nominal-head", a.prior, "purpose")
        elif (prohibition and a.frame == "object" and a.span[1] == frame.predicate[2]
              and animate(a.surface)):
            frame.options[a.role, a.span] = replace(a, frame="prohibition", cue=prohibition[0])
        elif a.frame == "object" and PLACE.search(a.surface):
            # A modal prefix can be part of the noun after a transitive verb.
            start = bisect_left(offsets, a.span[1])
            if start > frame.end and text[start - 1] == "会":
                end = bisect_left(offsets, a.span[2])
                frame.add("theme", start - 1, end, "nominal-head", a.prior, "place")
        elif a.frame == "destination" and PLACE.search(a.surface):
            frame.options[a.role, a.span] = replace(a, frame="nominal-head", cue="place")


def _alternatives(frame: Frame, bounds, compose):
    """Reanalyse the NP boundary before deciding its grammatical function."""
    kind = KINDS.get(frame.word)
    offsets = frame.dialogue.offsets[frame.turn]
    if bounds is None:
        frame.generate(0)
    else:
        left, right = bounds
        left = max(left, frame.start - 80)
        delay = _DEFER.search(frame.text, left, frame.start)
        start = delay.end() if delay else left
        if compose:
            frame._bind_prefix(start, list(_PREFIX.finditer(frame.text, start, frame.start)))
        else:
            frame.prefix(start)
        if delay:
            frame.subject_np(left, delay.start())
            frame.add("time", delay.start(), delay.end(), "deferred", .96)
        edge = _argument_right(frame, right) if compose else right
        edge = min(edge, frame.end + 80)
        if compose and edge > frame.end:
            _composed_suffix(frame, edge)
        else:
            frame.suffix(edge)
        frame.adjacent(left, right)
    for item in list(frame.options.values()):
        if item.frame not in ("subject", "object", "preposition"):
            continue
        word = item.surface
        start = bisect_left(offsets, item.span[1])
        left = _DECORATION.match(word) if item.frame == "object" else None
        if (left and left[0] in ("点", "一点") and start > frame.end
                and frame.text[start - 1] == "了" and frame.kind == "action"):
            # A small quantity after perfective 了 belongs to the patient.
            left = None
        right = _TRAILING.search(word) if item.frame == "subject" else None
        lo, hi = left.end() if left else 0, right.start() if right else len(word)
        if lo >= hi:
            continue
        head = word[lo:hi]
        role = item.role
        if item.frame == "subject":
            if compose and _OUTAGE.fullmatch(frame.word) and _site(head):
                role = "location"
            elif EXIST.fullmatch(frame.word) and PLACE.search(head):
                role = "location"
                if len(head) > 1 and head[-1] in "里内外":
                    hi -= 1
            elif kind in ("feeling", "mental"):
                role = "experiencer"
            elif (kind == "condition" and not animate(head)
                  or len(frame.word) == 3 and frame.word[1] == frame.word[2]):
                role = "theme"
        if role != item.role or (lo, hi) != (0, len(word)):
            frame.add(role, start + lo, start + hi, "nominal-head", item.prior, item.cue)


def _weight(item):
    score = log(item.prior / (1 - item.prior))
    if (item.frame in ("topic-clause", "degree-marker", "directive-marker", "calendar-alt",
                       "report-source", "complement-probe")
            or _INTERJECTION.fullmatch(item.surface)
            or _SOFTENER.fullmatch(item.surface)):
        return None
    if item.frame == "affected":
        score += 1
    elif item.frame == "nominal-head":
        if ADVERB.fullmatch(item.surface):
            return None
        score += 1
    elif item.frame.startswith("adjacent-") and item.frame != "adjacent-clause":
        # A previous clause is a potential source, never local positive evidence.
        return None
    elif item.frame in ("subject", "object", "topic", "preposition"):
        word = item.surface
        if ADVERB.fullmatch(word) or _DECORATION.fullmatch(word):
            return None
        if (item.frame == "subject" and _TRAILING.search(word)
                or item.frame == "object" and _DECORATION.match(word)):
            score -= 1
        if "了" in word or word.startswith("的"):
            score -= 2
    if item.surface in THIRD:
        score = min(score, .25)
    return score


@lru_cache(maxsize=1 << len(_SLOTS))
def _coupling(mask):
    """A patient licenses a result or a second object in a dative frame."""
    theme = mask & _SLOTS["theme"]
    score = 0.
    if mask & _SLOTS["result"]:
        score += 1 if theme else -1
    if theme and mask & _SLOTS["recipient"]:
        score += 1
    if theme and mask & _SLOTS["location"]:
        score += .5
    return score


def local_readings(frame: Frame, bounds=None, *, compose=False) -> list[Reading]:
    """Bounded alternatives per head, including the empty role assignment.

    Group by grammatical slot, so actor and experiencer share one choice.
    Delay pruning within each group until every alternative has been tried.
    """
    if compose and bounds is not None:
        # Restrict only this head's prefix. Splitting the clause itself
        # would create a second, independently competing speech event.
        left, right = bounds
        for cue in _REPORT.finditer(frame.text, max(left, frame.start - 80), min(right, frame.start + 8)):
            if cue.end() > frame.start:
                break
            left = cue.end()
        bounds = left, right
    _alternatives(frame, bounds, compose)
    if compose and bounds is not None:
        _marked_arguments(frame, bounds)
    return assignments(frame.options.values())


def assignments(options):
    """Search a role lattice after applying the proposed constituent cuts."""
    groups = {}
    for item in options:
        weight = _weight(item)
        if weight is not None:
            groups.setdefault(_SLOTS[item.role], []).append((item, weight))
    paths = [(0., 0, ())]
    score_key = itemgetter(0)
    for bit, choices in groups.items():
        expanded = paths.copy()
        for score, mask, chosen in paths:
            combined = mask | bit
            delta = _coupling(combined) - _coupling(mask)
            for item, value in choices:
                turn, lo, hi = item.span
                for a in chosen:
                    if a.span[0] == turn and a.span[1] < hi and lo < a.span[2]:
                        break
                else:
                    expanded.append((score + value + delta, combined, chosen + (item,)))
                    # A partial expansion outside this slot's top K can
                    # never re-enter as more choices arrive. Stable ties
                    # keep the original order, including the skip path.
                    if len(expanded) == 2 * LIMIT:
                        expanded.sort(key=score_key, reverse=True)
                        del expanded[LIMIT:]
        expanded.sort(key=score_key, reverse=True)
        paths = expanded[:LIMIT]
        if len(paths) == LIMIT and all(mask for _, mask, _ in paths):
            paths[-1] = (0., 0, ())
    return [Reading(items, score) for score, _, items in paths]
