"""Resolve grammatical boundaries inside the engine's ranked predicate pool."""
from __future__ import annotations

from collections import defaultdict
import re

from s90_integrated.schema import utf16_offsets
from s90_lanes.argument.spans import INTRANSITIVE, PERSON, PLACE, animate
from s90_lanes.predicate.features import VERB_SEEDS
from s90_lanes.research.spans import BOUNDARY, COMPLEMENTS

from .history import _CONTAINER, _PLACE_ACTION

_ALT = "fusion:alternative"
_FINAL = re.compile(r"(?:了|过|着|一下|一点|点|些|的|没|吗|呢|呀|吧|呗|啊)*")
_AUX = re.compile(r"(?:想要?|打算|(?<!在)准备|不让|允许|愿意|可以|需要|请)$")
_PURPOSE = re.compile(r"(?:参赛|比赛|参观|访问|巡演|演出|表演|排练|聚餐|聚会|旅行|旅游|上课|讲课|学习|培训|面试|报到|帮忙)")
_RESULT = re.compile(r"(?:[洗擦吹晒烘晾弄抹扫][干净]|[修装洗煮炒烧写读做看搬收][好完]|[看听][清懂]|"
                     r"[拧拆推拉打][开紧松]|[打弄摔][坏碎湿破掉]|[煮炒烧]熟|[吃喝用]光)")
_SERVICE = re.compile(r"(?:[除清扫][尘污垢霜雪冰灰虫草]|[加换][水油气胎]|充电|打蜡|消毒|杀菌|上漆|贴膜)")
_CHANGE = re.compile(r"掉|坏|破|碎|裂|断|湿|丢|塌|倒|熄灭|破损|脱落")
_LATER = re.compile(r"(?:晚一?点儿?|稍后|待会儿?|一会儿?|月底|周末|下周)再$")
_PROPERTY = re.compile(r"(.)(.)\2")
_LOCATION = re.compile(r"(?:里[面边]?|上面?|内)(?:怎么|为何|为什么)?(?:还|会|又|竟然)?$")
_HEAD = re.compile(r"[\u3400-\u9fff]{1,8}")
_TRANSITIVE = frozenset("买卖借租读种摘喝吃洗送换取")


def _clause(text, pool, placement_reply):
    """Use only existing edges. Protected complements remain in the audit pool."""
    active = {edge for edge, row in pool.items() if _ALT not in row["evidence"]}
    chosen, protected = {}, []

    def prefer(edge, reason):
        chosen[edge] = reason

    def cover(left, right, reason):
        protected.append((left, right, reason))

    for edge in pool:
        a, b = edge
        word, left, right = text[a:b], text[:a], text[b:]
        final = _FINAL.fullmatch(right)
        if word == "有" and _LOCATION.search(left) and _HEAD.fullmatch(right):
            prefer(edge, "existential")
            cover(0, a, "location")
            cover(b, len(text), "nominal")
        elif word == "没有" and final and (report := re.search(r"(?:说|回答|表示|告诉我)$", left)):
            prefer(edge, "reported-denial")
            cover(report.start(), a, "report")
        elif word == "想" and PERSON.fullmatch(right.rstrip("了啊吗")):
            prefer(edge, "mental")
            cover(b, len(text), "person")
        elif (word in _TRANSITIVE and _AUX.search(left) and len(right) == 1 and not final
              and right not in COMPLEMENTS and word + right not in VERB_SEEDS and not _RESULT.fullmatch(word + right)):
            prefer(edge, "transitive")
        elif word == "不是" and not left and PLACE.search(right.rstrip("吗呢呀")) and right.endswith(("吗", "呢")):
            prefer(edge, "location-question")
            cover(b, len(text), "location")
        elif final and _PROPERTY.fullmatch(word) and left.endswith(("怎么", "很", "真", "特别")):
            prefer(edge, "reduplication")
        elif final and _RESULT.fullmatch(word):
            prefer(edge, "resultative")
        elif final and left.endswith(("来", "去")) and (_PURPOSE.fullmatch(word) or INTRANSITIVE.fullmatch(word)):
            prefer(edge, "purpose")
            cover(a - 1, a, "direction")
        elif final and _SERVICE.fullmatch(word) and re.search(r"[给为替把][\u3400-\u9fff]{1,8}$", left):
            prefer(edge, "service")
        elif final and len(word) == 1 and right.startswith(("点", "些")) and right.endswith(("吗", "没", "呢")):
            prefer(edge, "degree-question")
        elif left.endswith(("别", "不要")) and PERSON.fullmatch(right.rstrip("了啊吧")) and len(word) <= 2:
            prefer(edge, "prohibition")
        elif final and len(word) == 1 and _LATER.search(left):
            prefer(edge, "deferred")
        elif placement_reply and _PLACE_ACTION.fullmatch(word) and right == "的" and animate(left):
            prefer(edge, "placement")
        elif word in {"打车", "租车", "乘车", "坐车", "开车", "骑车"} and right.startswith(("花", "要花", "用了", "耗时")):
            prefer(edge, "activity")
        elif (edge in active and final and _CHANGE.fullmatch(word)
              and re.fullmatch(r"(?:如果|要是|假如)[\u3400-\u9fff]{2,6}", left)):
            cover(0, a, "subject")
        if edge in active and word in {"去", "来", "到", "回"}:
            if word == "来" and left.endswith(("后", "原", "本", "近", "向", "从")):
                cover(a, b, "adverb")
                continue
            place = right.rstrip("了过吗呢呀吧")
            if PLACE.search(place) and _HEAD.fullmatch(place):
                cover(b, b + len(place), "destination")

    # Resolve operators against a following head, never against a free-standing
    # preposition or an unselected fragment from an unrelated clause.
    for a, b in active | chosen.keys():
        left = text[:a]
        if modal := _AUX.search(left):
            cover(modal.start(), a, "auxiliary")
        if later := _LATER.search(left):
            cover(later.start(), a, "time")
        if cause := re.search(r"(?:因为|由于)([\u3400-\u9fff]{1,6})(?:没能|没有|没|不|才)$", left):
            cover(*cause.span(1), "cause")
        if prep := re.search(r"[给拿用替帮]((?![了过着])[\u3400-\u9fff]{1,8})$", left):
            if (PERSON.fullmatch(prep[1]) or prep[1] == "它" or (a, b) in chosen
                    or (prep.start() == 0 and _FINAL.fullmatch(text[b:]))):
                cover(prep.start(), a, "preposition")

    for (a, b), row in pool.items():
        reason = chosen.get((a, b))
        if not reason:
            reason = next((label for l, r, label in protected if l <= a and b <= r), None)
            if not reason and any(l < b and a < r for l, r in chosen):
                reason = "component"
            if not reason or (a, b) not in active:
                continue
        evidence = [tag for tag in row["evidence"] if tag != _ALT]
        tag = "syntax:" + reason
        if tag not in evidence:
            evidence.append(tag)
        if (a, b) in chosen:
            score = max(.75, row["score"])
        else:
            score = min(.45, row["score"])
            evidence.append(_ALT)
        row.update(score=score, evidence=evidence)


def _refine_boundaries(turns, candidates):
    groups = defaultdict(list)
    output = [dict(row, span=list(row["span"]), evidence=list(row["evidence"])) for row in candidates]
    for row in output:
        groups[row["span"][0]].append(row)
    for turn, group in groups.items():
        text = turns[turn]["text"]
        offsets = utf16_offsets(text)
        placement_reply = (turn > 0 and turns[turn - 1]["speaker"] != turns[turn]["speaker"]
                           and _CONTAINER.fullmatch(turns[turn - 1]["text"]))
        for run in BOUNDARY.finditer(text):
            # Keep clause work bounded even on long unpunctuated messages.
            if len(run[0]) > 64:
                continue
            positions = {offsets[i]: i - run.start() for i in range(run.start(), run.end() + 1)}
            pool = {}
            for row in group:
                _, start, end = row["span"]
                if start in positions and end in positions:
                    pool[positions[start], positions[end]] = row
            if pool:
                _clause(run[0], pool, placement_reply)
    return output
