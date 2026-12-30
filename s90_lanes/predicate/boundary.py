"""Experimental predicate lattice built from left and right contexts.

Coordinates stay in code points until Cue.span exports UTF-16. No training
rows or future turns are needed. Dialogue evidence is confined to one
antecedent and an optional question from the immediately preceding turn.
"""
import re
from heapq import nsmallest

from baselines.s89_b import lattice, scope
from s90_integrated.schema import utf16_offsets
from s90_lanes.argument.spans import CLASSIFIER, NUMBER, PERSON, POST, RESULTATIVE
from s90_lanes.research.decoding import CASES, CLAUSE_PREDICATES, MARKER
from s90_lanes.research.spans import BOUNDARY

from .features import BA_MARKERS, COMPLEMENT_SUFFIXES
from .fusion import _AUX, _LEXICON, _non_predicate


_CONTEXT = re.compile("|".join((
    scope.CONDITION.pattern, scope.NEGATION.pattern, lattice.CONTROL.pattern,
    r"怎么|为什么|一下|一遍|一点|[了过着的得吗呢吧呗呀啊嗯哦啦请把被将和与]",
)))
_LIMIT = 40
_STRUCTURAL = frozenset(("potential", "direction", "direction_gap", "negative", "reduplication", "seed", "repeat",
                         "bound_result", "result_head", "light_verb", "instrument",
                         "separable", "aspect_span", "copula", "degree", "clause", "modal_reply", "reply_only"))
_ANCHORED = _STRUCTURAL | {"lex", "echo", "result", "experiential", "goal"}
_SEEDS = frozenset(w for w in _LEXICON if len(w) > 1 and w not in lattice.KINDS and not w.endswith("过"))
_SEED_MAX = max(lattice.LEXICAL_MAX, max(map(len, _LEXICON)))
_DIRECTION = re.compile(r"[上下进出回过起][来去]")
_RESULT = re.compile(lattice.RESULT.pattern + "|[" + "".join(sorted(RESULTATIVE)) + "住断]")
# A result can also be an independent condition. Bind it only to compatible
# heads at a right boundary, never to an arbitrary preceding noun (衣服干了).
_BOUND_RESULT = re.compile(
    r"[吹晾晒烘擦拧甩抹沥吸挤]干|[淋打弄浸沾喷溅]湿|[打砸摔敲撞碾压震][碎破裂]|"
    r"[拉推吹撕剪掰拆]开|变[凉冷热暖亮暗]"
)
# Only verb-object activities license an intervening aspect particle.
# The motion class also contains inseparable verbs such as 离开 and 到达.
_SEPARABLE = frozenset("""
    出门 起床 摔跤 跑步 散步 游泳 爬山 上班 下班 加班 出差 出院 住院 看病 打针
    请假 睡觉 入职 离职 辞职 毕业 结婚 分手 搬家 逛街 回国 出国 上学 放学 上课
    下课 开会 值班 排队 见面 聊天 打电话 回信 道歉 吵架 发火 叹气 唱歌 跳舞
    看书 看电视 听歌 吃饭 做饭 喝水 洗澡 洗衣服 浇水 获奖 帮忙
""".split())
_ACTIVITY_END = re.compile(r"[了吗呢吧呀啊啦再就才又也]|然后|以后|之后")
_ACTIVITY_HEADS = frozenset(word[0] for word in _SEPARABLE)
_ACTIVITY_UNITS = {
    "出门": "趟", "跑步": "圈", "爬山": "座", "上课": "节堂", "请假": "天",
    "开会": "场", "打电话": "通", "回信": "封", "叹气": "口", "唱歌": "首",
    "跳舞": "支", "看书": "本", "听歌": "首", "吃饭": "顿", "做饭": "顿",
    "喝水": "杯口", "洗衣服": "件",
}
_UNITS = "".join(sorted(set("个次回" + "".join(_ACTIVITY_UNITS.values()))))
_ACTIVITY_MEASURE = re.compile(r"一?会儿?|[一二两三四五六七八九十几半]{0,2}" + rf"([{_UNITS}])|一")
_CHANGE = ("小了", "老了")  # adjective + 了, not a two-character nickname
_CLAUSE_HEAD = re.compile("|".join(sorted(CLAUSE_PREDICATES, key=lambda w: (-len(w), w))))
_PRE_VERB = re.compile("|".join((lattice.TIME.pattern, scope.NEGATION.pattern,
                                lattice.CONTROL.pattern, MARKER.pattern, scope.POSSIBLE.pattern)))
_TEMPORAL_MODIFIER = re.compile(r"后来|(?<![昨今明])晚点|早点儿?|以后")
_TEMPORAL_CONDITION = frozenset(("晚点",))
_POLITE_ACKNOWLEDGEMENT = re.compile(r"麻烦(?=[你您]了(?:$|[。！？!?，,；;]))")
_OPEN_DEGREE = re.compile(r"(?<![得了])(?:比较|非常|特别|[很太更最挺真蛮])([\u3400-\u9fff])"
                          r"(?=了?[吗呢吧呀啊啦]?(?:$|[。！？!?，,；;]))")
_OPEN_COPULA = re.compile(r"(?<=[\u3400-\u9fff])(?<![不没未别但可若要于还也就只总凡真算都或而是])"
                          r"是(?![不是否的吗呢吧呀啊啦了])(?=[\u3400-\u9fff])")
_REPLY_PREFIX = r"[\s\U0001f000-\U0001faff\ufe0f]*(?:[嗯哦][，,]\s*)?"
_SUBJECT = rf"(?:{lattice.TIME.pattern})?(?!谁)(?:{lattice.HUMAN.pattern})"
_DECLARATION = re.compile(_REPLY_PREFIX + _SUBJECT)
_ECHO_REPLY = re.compile(
    _REPLY_PREFIX + rf"(?:{_SUBJECT})?"
    rf"(?:{lattice.TIME.pattern})?(?:[跟和]你们?(?=一样))?"
    r"(?P<reply>也是这样|同样如此|也一样|也如此|也是|一样|也[会要]?)"
    r"[啊呀哦呢啦]?\s*(?=$|[。！!.])"
)
_MODAL_REPLY = re.compile(_REPLY_PREFIX + r"(?:[我他她]们?)?"
                          r"(?P<reply>也?(?P<modal>可以|愿意|[能会想要行]))[啊呀呢吧啦]?[。！!\s]*")
_NEGATIVE_REPLY = re.compile(_REPLY_PREFIX + r"(?:[我他她]们?)?(?P<reply>也?还?没有?)[啊呀呢啦]?[。！!.\s]*")
_ASPECT_QUESTION = re.compile(r"[^。！？!?，,；;\n]*([了过])(?:[\u3400-\u9fff]{0,6}吗|没有?)[？?]*")
_WH_QUESTION = re.compile(r"谁|什么|几|哪|怎么|多少|何时")
_QUESTION_WINDOW = 64
_QUESTION_TAIL = re.compile(r"(?:^|[。！？!?；;\n])([^。！？!?；;\n]+)(?:[？?]+|(?<=吗))$")
_MODAL_QUESTION = re.compile(r"(?:(?:你们?|您|咱们)(?:还|也|都|再)?)?"
                             r"(可不可以|可以|愿意|能(?![量源力])|会(?![议员])|想(?!法)|要(?![是点求])|行(?=不行))")
_MEASURED = re.compile(rf"了(?:[你我他她]们?)?(?:{CLASSIFIER.pattern}|{NUMBER}[箱桶筐斤颗捆])|了多少钱")
_POLAR = re.compile(r"了(?:没有?|吗)(?=$|[？?！!。])")
_MARKED_OBJECT = re.compile(r"[把将给]([\u3400-\u9fff]{1,5})$")
_SITE = re.compile(r"([去往到给把将])([\u3400-\u9fff]{1,2}[厅室库柜馆店院厂楼站])")
_SITE_END = re.compile(r"了?[吗呢吧呀啊啦]?(?:$|[。！？!?，,；;])")
_LIGHT_VERB = re.compile(r"打[车球卡工拳猎盹]|帮忙")
_MILD_DEGREE = re.compile(r"(?<!没)有点儿?(?=[酸甜苦辣咸淡硬软腻冷热凉累困饿疼烦忙贵远慢快大小难重轻]"
                          r"了?[吗呢吧呀啊啦]?(?:$|[。！？!?，,；;]))")
_INSTRUMENT = re.compile(
    r"[拿用](?P<tool>[\u3400-\u9fff]{1,5}?)(?:"
    r"(?P<short>[补修剪切擦洗刷敲拧缝缠粘贴钉撬拌量磨锉])(?=一下)|"
    rf"[把将](?P<object>[\u3400-\u9fff]{{1,5}}?)(?P<result>{_BOUND_RESULT.pattern}))"
)


def _regions(text, protected):
    """Never bridge punctuation, non-Han text, names or time expressions."""
    for run in BOUNDARY.finditer(text):
        start = run.start()
        for index in range(start, run.end()):
            if index in protected:
                if start < index:
                    yield start, index
                start = index + 1
        if start < run.end():
            yield start, run.end()


def _chunks(text, lower, upper):
    """Pair adjacent context boundaries without consuming either neighbour."""
    start = lower
    for match in _CONTEXT.finditer(text, lower, upper):
        if start < match.start():
            yield start, match.start()
        start = match.end()
    if start < upper:
        yield start, upper


def _overlaps_verb(text, end):
    """The final character can start a verb, as in 一|起床 or 教|练习."""
    return any(text[end - 1:stop] in lattice.KINDS
               for stop in range(end + 1, min(len(text) + 1, end + lattice.LEXICAL_MAX)))


def _modifier_boundaries(text, protected):
    """Keep a medial modifier intact and open a new chunk for its complement."""
    starts, ends = set(), {}
    for match in MARKER.finditer(text):
        end = match.end()
        if (len(match[0]) < 2 or _CONTEXT.fullmatch(match[0])
                or end == len(text) or not BOUNDARY.fullmatch(text[end])
                or text[end] in "了过着吗呢吧呀啊的" or _overlaps_verb(text, end)
                or not protected.isdisjoint(range(*match.span()))):
            continue
        protected.update(range(*match.span()))
        starts.add(match.start())
        ends[end] = match[0]
    return starts, ends


def _protect_temporal_and_request_modifiers(text, protected):
    """Fence temporal adverbs and imperative politeness without hiding predicates."""
    for match in _TEMPORAL_MODIFIER.finditer(text):
        if match[0] == "晚点" and (
                match.end() == len(text) or text[match.end()] in "了过着。！？!?，,"
        ):
            # In 航班晚点了, 晚点 is the predicative condition. A following
            # control adverb such as 再/就 makes the same surface temporal.
            continue
        protected.update(range(*match.span()))
    for match in re.finditer("麻烦", text):
        end = match.end()
        if end >= len(text) or text[end] not in "你您":
            continue
        # 麻烦您了 is a predicative acknowledgement. Other human-directed
        # continuations are requests, so keep the politeness marker atomic.
        tail = text[end + 1:]
        if re.match(r"了(?:$|[。！？!?，,；;])", tail):
            continue
        protected.update(range(*match.span()))


def _ground_phrases(text, protected, mark):
    """Fence a non-predicative reading only with local syntactic support."""
    for match in _MILD_DEGREE.finditer(text):
        if protected.isdisjoint(range(*match.span())):
            protected.update(range(*match.span()))

    for match in _LIGHT_VERB.finditer(text):
        start, end = match.span()
        if not protected.isdisjoint(range(start, end)):
            continue
        # 打车票 and 打卡片 still allow a literal 打. Look for a real
        # right edge, a following motion, or a measured second predication.
        following = {lattice.KINDS.get(text[end:stop])
                     for stop in range(end + 1, min(len(text), end + lattice.LEXICAL_MAX) + 1)
                     if protected.isdisjoint(range(end, stop))}
        measured = (end not in protected and BOUNDARY.match(text, end, end + 1)
                    and _MEASURED.match(text, end + 1))
        if match[0] == "帮忙" and following.intersection(("motion", "action")):
            protected.update(range(start, end))
        elif (end == len(text) or lattice.BOUND.match(text, end) or _ACTIVITY_END.match(text, end)
              or "motion" in following or measured):
            protected.update(range(start, end))
            mark(start, end, "light_verb")

    for match in _INSTRUMENT.finditer(text):
        start = match.start()
        if (not protected.isdisjoint(range(*match.span())) or _overlaps_verb(text, start + 1)
                or (start and start - 1 not in protected and BOUNDARY.fullmatch(text[start - 1])
                    and text[start - 1] not in "请先再就才刚又")):
            continue
        # An aspect-marked 拿了 or a separate clause describes taking
        # something. Only a short unbroken instrument can license the cut.
        if (_RESULT.match(match["tool"]) or match["tool"].startswith(("来", "去"))
                or _CONTEXT.search(match["tool"])
                or (match["object"] and _CONTEXT.search(match["object"]))):
            continue
        if match["short"]:
            # A short-form match may be the tail of 修补一下. Don't
            # absorb the first half of that verb into the instrument.
            if _overlaps_verb(text, match.start("short")):
                continue
            protected.update(range(start, match.start("short")))
            mark(*match.span("short"), "instrument")
        elif (match.end() == len(text) or lattice.BOUND.match(text, match.end())
              or _ACTIVITY_END.match(text, match.end())):
            protected.update(range(start, match.start("result")))


def _mark_open_frames(text, protected, mark):
    """Admit bounded open predicates with degree or copular frame evidence."""
    for match in _OPEN_DEGREE.finditer(text):
        tail = match[1]
        if tail in lattice.KINDS or tail in lattice.STOP or lattice.ADVERB.fullmatch(tail):
            continue
        # 多 and 少 are predicates after a degree word, but are normally
        # filtered as parts of quantities. Keep the shorter reading if any.
        if tail not in "多少" and _non_predicate(tail):
            continue
        if protected.isdisjoint(range(*match.span())):
            mark(*match.span(), "degree")
    # Require both sides of the copula. Either can be a protected name.
    for match in _OPEN_COPULA.finditer(text):
        if match.start() not in protected:
            mark(*match.span(), "copula")


def _available(previous):
    return (previous and previous.get("factuality", "asserted") in ("asserted", "possible")
            and not any(previous.get(k) for k in ("stale", "negated", "quoted", "hypothetical")))


def _unselected_anchor(utterance, cues, start):
    """One supported predicate immediately after a subject, never a guessed cut."""
    text = utterance.text
    if len(text) - start > _QUESTION_WINDOW or lattice.BOUND.search(text[start:].rstrip("。！.! ")):
        return None
    subject = _DECLARATION.match(text, start)
    if not subject or scope.SWITCH.search(text, start) or scope.CORRECT.search(text, start):
        return None
    heads = [c for c in cues if c.start >= start and {"lex", "seed", "degree"}.intersection(c.signals)]
    if len(heads) != 1:
        return None
    cue = heads[0]
    if cue.start != subject.end() or len(cue.word) < 2 or "modal_reply" in cue.signals:
        return None
    flags, _ = scope.scope(text, cue)
    return dict(predicate=cue.span(utterance.turn, utterance.offsets), kind=cue.kind,
                proposal_only=True, **flags)


def _negative_reply(text, previous, question):
    """A bare denial answers an aspect question. 也没 needs a negative antecedent."""
    if not previous or any(previous.get(k) for k in ("quoted", "hypothetical", "stale", "proposal_only")):
        return None
    match = _NEGATIVE_REPLY.fullmatch(text)
    if not match:
        return None
    if match["reply"].startswith("也"):
        if not previous.get("negated") or (question and question.endswith(("?", "？", "吗", "么"))):
            return None
    else:
        if (previous.get("factuality") != "unknown" or not question or len(question) > _QUESTION_WINDOW
                or _WH_QUESTION.search(question) or scope.SWITCH.search(question) or scope.REPORT.search(question)):
            return None
        asked = _ASPECT_QUESTION.fullmatch(question)
        source = previous.get("predicate")
        # An aspect on an earlier verb cannot license a denial of the last
        # one, as in 寄了信会旅行吗. Include a labelled final 过 in the span.
        if not asked or not source or utf16_offsets(question)[asked.end(1)] < source[2]:
            return None
    # The negator is *inside* this span. B checks the prefix for negation,
    # so an inherited frame here would incorrectly affirm the action.
    return match.span("reply"), "negative_reply"


def _echo_reply(text, previous):
    """Distinguish a real antecedent from a tentative source of evidence."""
    if not _available(previous):
        return None
    match = _ECHO_REPLY.match(text)
    if not match:
        return None
    inherit = (previous.get("factuality", "asserted") == "asserted"
               and not previous.get("proposal_only") and not previous.get("unresolved"))
    return match.span("reply"), "echo" if inherit else "reply_only"


def _asked_modal(question):
    """Return the modal in the final direct question at its original position."""
    # Keep the attribution prefix of the last sentence. A reported question
    # such as 他问，你能修吗？ cannot license a direct speaker reply.
    tail = _QUESTION_TAIL.search(question, max(0, len(question) - _QUESTION_WINDOW))
    if not tail or scope.SWITCH.search(tail[1]):
        return None
    clauses = re.split(r"[，,]", tail[1])
    if any(scope.REPORT.search(part) or part.endswith("问") for part in clauses[:-1]):
        return None
    start = tail.end(1) - len(clauses[-1].lstrip())
    return _MODAL_QUESTION.match(question, start, tail.end(1))


def _modal_reply(text, previous, question):
    """Keep a visible modal without asserting the antecedent's action."""
    reply = _MODAL_REPLY.fullmatch(text)
    if not reply:
        return None
    if reply["reply"].startswith("也"):
        if not _available(previous) or reply["modal"] in ("会", "要"):
            return None
        return reply.span("reply")
    asked = _asked_modal(question) if question else None
    if not asked:
        return None
    modal = asked[1]
    if modal == reply["modal"] or {modal, reply["modal"]} <= {"能", "可以", "可不可以", "行"}:
        return reply.span("reply")
    return None


def _activity_span(text, start, upper):
    """Match a verb-object pair across one aspect and/or a short measure."""
    head = text[start]
    if head not in _ACTIVITY_HEADS or start + 2 >= upper:
        return None
    pos = start + 1
    if text[pos] in "了过":
        pos += 1
    measure = _ACTIVITY_MEASURE.match(text, pos, upper)
    # Try the plain aspect first. In 开了会 the 会 is the object itself.
    tails = [pos] if pos > start + 1 else []
    if measure:
        tails.append(measure.end())
    for tail in tails:
        for end in range(tail + 1, min(upper, tail + lattice.LEXICAL_MAX - 1) + 1):
            activity = head + text[tail:end]
            if activity not in _SEPARABLE or (end < upper and not _ACTIVITY_END.match(text, end, upper)):
                continue
            if tail != pos and measure[1] and measure[1] not in "个次回" + _ACTIVITY_UNITS.get(activity, ""):
                continue
            return end
    return None


def _direction_gap(text, left, right, upper, pool):
    """Allow V了出来 etc., excluding pre-nominal phrases like 过去的照片."""
    direction = _DIRECTION.match(text, right + 1, upper)
    if not direction or (direction.end() < upper and not _ACTIVITY_END.match(text, direction.end(), upper)):
        return None
    stem = _stem_start(pool, left, right, right - 1)
    word = text[stem:right]
    if (word in _LEXICON or lattice.KINDS.get(word) in ("motion", "action")
            or _can_extend_aspect(text, left, right, upper)):
        return stem, direction.end()
    return None


def _repeated_verb(text, start, upper):
    if start + 2 >= upper or text[start + 1] not in "一了" or text[start] != text[start + 2]:
        return False
    stem = text[start]
    if stem in _LEXICON or lattice.KINDS.get(stem) in ("action", "motion"):
        return True
    # An imperative left edge also licenses an unfamiliar verb (请锉一锉).
    return (start > 0 and text[start - 1] in "请先再你" and stem not in lattice.STOP
            and not _non_predicate(stem))


def _can_extend_aspect(text, start, end, upper):
    """Keep a second reading for an isolated, weakly known stem before 了."""
    if end - start != 1:
        return False
    stem = text[start]
    if (stem in _LEXICON or stem in lattice.STOP or stem + "了" in _CHANGE or _non_predicate(stem)
            or lattice.KINDS.get(stem, "action") != "action"):
        return False
    after = end + 1
    if after == upper:
        return after == len(text) or bool(lattice.BOUND.match(text, after))
    # A lone tail or a measured object already has a more specific reading.
    if (after + 1 >= upper or text[after] in "个几" or re.match(NUMBER, text[after])
            or _MEASURED.match(text, end, upper) or _POLAR.match(text, end)):
        return False
    return not any(stem + text[after:stop] in _SEPARABLE
                   for stop in range(after + 1, min(upper, after + lattice.LEXICAL_MAX - 1) + 1))


def _prefix_sizes(text, left, right, marker):
    if not marker:
        return (1, 2)
    if marker in CASES:
        return ()  # 因为/由于 introduces a cause argument
    # Don't split a two-character chunk or isolate a character immediately
    # before a lexical tail. Independently observed single verbs remain.
    if right - left <= 2 or text[left + 1] in lattice.KINDS:
        return (2,)
    return (1, 2)


def _clause_edges(text, protected):
    """Locate a subordinate subject before report markers become fences."""
    for head in _CLAUSE_HEAD.finditer(text):
        if (len(head[0]) == 1 or head[0] in lattice.KINDS or head[0] in _LEXICON
                or not protected.isdisjoint(range(*head.span()))):
            continue
        run = BOUNDARY.match(text, head.end(), head.end() + 12)
        if not run:
            continue
        switch = scope.SWITCH.search(text, *run.span())
        stop = switch.start() if switch else run.end()
        subject = lattice.HUMAN.match(text, head.end(), stop)
        if subject:
            starts = (subject.end(),)
        else:
            # A classifier needs a following noun. Do not interpret a
            # destination after 想到 as an embedded subject.
            phrase = CLASSIFIER.match(text, head.end(), stop)
            if not phrase or head[0].endswith("到") or text.startswith("的", phrase.end()):
                continue
            starts = range(phrase.end() + 1, min(phrase.end() + 4, stop))
        for start in starts:
            pos = start
            while modifier := _PRE_VERB.match(text, pos, stop):
                pos = modifier.end()
            # A lone initial like 学 in 他们学校 is weak evidence after 到.
            width = 2 if pos == start and head[0].endswith("到") else 1
            yield head.span(), pos, width, stop


def _protect_sites(text, protected):
    """Keep a place noun whole between its case marker and a verified edge."""
    for match in _SITE.finditer(text):
        end = match.end()
        site = match[2]
        if (not protected.isdisjoint(range(*match.span())) or _CONTEXT.search(site)
                or _overlaps_verb(text, match.start(2))
                or any(lattice.KINDS.get(site[:i]) in ("motion", "action")
                       for i in range(1, len(site) + 1))):
            # Preserve 到达 in 到达车站, 买 in 去买冰柜, and 去住院.
            continue
        if match[1] in "给把将":
            # A marked object requires a separate two-character predicate
            # and polar ending, as in 给冷藏柜除霜了没.
            if (not _POLAR.match(text, end + 2) or not BOUNDARY.fullmatch(text, end, end + 2)
                    or _CONTEXT.search(text, end, end + 2)
                    or not protected.isdisjoint(range(end, end + 2))):
                continue
        elif not _SITE_END.match(text, end):
            continue
        protected.update(range(*match.span(2)))


def _argument_boundaries(text, protected, argument_ends):
    for match in PERSON.finditer(text):
        # PERSON may include an optional surname. Do not swallow 找 in
        # 找教练 or split a second known word such as 练习 in 教练习生.
        end = match.end()
        if len(match[0]) < 2 or match[0] in _CHANGE or not PERSON.fullmatch(text, end - 2, end):
            continue
        if _overlaps_verb(text, end):
            continue
        protected.update((end - 2, end - 1))
        argument_ends.add(end)

    _protect_sites(text, protected)

    # In V点N the amount belongs to the object. Keep independent 点,
    # including after auxiliaries, before 了 and across punctuation.
    for match in re.finditer("点", text):
        pos = match.start()
        if not pos or pos + 1 == len(text) or pos - 1 in protected:
            continue
        verb = text[pos - 1]
        if (verb not in _AUX and verb != "点" and lattice.KINDS.get(verb) == "action"
                and BOUNDARY.fullmatch(text[pos + 1]) and not _CONTEXT.match(text, pos + 1)):
            protected.add(pos)


def _stem_start(pool, lower, edge, fallback):
    """Take the longest known stem ending exactly at the complement."""
    for pos in range(max(lower, edge - _SEED_MAX), edge):
        evidence = pool.get((pos, edge), ())
        if "lex" in evidence or "seed" in evidence:
            return pos
    return fallback


def _goal_edges(text):
    """Map a postposition to the start of its local 把/将 object."""
    if not any(marker in text for marker in BA_MARKERS):
        return {}
    edges = {}
    for run in BOUNDARY.finditer(text):
        obj = None
        for pos in range(run.start(), run.end() - 1):
            char = text[pos]
            if scope.SWITCH.match(text, pos, run.end()):
                obj = None
            elif char in BA_MARKERS:
                # 一把钥匙 is a quantity, 将要 is an auxiliary.
                quantity = pos > run.start() and CLASSIFIER.fullmatch(text, pos - 1, pos + 1)
                obj = None if quantity or text.startswith(("将要", "将会"), pos) else pos + 1
            elif obj is not None and pos >= obj + 2:
                if char in "在到进" and not _DIRECTION.match(text, pos, run.end()):
                    edges[pos] = obj
                elif char == "成" and text[pos + 1] == "了":
                    edges[pos] = obj
    return edges


def _interior(text, left, right, upper, pool, goals):
    """Work backwards from complement edges, never into an adjacent modifier."""
    for edge in range(left + 1, min(right + 1, upper)):
        result = _RESULT.match(text, edge, right)
        experiential = edge == right and text[edge] == "过" and not _DIRECTION.match(text, edge, upper)
        if not result and not experiential and not POST.match(text, edge, right):
            continue
        # Use the longest known stem, or the complete short segment before
        # 过. For longer unsegmented runs keep the adjacent character only.
        fallback = left if experiential and edge - left == 2 else edge - 1
        start = _stem_start(pool, left, edge, fallback)
        if (start == edge - 1 and text[start] in lattice.STOP
                and not (experiential and lattice.KINDS.get(text[start]) == "motion")):
            continue
        # A second way to find an existing span is not independent evidence.
        pool.setdefault((start, edge), {"stem"})
        if result:
            span = start, result.end()
            if pool.get(span) == {"paired"} and result.end() - start > 2:
                # A whole three-character chunk otherwise fails compact
                # filtering. Replace its generic label instead of stacking.
                pool[span] = {"result"}
            else:
                pool.setdefault(span, {"result"})
        elif experiential:
            pool.setdefault((start, edge + 1), {"experiential"})
        elif edge in goals and start > goals[edge] and not lattice.ADVERB.fullmatch(text[start:edge + 1]):
            # Keep the shorter verb for schemes that label the destination
            # separately. Drop unsupported cuts at the object's left edge.
            whole = start, edge + 1
            if "seed" in pool.get(whole, ()):
                # 贴到 is both a local seed and a decomposable goal.
                pool[whole].add("goal")
            elif pool.get(whole, set()).isdisjoint(_ANCHORED):
                pool[whole] = {"goal"}
            obj = goals[edge]
            for end in (obj + 1, obj + 2):
                if pool.get((obj, end)) == {"prefix"}:
                    del pool[obj, end]


def _bind_results(text, lower, upper, pool):
    """Do not pass a compound's result alone to the frame decoder."""
    for match in _BOUND_RESULT.finditer(text, lower, upper):
        start, end = match.span()
        if end < upper and text[end] not in lattice.ASPECT and not _ACTIVITY_END.match(text, end, upper):
            continue
        if _stem_start(pool, lower, start + 1, start) < start:
            continue
        # Keep the stem reading as well as the full form. Neither licenses
        # a second event (or a subsequent echo) for just the final character.
        pool.setdefault((start, start + 1), set()).add("result_head")
        whole = pool.setdefault((start, end), set())
        whole.add("bound_result")
        # A bare result question asks about the affected object's state.
        # It supplies no actor to inherit from the previous conversation.
        if ("lex" not in whole and lattice.KINDS.get(text[end - 1]) == "condition"
                and (not start or lattice.BOUND.match(text, start - 1)) and _POLAR.match(text, end)):
            whole.add("result_state")
        pool.pop((start + 1, end), None)


def _compact(text, pool, integrated):
    """Suppress unsupported cuts, retaining lexical and morphological variants."""
    internal = {i for (left, right), evidence in pool.items()
                if "goal" not in evidence and not evidence.isdisjoint(
                    ("lex", "seed", "reduplication", "separable"))
                for i in range(left + 1, right)}
    # In 也可以 the modal alone is still a valid alternative. Suppress
    # cuts inside 可以, not the boundary between 也 and 可以.
    internal.update(right - 1 for (left, right), evidence in pool.items()
                    if "modal_reply" in evidence and text[left:right].endswith(("可以", "愿意")))
    for (left, right), evidence in pool.items():
        if evidence.isdisjoint(_STRUCTURAL) and evidence.isdisjoint(("lex", "echo")):
            word = text[left:right]
            if left in internal or right in internal or lattice.ADVERB.fullmatch(word):
                continue
            if integrated and evidence.isdisjoint(_ANCHORED) and (
                    _non_predicate(word) or CLASSIFIER.fullmatch(word)):
                continue
            if (integrated and len(word) == 2 and word[-1] in "在进"
                    and evidence in ({"prefix"}, {"suffix"})
                    and not (right < len(text) and text[right] in lattice.ASPECT)):
                continue
            if (len(word) > 2 and not word.endswith(COMPLEMENT_SUFFIXES)
                    and evidence.isdisjoint(("result", "experiential", "goal"))):
                continue
            if left and text[left - 1] in lattice.ASPECT and "paired" not in evidence:
                continue
        yield (left, right), evidence


def _compound_kind(word, signals):
    """Carry a supported stem's valency into a complete, non-modal cue."""
    if "potential" in signals or "negative" in signals:
        return "open"
    if "light_verb" in signals:
        return "action" if word == "帮忙" else "motion"
    if "instrument" in signals:
        return "action"
    if "bound_result" in signals:
        return "condition" if word.startswith("变") or "result_state" in signals else "action"
    # Preserve the independent verb reading of e.g. 洗了澡. Only transfer
    # the full activity's type when there is no lexical head competing.
    if "separable" in signals and word[1] in "了过" and word[0] not in lattice.KINDS:
        return lattice.KINDS.get(word[0] + word[2:], "open")
    if "goal" in signals and lattice.KINDS.get(word[:-1]) == "action":
        return "action"
    if "direction" in signals and (len(word) > 3 or "seed" in signals or "paired" in signals):
        kind = lattice.KINDS.get(word[:-2])
        if kind in ("motion", "action"):
            return kind
    if "aspect" in signals and any(s in signals for s in ("paired", "result", "seed")):
        for edge in range(1, len(word)):
            if lattice.KINDS.get(word[:edge]) == "action" and _RESULT.fullmatch(word, edge):
                return "action"
    return "open"


def _action_frame(text, start, end, signals, pool):
    """Resolve a weak stem only when the local argument frame supports it."""
    if "aspect" not in signals or end - start > 2 or not text.startswith("了", end):
        return None
    if _MEASURED.match(text, end) and not _RESULT.fullmatch(text, end - 1, end):
        # Prefer an independently delimited two-character stem to its tail.
        # With just a right edge, don't absorb the end of a preceding noun.
        if end - start == 2:
            if "paired" in signals or "argument" in signals:
                return "frame:quantity"
        else:
            longer = pool.get((start - 1, end), ())
            if not {"paired", "lex", "seed", "result"}.intersection(longer):
                return "frame:quantity"
    if end - start == 2 and _POLAR.match(text, end) and text[end - 1] not in lattice.KINDS:
        obj = _MARKED_OBJECT.search(text, max(0, start - 6), start)
        if not obj or POST.search(obj[1]):
            return None
        if obj.start() and CLASSIFIER.fullmatch(text, obj.start() - 1, obj.start(1)):
            return None
        # An intervening verb already licenses a post-verbal noun, e.g.
        # 给你买咖啡了吗. Don't type the noun as a second action.
        if _stem_start(pool, obj.start(1), start, None) is None:
            return "frame:polar"
    return None


def _signals(text, start, end, evidence, argument_ends):
    """Use the most specific observation for each side of a span."""
    signals = evidence.copy()
    if start in argument_ends:
        signals.difference_update(("paired", "prefix"))
        signals.add("argument")
    if end < len(text) and text[end] in lattice.ASPECT:
        # B rewards two independent observations. The particle and the
        # suffix immediately before it only identify one right boundary.
        signals.discard("suffix")
        signals.add("aspect")
    if "lex" in signals:
        if not start or not BOUNDARY.fullmatch(text[start - 1]):
            signals.discard("prefix")
            signals.add("head")
        if end == len(text) or not BOUNDARY.fullmatch(text[end]):
            signals.discard("suffix")
            signals.add("tail")
        if {"head", "tail"} <= signals:
            signals.discard("paired")
    return tuple(sorted(signals))


def _budget(text, choices, argument_ends):
    """Give distinct, supported forms a first pass before repeated mentions."""
    seen = set()
    for (start, end), evidence in choices:
        lexical = "lex" in evidence or "echo" in evidence
        anchored = not evidence.isdisjoint(_ANCHORED) or (
            start in argument_ends and end < len(text) and text[end] in lattice.ASPECT)
        if anchored:
            word = text[start:end]
            tier = int(word in seen)
            seen.add(word)
        else:
            tier = 2
        priority = (tier, not lexical, "paired" not in evidence, start, -end)
        yield priority, (start, end), evidence


def propose(text, previous=None, *, compact=True, interior=False):
    """Original wide, compact and internal-edge controls for ablation."""
    return _propose(text, previous, compact=compact, interior=interior, integrated=False)


def propose_boundary(text, previous=None, *, question=None):
    """Propose up to 40 overlapping cues in original code points for one turn.

    Pass the preceding event (or a proposal_only anchor) for echoes and
    optionally the other speaker's preceding question for modal answers.
    The dialogue decoder handles that state and exports UTF-16 spans.
    """
    return _propose(text, previous, compact=True, interior=True, integrated=True, question=question)


def _propose(text, previous, *, compact, interior, integrated, question=None):
    pool = {}

    def mark(left, right, reason):
        pool.setdefault((left, right), set()).add(reason)

    protected, argument_ends = set(), set()
    for pattern in (lattice.HUMAN, lattice.TIME, scope.SWITCH):
        for match in pattern.finditer(text):
            start, end = match.span()
            if integrated and pattern is lattice.HUMAN:
                if match[0] in _CHANGE:
                    continue
                # HUMAN permits a surname before a title. In 她是医生 the
                # first character of that match belongs to the clause.
                if _OPEN_COPULA.match(text, start):
                    start += 1
            protected.update(range(start, end))
            if pattern is not scope.SWITCH:
                argument_ends.add(match.end())
    if integrated:
        _protect_temporal_and_request_modifiers(text, protected)
        reply = _echo_reply(text, previous) or _negative_reply(text, previous, question)
        if reply and protected.isdisjoint(range(*reply[0])):
            # Fence the complete marker before chunking so 一样 and 样
            # cannot compete with the full reply 我也一样.
            span, reason = reply
            protected.update(range(*span))
            mark(*span, reason)
            if reason == "negative_reply":
                mark(*span, "reply_only")
    clauses = list(_clause_edges(text, protected)) if integrated else ()
    for match in scope.REPORT.finditer(text):
        if lattice.ADVERB.fullmatch(match[0]):
            protected.update(range(*match.span()))
    modifier_starts, modifier_ends = set(), {}
    if integrated:
        _argument_boundaries(text, protected, argument_ends)
        modifier_starts, modifier_ends = _modifier_boundaries(text, protected)
        _ground_phrases(text, protected, mark)

    max_word = _SEED_MAX if integrated else lattice.LEXICAL_MAX
    result_pattern = _RESULT if integrated else lattice.RESULT
    goals = _goal_edges(text) if integrated else {}
    for lower, upper in _regions(text, protected):
        separated = set()
        for start in range(lower, upper):
            if integrated and (end := _activity_span(text, start, upper)):
                mark(start, end, "separable")
                separated.add(start)
            # 过 can be an aspect marker or a part of a directional complement.
            if _DIRECTION.match(text, start + 1, upper) and not _CONTEXT.match(text, start, upper):
                stem = _stem_start(pool, lower, start + 1, start) if interior else start
                mark(stem, start + 3, "direction")
            for end in range(start + 1, min(upper, start + max_word) + 1):
                word = text[start:end]
                if word in lattice.KINDS:
                    mark(start, end, "lex")
                elif integrated and word in _SEEDS:
                    # A local seed can straddle a modal cut (需|要). It
                    # remains an open proposal, without a B lexical prior.
                    mark(start, end, "seed")
            if integrated and _repeated_verb(text, start, upper):
                pool.setdefault((start, start + 1), {"repeat"})
                mark(start, start + 3, "reduplication")
                separated.add(start)
        for left, right in _chunks(text, lower, upper):
            # Preserve both analyses when a noun could attach to either side.
            if right - left <= 3:
                mark(left, right, "paired")
            if integrated and right < upper and text[right] == "了":
                if direction := _direction_gap(text, left, right, upper, pool):
                    mark(*direction, "direction_gap")
                elif left not in separated and _can_extend_aspect(text, left, right, upper):
                    mark(left, right + 1, "aspect_span")
            if right - left >= 3 and text[right - 2] == text[right - 1]:
                mark(right - 3, right, "reduplication")
            for size in _prefix_sizes(text, left, right, modifier_ends.get(left)):
                if left + size < right:
                    mark(left, left + size, "prefix")
            # A modifier gives no evidence for carving up the noun on its left.
            if right not in modifier_starts:
                for size in (1, 2):
                    if left + size < right:
                        mark(right - size, right, "suffix")
            # A potential complement can bridge a single modal boundary.
            if right + 1 < upper and text[right] in "得不":
                tail = right + 1
                stem = _stem_start(pool, left, right, right - 1) if interior else right - 1
                complement = _DIRECTION.match(text, tail, upper) or result_pattern.match(text, tail, upper)
                # In 觉得这… or 记得交…, 得 belongs to the word. Require
                # an observed complement after it before extending the cue.
                lexical_de = integrated and text[right] == "得" and (right - 1, tail) in pool
                if complement:
                    mark(stem, complement.end(), "potential")
                elif not lexical_de and (text[tail] in "着过" or not _CONTEXT.match(text, tail, upper)):
                    mark(stem, tail + 1, "potential")
            if interior:
                _interior(text, left, right, upper, pool, goals)
        if integrated:
            _bind_results(text, lower, upper, pool)
        for match in scope.NEGATION.finditer(text, lower, upper):
            if len(match[0]) > 1:
                mark(*match.span(), "negative")

    if integrated:
        _mark_open_frames(text, protected, mark)
        reply = _modal_reply(text, previous, question)
        if reply and protected.isdisjoint(range(*reply)):
            mark(*reply, "modal_reply")
            if text[reply[0]] == "也" and previous.get("proposal_only"):
                mark(*reply, "reply_only")
        for match in _POLITE_ACKNOWLEDGEMENT.finditer(text):
            mark(*match.span(), "seed")

    # Require independent predicate evidence in that same clause. Keep the
    # head open: the embedded proposition still owns its source and scope.
    for (left, right), pos, width, stop in clauses:
        if any({"lex", "seed"}.intersection(pool.get((pos, end), ()))
               for end in range(pos + width, min(stop, pos + _SEED_MAX) + 1)):
            mark(left, right, "clause")

    if previous and not integrated:
        for match in lattice.ECHO.finditer(text):
            if protected.isdisjoint(range(*match.span())):
                mark(*match.span(), "echo")

    cues = []
    choices = _compact(text, pool, integrated) if compact else pool.items()
    if len(pool) > _LIMIT:
        best = nsmallest(_LIMIT, _budget(text, choices, argument_ends))
        choices = ((span, evidence) for _, span, evidence in best)
    for (start, end), evidence in choices:
        word = text[start:end]
        signals = _signals(text, start, end, evidence, argument_ends)
        if "echo" in signals:
            kind = previous["kind"]
        elif integrated and word in _TEMPORAL_CONDITION:
            kind = "condition"
        else:
            kind = lattice.KINDS.get(word, "open")
        if integrated and kind == "open" and "echo" not in signals:
            kind = _compound_kind(word, signals)
            if kind != "open":
                signals = tuple(sorted((*signals, "stem:" + kind)))
            elif frame := _action_frame(text, start, end, signals, pool):
                kind = "action"
                signals = tuple(sorted((*signals, frame)))
        cues.append(lattice.Cue(start, end, word, kind, signals))
    if integrated:
        # A predicative 晚点 is allowed as one condition span. Remove only
        # shorter lexical cuts inside it, while retaining the full cue.
        predicative_temporal = []
        for match in _TEMPORAL_MODIFIER.finditer(text):
            if match[0] == "晚点" and (
                    match.end() == len(text) or text[match.end()] in "了过着。！？!?，,"
            ):
                predicative_temporal.append(match.span())
        predicative_polite = [match.span() for match in _POLITE_ACKNOWLEDGEMENT.finditer(text)]
        cues = [cue for cue in cues if not any(
            left <= cue.start and cue.end <= right
            and (cue.start, cue.end) != (left, right)
            for left, right in (*predicative_temporal, *predicative_polite)
        )]
    return sorted(cues, key=lambda cue: (cue.end, cue.start))
