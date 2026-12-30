"""Clause frames and bounded mention proposals on unchanged character slices."""
from __future__ import annotations

import re
from dataclasses import dataclass

from s90_integrated.schema import ContractError, utf16_offsets, validate_span, validate_turns

Span = tuple[int, int, int]
PUNCT = re.compile(r"[，,。！？!?；;\n“”\"]|(?<!\d)[:：]|[:：](?!\d)")
BLANK = re.compile(r"^\s+")
DECORATION = re.compile(r"^[\s\ufe0f\u2600-\u27bf\U0001f000-\U0001faff]+")
LEADING = re.compile(r"^(?:\s|不过|然后|可是|所以|但是|如果|假如|要是|后来|其实|还是|不如|那就|先|但|也|就|又|都|刚|再|才|已经|还|没有|没|不|别|会|要|想|了|过|着)+")
ENDING = re.compile(r"(?:\s|了吗|了|过|着|啦|吧|呀|啊|呢|嘛|哦|吗|哇|罢了)+$")
# The first 刚 in 小刚刚到 belongs to the name. Both the calendar
# scanner and the trailing modifier cut must preserve that boundary.
_RECENT = r"(?<![小老阿])刚"
MODAL = re.compile(rf"(?:\s|已经|没有|可能|应该|正在|打算|准备|提前|后来|一直|终于|总是|有点|特别|非常|真的|帮忙|一起|早就|还是|确实|也|又|要|就|都|再|才|{_RECENT}|很|最|太|好|会|想|不|没|还|先|在|别|能|只|把|被|给)+$")
NUMBER = r"[零一二两三四五六七八九十百千半\d]+"
DAY = rf"(?:昨天|今天|明天|前天|后天|今早|昨早|昨晚|今晚|明早|明晚|[上这下本]?(?:周|星期|礼拜)[一二三四五六日天末]|[去今明]年|那年|每天|{_RECENT}(?:刚|才|(?!好))|现在|最近|以前|那天|这些年|{NUMBER}月(?:{NUMBER}[日号])?)"
PERIOD = r"(?:凌晨|早上|早晨|上午|中午|下午|晚上|傍晚|半夜)"
CLOCK = rf"(?:{NUMBER}点(?:半|{NUMBER}分?)?|\d{{1,2}}[:：]\d{{2}})"
TIME = re.compile(rf"(?:{DAY}{PERIOD}?{CLOCK}?|{PERIOD}{CLOCK}?|{CLOCK})(?!的)")
PERSON = re.compile(r"(?:我们|他们|你们|她们|大家|自己|[我你他她您咱]|[小老阿][\u4e00-\u9fff]|[\u4e00-\u9fff]?(?:老师|同学|同事|同桌|师傅|朋友|同伴|同胞|经理|医生|爸爸|妈妈|奶奶|爷爷|姐姐|妹妹|哥哥|弟弟|邻居|家长|孩子|小孩|司机|客人|阿姨|叔叔|室友|门卫|教练|同屋|工人|小朋友|组长|队长))")
THIRD = {"他", "她", "它", "他们", "她们", "它们", "这个", "那个", "这件事"}
PLACE = re.compile(r"(?:里|内|外|边|上|下|家|厅|室|馆|楼|店|场|站|院|厂|校|公司|门口|门|台|底下|公园|路口|桌面|家里|那儿|这里|北京|上海)$")
PLACE_HEAD = re.compile(r"(?:家里|门口|桌面|底下|公园|路口|公司|北京|上海|河堤|里|内|外|边|上|下|家|厅|室|馆|楼|店|场|站|院|厂|校|门|台|堤)")
CLASSIFIER = re.compile(rf"(?:这|那|几|{NUMBER})[双件杯辆枚把瓶支个本台只封张碗份袋位块条束盒床顶座家包壶]")
MARK = re.compile(r"因为|由于|通过|借助|利用|乘坐|打车|为了|帮(?!忙)|(?<![一两几这那])把|被(?!子)|(?<![信食日])用|[将给向对从往在到拿坐凭让叫请由去替跟]")
PREFIX_ROLE = {"把": "theme", "将": "theme", "被": "actor", "由": "actor",
               "因为": "cause", "由于": "cause", "为了": "cause",
               "给": "recipient", "向": "recipient", "对": "recipient", "帮": "recipient", "替": "recipient", "跟": "recipient",
               "让": "actor", "叫": "actor", "请": "actor"}
TOOL = {"用", "拿", "通过", "借助", "利用", "坐", "乘坐", "打车", "凭"}
POST = re.compile(r"送到|放在|交给|成为|因为|由于|导致|造成|变成|到|在|进|给|向|往|成|得|去")
STATE = re.compile(r"(?:喜欢|爱|讨厌|恨|想念|思念|想起|害怕|怕|担心|开心|高兴|焦虑|难过|累|痛|伤心|生气|紧张|放心|难受|着急|失望|兴奋|烦|饿|冷|热|觉得|感觉|闻到|看到|听到|看见|后悔|羡慕|满意|吃惊|困|尴尬|疼|惊讶|担忧|明白|记得)")
TRANSFER = re.compile(r"(?:送|递|借|还|退|卖|交|分|转|寄|发|传|给|告诉|教|请|让|叫|通知|奖|问|写|带给|留|推荐|赠)")
MOTION = re.compile(r"(?:去|来|回|到|住|抵达|到达|前往|搬到|走到|赶到|住在|留在|放在|待在|放进|搬进|送到)")
EXIST = re.compile(r"(?:有|没有|来|出现|站|住|摆|放|坐|停|躺|挂|藏|贴|堆|留|装|睡)着?")
BODY = re.compile(r"(?:身体|心情|心里|胳膊|腿|头|手|胃|肚子|眼睛|牙|嗓子|腰)$")
INTRANSITIVE = re.compile(r"(?:演讲|到了?|哭|笑|睡觉|睡好|出发|出门|休息|迟到|回家|跑步|工作|集合|上班|下班|生病|付账|决定|散步|下雨|开会)")
RESULTATIVE = {"破", "坏", "碎", "裂", "湿", "干", "空", "满", "红"}
HISTORY_VERB = re.compile(r"(?:你说的|修好|带来|见过|看过|找到|收到|订购|买到|借来|拿到|捡到|带走|打算去|领养|预订|寄来|(?<!没)[有买带借订拿捡找修见看读寄送做点丢要去用学换吃喝写])(?:到|过|了|来|着)?")


def animate(surface):
    return bool(PERSON.fullmatch(surface) or surface.endswith(("者", "员", "师", "人", "长", "工", "导游")))


def predicate_kind(word):
    if STATE.fullmatch(word) or word in {"舒服", "不舒服", "不安", "难受", "舒适", "不高兴"}:
        return "state"
    if word in {"让", "请", "叫"}:
        return "pivot"
    if MOTION.fullmatch(word):
        return "motion"
    if TRANSFER.match(word):
        return "transfer"
    return "action"


@dataclass(frozen=True)
class Proposal:
    predicate: Span
    role: str
    span: Span
    frame: str
    prior: float
    cue: str
    surface: str


def _proposal_score(item: dict) -> int | float | None:
    """Accept stage scores, semantic confidences and pred89 probabilities."""
    value = item.get("confidence", item.get("score", item.get("prob")))
    for field in ("score", "confidence", "prob"):
        if field in item and (type(item[field]) not in (int, float) or item[field] != value):
            raise ContractError("invalid or conflicting proposal scores")
    return value


def _coordinates(value, turns=None):
    """The standalone slot selector has no text. Its input must already be source-checked."""
    if turns is not None:
        return validate_span(value, turns)
    if (not isinstance(value, (list, tuple)) or len(value) != 3
            or any(type(n) is not int for n in value) or value[0] < 0 or not 0 <= value[1] < value[2]):
        raise ContractError("invalid span coordinates")
    return list(value)


def _predicate_span(candidate, turns=None):
    """Read a stage proposal or a semantic result without changing its coordinates."""
    if not isinstance(candidate, dict):
        raise ContractError("predicate candidate must be an object")
    span = _coordinates(candidate.get("span", candidate.get("predicate")), turns)
    if "span" in candidate and "predicate" in candidate:
        # Check both types before equality. False compares equal to turn 0.
        if _coordinates(candidate["predicate"], turns) != span:
            raise ContractError("inconsistent candidate spans")
    return span


class Dialogue:
    def __init__(self, turns, candidates):
        self.turns = validate_turns(turns)
        self.texts = [turn["text"] for turn in self.turns]
        self.offsets = [utf16_offsets(text) for text in self.texts]
        self.predicates = {}
        self.by_turn = [[] for text in self.texts]
        boundaries = set()
        for candidate in candidates:
            span = tuple(_predicate_span(candidate, self.turns))
            if span not in self.predicates:
                turn, start, end = span
                self.predicates[span] = self.offsets[turn].index(start), self.offsets[turn].index(end)
            if "fusion:alternative" not in candidate.get("evidence", ()) and span not in boundaries:
                self.by_turn[span[0]].append(self.predicates[span])
                boundaries.add(span)


def trim(text, start, end, *, modal=False, lead=True):
    fragment = text[start:end]
    prefix = (LEADING if lead else BLANK).match(fragment)
    if prefix:
        start += prefix.end()
    suffix = (MODAL if modal else ENDING).search(text[start:end])
    if suffix:
        end = start + suffix.start()
    return start, end


class Frame:
    def __init__(self, dialogue, predicate):
        self.dialogue = dialogue
        self.predicate = predicate
        self.turn = predicate[0]
        self.text = dialogue.texts[self.turn]
        self.start, self.end = dialogue.predicates[predicate]
        self.word = self.text[self.start:self.end]
        self.kind = predicate_kind(self.word)
        self.subject = "experiencer" if self.kind == "state" else "actor"
        self.options = {}
        self.gaps = set()
        self.passive = False
        self.existential = False

    def add(self, role, start, end, frame, prior, cue="", turn=None):
        turn = self.turn if turn is None else turn
        if start >= end or end - start > 48:
            return
        surface = self.dialogue.texts[turn][start:end]
        if not surface.strip() or surface in {"谁", "什么", "哪里", "怎么", "哪儿", "哪", "多少", "吗"}:
            return
        if turn == self.turn and surface in THIRD and prior >= .5:
            self.gaps.add(role)
            if self.turn:
                prior = .59 if role == self.subject else .39
        offsets = self.dialogue.offsets[turn]
        span = turn, offsets[start], offsets[end]
        key = role, span
        if key not in self.options or prior > self.options[key].prior:
            self.options[key] = Proposal(self.predicate, role, span, frame, prior, cue, surface)

    def has(self, role):
        return any(item.role == role and item.prior >= .5 for item in self.options.values())

    def subject_np(self, start, end):
        text = self.text
        decoration = DECORATION.match(text[start:end])
        if decoration:
            start += decoration.end()
        start, end = trim(text, start, end, modal=True)
        if start >= end:
            return
        surface = text[start:end]
        if self.passive:
            self.add("theme", start, end, "passive", .95, "被")
            return
        if EXIST.fullmatch(self.word) and (PLACE.search(surface) or self.word.endswith("着")):
            self.add("location", start, end, "existential", .94)
            self.existential = True
            return
        part = BODY.search(surface)
        if self.kind == "state" and part and part.start() and animate(surface[:part.start()]):
            middle = start + part.start()
            self.add("experiencer", start, middle, "possessor", .94)
            self.add("theme", middle, end, "body", .87)
            self.add("experiencer", start, end, "unsplit", .25)
            return
        tail = re.search(r"(?:[我你他她]们?|大家)$", surface)
        if tail and tail.start() and not animate(surface):
            middle = start + tail.start()
            self.add("theme", start, middle, "topic", .83)
            self.add(self.subject, middle, end, "topic-subject", .93)
            self.add(self.subject, start, end, "unsplit", .22)
        else:
            self.add(self.subject, start, end, "subject", .91 if animate(surface) else .74)
            if self.kind != "state":
                self.add("experiencer", start, end, "subject-alt", .17)
            if not animate(surface):
                self.add("theme", start, end, "fronted", .37)

    def prefix(self, left):
        text = self.text
        times = list(TIME.finditer(text, left, self.start))
        markers = [match for match in MARK.finditer(text, left, self.start)
                   if not any(time.start() <= match.start() < time.end() for time in times)]
        bounds = sorted(times + markers, key=lambda match: match.start())
        self._bind_prefix(left, bounds)

    def _bind_prefix(self, left, bounds):
        """Bind non-overlapping calendar, case and modifier matches in source order."""
        text = self.text
        self.passive = any(match[0] == "被" for match in bounds)
        pivot = any(match[0] in {"让", "请", "叫"} for match in bounds)
        if not pivot:
            self.subject_np(left, bounds[0].start() if bounds else self.start)
        for index, match in enumerate(bounds):
            stop = bounds[index + 1].start() if index + 1 < len(bounds) else self.start
            cue = match[0]
            if match.lastgroup == "manner":
                continue
            if match.lastgroup == "method":
                self.add("instrument", match.end("method"), match.end(), "method", .94, match["method"])
                if not pivot:
                    self.subject_np(match.end(), stop)
                continue
            if match.re is TIME or match.lastgroup == "time":
                self.add("time", match.start(), match.end(), "time", .96)
                if not pivot:
                    self.subject_np(match.end(), stop)
                continue
            start, end = trim(text, match.end(), stop, modal=True, lead=False)
            if cue == "打车":
                start = match.start()
            role = "instrument" if cue in TOOL else PREFIX_ROLE.get(cue, "location")
            if cue == "替" and "跟" in text[match.end():self.start]:
                role = "theme"
            if cue in {"叫", "让", "请"}:
                role = self.subject
            if cue == "对" and self.kind == "state":
                role = "theme"
            if start >= end:
                if cue in {"被", "把", "给", "用"}:
                    self.gaps.add(role)
                continue
            self.add(role, start, end, "preposition", .94, cue)
            if role in {"location", "recipient", "instrument"}:
                self.add("theme", start, end, "preposition-alt", .19, cue)
            if role == "recipient" and PLACE.search(text[start:end]):
                self.add("location", start, end, "place-alt", .39, cue)
            if role == "location" and TIME.fullmatch(text[start:end]):
                self.add("time", start, end, "time", .97, cue)

    def object_np(self, start, end):
        text = self.text
        start, end = trim(text, start, end)
        if start >= end:
            return
        surface = text[start:end]
        if TIME.fullmatch(surface):
            self.add("time", start, end, "time", .94)
            return
        if self.word in RESULTATIVE:
            self.add("result", start, end, "resultative", .93)
            self.add("theme", start, end, "resultative-alt", .21)
            return
        if self.kind == "motion" and not self.existential:
            self.add("location", start, end, "destination", .91)
            place = PLACE_HEAD.search(surface)
            if place and place.end() < len(surface):
                place_start = place.start() - 1 if place.start() and len(place[0]) == 1 else place.start()
                self.add("location", start + place_start, start + place.end(), "destination-head", .96)
            self.add("theme", start, end, "destination-alt", .24)
            return
        if self.kind in {"transfer", "pivot"} or self.word.endswith("给"):
            person = PERSON.match(surface)
            quantity = CLASSIFIER.search(surface, 1)
            cut = quantity.start() if quantity and quantity.start() <= 5 else 0
            if person and (not cut or person.end() <= cut):
                cut = person.end()
            if self.kind == "pivot" and not cut:
                cut = min(2, len(surface))
            if cut or self.word.endswith("给") or self.word in {"告诉", "通知"}:
                middle = start + cut if cut else end
                self.add("recipient", start, middle, "dative", .91)
                if self.kind != "pivot" and middle < end:
                    self.add("theme", middle, end, "second-object", .87)
                self.add("theme", start, end, "dative-alt", .22)
                return
        if (self.passive or self.has("theme")) and len(surface) <= 4:
            self.add("result", start, end, "complement", .73)
            self.add("theme", start, end, "complement-alt", .21)
        else:
            self.add("theme", start, end, "object", .88)
            if PLACE.search(surface):
                self.add("location", start, end, "place-alt", .27)

    def suffix(self, right):
        text = self.text
        start, end = trim(text, self.end, right)
        if start >= end:
            return
        marker = POST.search(text, start, end)
        if not marker:
            self.object_np(start, end)
            return
        cue = marker[0]
        self.object_np(start, marker.start())
        after, stop = trim(text, marker.end(), end)
        if cue in {"给", "向", "交给"}:
            role = "recipient"
        elif cue in {"成", "得", "造成", "导致", "变成", "成为"} or text[after:stop] == "一起":
            role = "result"
        elif cue in {"因为", "由于"}:
            role = "cause"
        else:
            role = "location"
        self.add(role, after, stop, "postposition", .94, cue)
        self.add("theme", start, end, "unsegmented", .23, cue)
        if role == "recipient" and not self.has("theme") and "theme" not in self.gaps:
            person = PERSON.match(text, after, stop)
            if person and person.end() < stop:
                self.add("recipient", after, person.end(), "dative", .96, cue)
                self.add("theme", person.end(), stop, "second-object", .86, cue)

    def adjacent(self, left, right):
        text = self.text
        if left and text[left - 1] in "，,：:；;":
            previous = max(0, left - 49)
            for match in PUNCT.finditer(text, previous, left - 1):
                previous = match.end()
            for time in TIME.finditer(text, previous, left - 1):
                self.add("time", time.start(), time.end(), "adjacent-time", .68)
            person = PERSON.search(text, previous, left - 1)
            if person:
                self.add(self.subject, person.start(), person.end(), "adjacent-subject", .78)
            place = PLACE_HEAD.search(text, previous, left - 1)
            if place:
                place_start = place.start() - 1 if place.start() > previous and len(place[0]) == 1 else place.start()
                self.add("location", place_start, place.end(), "adjacent-location", .78)
            cause = re.match(r"(?:因为|由于|为了)", text[previous:left - 1])
            if cause:
                self.add("cause", previous + cause.end(), left - 1, "cause-clause", .95, cause[0])
            elif not self.has("theme") and not self.has("location") and left - previous <= 12:
                self.add("theme", previous, left - 1, "topic-clause", .33)
        if right < len(text) and text[right] in "，,":
            following = text[right + 1:right + 49]
            marker = re.match(r"(因为|由于|导致|造成|结果)([^，。！？,!?]+)", following)
            if marker:
                role = "cause" if marker[1] in {"因为", "由于"} else "result"
                start, end = trim(text, right + 1 + marker.start(2), right + 1 + marker.end(2), lead=False)
                self.add(role, start, end, "adjacent-clause", .8, marker[1])

    def generate(self, history_window):
        left = max(0, self.start - 80)
        for match in PUNCT.finditer(self.text, left, self.start):
            left = match.end()
        edge = PUNCT.search(self.text, self.end, self.end + 80)
        right = edge.start() if edge else min(len(self.text), self.end + 80)
        self.prefix(left)
        self.suffix(right)
        self.adjacent(left, right)
        if history_window and self.turn:
            self.history(history_window)
        return self.options.values()

    def history(self, window):
        if not self.has(self.subject) and not self.existential and not self.passive:
            self.gaps.add(self.subject)
        if self.kind == "motion" and not self.has("location") and not self.existential:
            self.gaps.add("location")
        elif not self.has("theme") and self.kind not in {"pivot", "motion"} and not INTRANSITIVE.fullmatch(self.word):
            self.gaps.add("theme")
        if not self.gaps:
            return
        for turn in range(self.turn - 1, max(-1, self.turn - window - 1), -1):
            text = self.dialogue.texts[turn]
            start = max(0, len(text) - 96)
            for boundary in PUNCT.finditer(text, start):
                self.mention(turn, start, boundary.start())
                start = boundary.end()
            self.mention(turn, start, len(text))

    def mention(self, turn, left, right):
        text = self.dialogue.texts[turn]
        if right <= left:
            return
        start, end = trim(text, left, right, lead=False)
        if end <= start:
            return
        if text[start:end].endswith("干") and text[end:right].startswith("嘛"):
            end -= 1
        fragment = text[start:end]
        person = PERSON.match(fragment)
        verb = HISTORY_VERB.search(text, start, end)
        if person and person[0] not in THIRD | {"你", "我", "我们", "你们"}:
            self.antecedent(turn, start, start + person.end(), "agent", .83)
        if verb:
            subject, subject_end = trim(text, start, verb.start(), modal=True)
            self.antecedent(turn, subject, subject_end, "agent", .68)
            obj, obj_end = trim(text, verb.end(), end, lead=False)
            self.antecedent(turn, obj, obj_end, "object", .84)
        for before, after in self.dialogue.by_turn[turn][-16:]:
            if start <= before < after <= end:
                self.antecedent(turn, *trim(text, start, before, modal=True), "agent", .77)
                self.antecedent(turn, *trim(text, after, end), "object", .86)
        if not verb and fragment.endswith(("到", "来")) and text[end:right].startswith("了"):
            self.antecedent(turn, start, end - 1, "topic", .73)
        topical = not verb and text[end:right].startswith("呢")
        self.antecedent(turn, start, end, "topic", .71 if topical else .31)

    def antecedent(self, turn, start, end, origin, strength):
        if not 0 < end - start <= 18:
            return
        surface = self.dialogue.texts[turn][start:end]
        if surface in THIRD | {"我", "你", "你们", "我们", "谁", "什么", "怎么", "好", "嗯"} or TIME.fullmatch(surface):
            return
        human = animate(surface)
        for role in sorted(self.gaps):
            if role in {"actor", "experiencer", "recipient"}:
                match = human or (origin == "agent" and role != "recipient")
            elif role == "location":
                match = bool(PLACE.search(surface)) or origin == "object"
            elif role == "theme" and origin == "agent" and not human:
                match = True
            else:
                match = origin != "agent" and not human
            prior = strength if match else .22
            prior -= .09 * (self.turn - turn - 1)
            self.add(role, start, end, f"history-{origin}", max(.05, prior), turn=turn)
