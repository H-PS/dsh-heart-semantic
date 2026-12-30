"""Candidate generation and feature extraction for the predicate lane.

The module deliberately keeps text unchanged. Internal character offsets are
Python offsets; the public API converts them through ``validate_span`` and the
shared UTF-16 offset table before returning a result.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

from s90_integrated.schema import utf16_offsets


PUNCT = set("，。！？；：、,.!?;:()（）[]【】{}‘’“”\\\"'…—-·/\\\\")
SPACE = set(" \t\r\n")
ASPECT = set("了着过")
MODAL = set("会能可以应该想要愿意")
NEGATION = ("不", "没", "没有", "未", "别", "不要")
QUESTION = set("吗么？?")

VERB_SEEDS = (
    "留下来", "睡不着", "取回来", "做出来", "看不懂", "听得到",
    "走进去", "拿出来", "放回", "打开", "关上", "摔", "烧", "拉", "想",
    "吃", "喝", "去", "来", "买", "卖", "拿", "取", "做", "写", "读", "看",
    "听", "说", "问", "答", "回答", "整理", "收拾", "签收", "发送", "接收",
    "通知", "联系", "等待", "等", "帮助", "提醒", "检查", "确认", "记录",
    "保存", "删除", "修改", "更新", "安装", "启动", "关闭", "搬", "放", "摆",
    "洗", "切", "煮", "炒", "烤", "浇", "修", "换", "借", "还", "给", "送",
    "带", "留", "担心", "喜欢", "相信", "知道", "记得", "忘记", "觉得", "需要",
    "希望", "同意", "反对", "害怕", "疼", "醒", "睡", "生气", "高兴", "完成",
    "开始", "结束", "发生", "变化", "存在", "属于", "变成", "收集", "查看",
    "负责", "讨论", "提到", "晚点", "改变", "重读", "说明", "坐下", "出门",
    "发", "下雨", "发", "删除", "保存好", "整理好", "去过", "买过", "亮", "开",
    "拧", "灌", "摘", "擦", "蒸熟", "盛", "扔掉", "换上", "按下", "推开", "还回来",
    "醒来", "决定", "传出去", "靠", "贴到", "拍下来", "让", "洗干净", "哭", "跑出去",
    "吹开", "收到", "拿走", "关", "按", "阅读", "做饭", "站", "进去",
)

COMPLEMENT_SUFFIXES = (
    "不着", "不懂", "不到", "得出", "得来", "得懂", "出来", "回来", "进去",
    "上去", "下来", "过去", "过来", "起来", "下去", "上来", "完", "好", "清楚",
    "干净", "开", "回", "走", "熟", "上", "到", "下", "掉",
)

BOUNDARY_CHARS = PUNCT | SPACE
BOUNDARY_TEXT = "".join(sorted(BOUNDARY_CHARS))
CLAUSE_LINKERS = ("然后", "接着", "再", "并且", "并", "还", "最后", "同时", "但是", "不过")
ELLIPSIS_MARKERS = ("来", "去", "做", "办", "好", "行", "可以", "有")
BA_MARKERS = ("把", "将")

# These words can introduce a proposition without naming an event of their
# own.  They remain candidates when they stand alone, for example in a short
# answer, and are constrained only when a local event continuation follows.
LOCAL_MODAL_WORDS = frozenset(
    (
        "会", "能", "可以", "可", "应该", "必须", "可能", "要", "想", "想要",
        "愿意", "打算", "准备", "计划", "不用", "不要", "不能", "不会", "不想",
        "没能", "未能",
    )
)
LOCAL_NEGATORS = frozenset(("不", "没", "没有", "未", "别", "不要", "不用", "不能", "不会", "没能", "未能"))
LOCAL_LIGHT_WORDS = frozenset(("帮忙", "打算", "有事", "用"))
LOCAL_FIXED_NON_EVENT = ("要是", "是否", "并非", "不是")
_SITE_QUESTION = re.compile(r"((?![去来进出到回上下])[\u3400-\u9fff][厅室馆店院厂校场站楼])(?:吗|呢)?[？?]")
LOCAL_SKIP_WORDS = frozenset(("先", "再", "就", "才", "又", "也", "都", "还", "正", "正在", "已经"))
LOCAL_SUBJECT_WORDS = frozenset(("我", "你", "您", "他", "她", "它", "我们", "你们", "他们", "她们"))
LOCAL_SCOPE_PUNCT = frozenset("，。！？；、,.!?;:\n")


@lru_cache(maxsize=1)
def _local_event_words() -> tuple[str, ...]:
    """Load the bounded lexical inventory without making it a hard dependency."""
    words = set(VERB_SEEDS)
    try:
        from baselines.s89_b.lattice import KINDS
    except Exception:
        KINDS = {}
    words.update(KINDS)
    try:
        from s90_lanes.research.decoding import CLAUSE_PREDICATES
    except Exception:
        CLAUSE_PREDICATES = ()
    words.update(CLAUSE_PREDICATES)
    words.difference_update(LOCAL_MODAL_WORDS)
    words.difference_update(LOCAL_NEGATORS)
    return tuple(sorted(words, key=lambda value: (-len(value), value)))


def _event_at(text: str, index: int) -> bool:
    if index < 0 or index >= len(text):
        return False
    return any(text.startswith(word, index) for word in _local_event_words())


def _event_continuation(text: str, index: int, *, limit: int = 16) -> bool:
    """Find a nearby event head after a modal or light-verb frame."""
    end = min(len(text), index + limit)
    pos = index
    while pos < end:
        if text[pos] in LOCAL_SCOPE_PUNCT:
            return False
        if text[pos].isspace():
            pos += 1
            continue
        matched = False
        for word in sorted(LOCAL_SKIP_WORDS | LOCAL_MODAL_WORDS, key=len, reverse=True):
            if text.startswith(word, pos):
                pos += len(word)
                matched = True
                break
        if matched:
            continue
        if text[pos] in "把将":
            # A marked object can intervene between a modal and its event.
            pos += 1
            for _ in range(6):
                if pos >= end or text[pos] in LOCAL_SCOPE_PUNCT:
                    return False
                if _event_at(text, pos):
                    return True
                pos += 1
            return False
        if text[pos] in LOCAL_SUBJECT_WORDS:
            pos += 1
            continue
        return _event_at(text, pos)
    return False


def local_predicate_features(text: str, start: int, end: int) -> dict[str, float]:
    """Describe local modal and negation scope around one candidate span."""
    surface = text[start:end]
    prefix = text[:start]
    preceding_negation = any(prefix.endswith(word) for word in sorted(LOCAL_NEGATORS, key=len, reverse=True))
    following_event = _event_continuation(text, end)
    if surface == "没" and text.startswith("有", end):
        following_event = _event_continuation(text, end + 1)
    modal_surface = surface in LOCAL_MODAL_WORDS
    light_surface = surface in LOCAL_LIGHT_WORDS
    compound_modal = False
    surface_is_event = surface in _local_event_words()
    if surface_is_event:
        for marker in sorted(LOCAL_MODAL_WORDS | LOCAL_LIGHT_WORDS, key=len, reverse=True):
            if len(marker) > len(surface) and text.startswith(marker, start):
                if _event_continuation(text, start + len(marker)):
                    compound_modal = True
                    break
    if not surface_is_event:
        for marker in sorted(LOCAL_MODAL_WORDS | LOCAL_LIGHT_WORDS, key=len, reverse=True):
            if text.startswith(marker, start):
                marker_end = start + len(marker)
                if end <= marker_end:
                    compound_modal = _event_continuation(text, marker_end)
                elif _event_at(text, marker_end):
                    # A span such as 能去 or 想买 contains a modal head and an
                    # event head. It is still a modifier frame, not one event.
                    compound_modal = True
                if compound_modal:
                    break
        if not compound_modal:
            for marker in sorted(LOCAL_MODAL_WORDS | LOCAL_LIGHT_WORDS, key=len, reverse=True):
                cursor = text.find(marker, start, end)
                if cursor < 0:
                    continue
                marker_end = cursor + len(marker)
                if _event_continuation(text, marker_end):
                    compound_modal = True
                    break
    fixed_phrase = False
    for phrase in LOCAL_FIXED_NON_EVENT:
        left = max(0, start - len(phrase) + 1)
        phrase_start = text.find(phrase, left, start + len(phrase))
        if phrase_start < 0 or not _event_continuation(text, phrase_start + len(phrase)):
            continue
        # A single lexical initial (学 in 学校) need not introduce a verb.
        # Keep the copula for a site question, but respect full verbs such as 住院.
        if surface == "不是" and (site := _SITE_QUESTION.fullmatch(text, end)):
            if site[1] not in _local_event_words():
                continue
        fixed_phrase = True
        break
    non_event = bool(
        compound_modal
        or (modal_surface and following_event)
        or (light_surface and (following_event or preceding_negation))
        or (surface in LOCAL_NEGATORS and following_event)
        or (preceding_negation and surface == "需要" and following_event)
        or fixed_phrase
    )
    return {
        "modal_modifier": float(modal_surface and following_event or compound_modal),
        "negation_scope": float(preceding_negation),
        "light_modifier": float(light_surface and (following_event or preceding_negation)),
        "non_event_surface": float(surface in LOCAL_MODAL_WORDS | LOCAL_NEGATORS | LOCAL_LIGHT_WORDS),
        "local_non_event": float(non_event),
    }


def suppress_local_non_event(text: str, start: int, end: int) -> bool:
    return bool(local_predicate_features(text, start, end)["local_non_event"])


@dataclass(frozen=True)
class SpanCandidate:
    turn: int
    start: int
    end: int
    surface: str
    kind_hint: str
    evidence: tuple[str, ...]

    @property
    def key(self) -> tuple[int, int, int]:
        return self.turn, self.start, self.end


def is_cjk(char: str) -> bool:
    if not char:
        return False
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2FA1F
    )


def is_content_char(char: str) -> bool:
    return is_cjk(char) or char.isalpha() or char.isdigit()


def utf16_span(turn: int, text: str, start: int, end: int) -> list[int]:
    offsets = utf16_offsets(text)
    return [turn, offsets[start], offsets[end]]


def clauses(text: str) -> list[tuple[int, int]]:
    """Return coarse clauses separated by punctuation or event linkers."""
    cuts = {0, len(text)}
    for index, char in enumerate(text):
        if char in PUNCT:
            cuts.add(index)
            cuts.add(index + 1)
    for linker in CLAUSE_LINKERS:
        cursor = 0
        while True:
            found = text.find(linker, cursor)
            if found < 0:
                break
            cuts.add(found)
            cuts.add(found + len(linker))
            cursor = found + len(linker)
    ordered = sorted(cuts)
    spans: list[tuple[int, int]] = []
    for left, right in zip(ordered, ordered[1:]):
        if text[left:right].strip(BOUNDARY_TEXT):
            spans.append((left, right))
    return spans or [(0, len(text))]


def _maximal_known_spans(text: str) -> list[tuple[int, int, str, tuple[str, ...]]]:
    rows: list[tuple[int, int, str, tuple[str, ...]]] = []
    for seed in sorted(set(VERB_SEEDS), key=lambda value: (-len(value), value)):
        cursor = 0
        while True:
            start = text.find(seed, cursor)
            if start < 0:
                break
            end = start + len(seed)
            evidence = ["lexicon_seed"]
            if any(seed.endswith(suffix) for suffix in COMPLEMENT_SUFFIXES):
                evidence.append("direction_or_result_complement")
            if seed in {"担心", "喜欢", "相信", "知道", "记得", "觉得", "需要", "希望", "害怕", "疼", "生气", "高兴", "睡不着"}:
                evidence.append("state_predicate_seed")
            rows.append((start, end, seed, tuple(evidence)))
            cursor = start + 1
    dedup: dict[tuple[int, int], tuple[int, int, str, tuple[str, ...]]] = {}
    for row in rows:
        dedup[(row[0], row[1])] = row
    return list(dedup.values())


def _unknown_verb_spans(text: str) -> list[tuple[int, int, str, tuple[str, ...]]]:
    """Find open-class one/two-character verb-like spans."""
    rows: list[tuple[int, int, str, tuple[str, ...]]] = []
    stop_chars = set("我你他她它们这那其的了着过吗呢吧啊呀很都也还又再先后")
    for index, char in enumerate(text):
        if not is_cjk(char) or char in stop_chars:
            continue
        prev_char = text[index - 1] if index else ""
        next_char = text[index + 1] if index + 1 < len(text) else ""
        score_signals: list[str] = []
        if prev_char in ASPECT or prev_char in MODAL or prev_char in "不没没有":
            score_signals.append("aspect_modal_left")
        if next_char in ASPECT or next_char in PUNCT or next_char in "把被给在到向从":
            score_signals.append("aspect_or_boundary_right")
        if next_char and is_cjk(next_char) and next_char not in stop_chars:
            score_signals.append("object_adjacent")
        if index == 0 or prev_char in PUNCT:
            score_signals.append("clause_initial")
        if len(score_signals) >= 2:
            rows.append((index, index + 1, char, tuple(["open_class_seed", *score_signals])))
    return rows


def _composed_spans(text: str) -> list[tuple[int, int, str, tuple[str, ...]]]:
    rows: list[tuple[int, int, str, tuple[str, ...]]] = []
    for start, base_end, base, _ in _maximal_known_spans(text):
        for suffix in sorted(COMPLEMENT_SUFFIXES, key=len, reverse=True):
            end = base_end + len(suffix)
            if end <= len(text) and text[base_end:end] == suffix and end > base_end:
                rows.append((start, end, text[start:end], ("compositional_verb", "result_or_direction_complement")))
                break
    return rows


def _construction_spans(text: str) -> list[tuple[int, int, str, tuple[str, ...]]]:
    rows: list[tuple[int, int, str, tuple[str, ...]]] = []
    for marker in BA_MARKERS:
        cursor = 0
        while True:
            start = text.find(marker, cursor)
            if start < 0:
                break
            tail_start = start + len(marker)
            tail = text[tail_start:]
            for verb_start, _, verb, _ in _maximal_known_spans(tail):
                absolute = tail_start + verb_start
                if absolute - tail_start <= 12:
                    rows.append((absolute, absolute + len(verb), verb, ("ba_result_construction", "implicit_cause")))
            cursor = start + len(marker)
    if "摔" in text:
        cursor = 0
        while True:
            start = text.find("摔", cursor)
            if start < 0:
                break
            rows.append((start, start + 1, "摔", ("resultative_event", "implicit_cause")))
            cursor = start + 1
    return rows


def _ellipsis_spans(turns: list[dict[str, str]], turn_index: int) -> list[tuple[int, int, str, tuple[str, ...]]]:
    if turn_index <= 0:
        return []
    text = turns[turn_index]["text"]
    previous = turns[turn_index - 1]["text"]
    if len(text.strip(BOUNDARY_TEXT)) > 5:
        return []
    previous_has_question = bool(set(previous) & QUESTION) or previous.rstrip().endswith(("吗", "？", "?"))
    if not previous_has_question and not any(word in previous for word in ("谁", "要不要", "是否", "能不能", "可以吗")):
        return []
    rows = []
    for marker in ELLIPSIS_MARKERS:
        cursor = 0
        while True:
            start = text.find(marker, cursor)
            if start < 0:
                break
            rows.append((start, start + len(marker), marker, ("short_reply", "cross_turn_ellipsis")))
            cursor = start + len(marker)
    return rows


def turn_indices(turns, start_turn: int) -> range:
    if type(start_turn) is not int or not 0 <= start_turn <= len(turns):
        raise ValueError('invalid first turn')
    return range(start_turn, len(turns))


def generate_seed_candidates(turns: list[dict[str, str]], *, start_turn: int = 0) -> list[SpanCandidate]:
    rows: list[SpanCandidate] = []
    for turn_index in turn_indices(turns, start_turn):
        turn = turns[turn_index]
        text = turn["text"]
        generated = [
            *_maximal_known_spans(text),
            *_unknown_verb_spans(text),
            *_composed_spans(text),
            *_construction_spans(text),
            *_ellipsis_spans(turns, turn_index),
        ]
        for start, end, surface, evidence in generated:
            if start < 0 or end > len(text) or start >= end:
                continue
            if not all(is_content_char(char) for char in text[start:end]):
                continue
            kind = "explicit"
            evidence_list = list(evidence)
            if "cross_turn_ellipsis" in evidence:
                kind = "ellipsis"
            elif "implicit_cause" in evidence:
                kind = "implicit"
            elif any(surface.endswith(suffix) for suffix in COMPLEMENT_SUFFIXES):
                kind = "compound"
            elif surface in {"担心", "喜欢", "相信", "知道", "记得", "觉得", "需要", "希望", "害怕", "疼", "生气", "高兴", "睡不着"}:
                kind = "state"
            rows.append(SpanCandidate(turn_index, start, end, text[start:end], kind, tuple(evidence_list)))
    dedup: dict[tuple[int, int, int], SpanCandidate] = {}
    priority = {"implicit": 5, "ellipsis": 4, "compound": 3, "state": 2, "explicit": 1}
    for row in rows:
        old = dedup.get(row.key)
        if old is None:
            dedup[row.key] = row
            continue
        evidence = tuple(dict.fromkeys((*old.evidence, *row.evidence)))
        kind = row.kind_hint if priority[row.kind_hint] > priority[old.kind_hint] else old.kind_hint
        dedup[row.key] = SpanCandidate(row.turn, row.start, row.end, row.surface, kind, evidence)
    return sorted(dedup.values(), key=lambda row: (row.turn, row.start, row.end))


def clause_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    for left, right in clauses(text):
        if left <= start and end <= right:
            return left, right
    return 0, len(text)


def route_a_features(turns: list[dict[str, str]], candidate: SpanCandidate) -> dict[str, float]:
    text = turns[candidate.turn]["text"]
    start, end = candidate.start, candidate.end
    left, right = clause_bounds(text, start, end)
    prev_char = text[start - 1] if start else ""
    next_char = text[end] if end < len(text) else ""
    previous_text = turns[candidate.turn - 1]["text"] if candidate.turn else ""
    surface = candidate.surface
    local = local_predicate_features(text, start, end)
    return {
        "bias": 1.0,
        "length": min(len(surface), 6) / 6.0,
        "is_single": float(len(surface) == 1),
        "is_compound": float(len(surface) >= 2),
        "known_seed": float("lexicon_seed" in candidate.evidence),
        "open_class": float("open_class_seed" in candidate.evidence),
        "complement": float(any(surface.endswith(suffix) for suffix in COMPLEMENT_SUFFIXES)),
        "state_hint": float(candidate.kind_hint == "state"),
        "implicit_hint": float(candidate.kind_hint == "implicit"),
        "ellipsis_hint": float(candidate.kind_hint == "ellipsis"),
        "ba_construction": float("ba_result_construction" in candidate.evidence),
        "resultative": float("resultative_event" in candidate.evidence),
        "prev_aspect_modal": float(prev_char in ASPECT or prev_char in MODAL or prev_char in "不没"),
        "next_aspect": float(next_char in ASPECT),
        "next_boundary": float(not next_char or next_char in PUNCT or next_char in SPACE),
        "object_right": float(bool(next_char and is_cjk(next_char) and next_char not in PUNCT)),
        "clause_initial": float(start == left),
        "clause_final": float(end == right or not next_char or next_char in PUNCT),
        "has_previous_turn": float(bool(previous_text)),
        "previous_question": float(bool(set(previous_text) & QUESTION)),
        "modal_in_turn": float(any(char in MODAL for char in text)),
        "negated": float(any(text[max(0, start - 3):start].endswith(marker) for marker in NEGATION)),
        "surface_has_verb_char": float(any(char in VERB_SEEDS for char in surface)),
        **local,
    }


def ngram_features(text: str, start: int, end: int, max_n: int = 3) -> dict[str, float]:
    surface = text[start:end]
    left = text[max(0, start - 2):start]
    right = text[end:min(len(text), end + 2)]
    features: dict[str, float] = {"bias": 1.0}
    for value, prefix in ((surface, "s"), (left, "l"), (right, "r")):
        for n in range(1, max_n + 1):
            for index in range(0, max(0, len(value) - n + 1)):
                features[f"{prefix}{n}:{value[index:index + n]}"] = 1.0
    features["len1"] = float(len(surface) == 1)
    features["len2"] = float(len(surface) == 2)
    features["len3p"] = float(len(surface) >= 3)
    features["left_boundary"] = float(not left or left[-1] in PUNCT or left[-1] in SPACE)
    features["right_boundary"] = float(not right or right[0] in PUNCT or right[0] in SPACE)
    features["aspect_left"] = float(bool(left) and left[-1] in ASPECT)
    features["aspect_right"] = float(bool(right) and right[0] in ASPECT)
    features["modal_left"] = float(bool(left) and left[-1] in MODAL)
    features["question_context"] = float(bool(set(text) & QUESTION))
    features.update(local_predicate_features(text, start, end))
    return features


def candidate_to_public(candidate: SpanCandidate, score: float, text: str) -> dict:
    return {
        "span": utf16_span(candidate.turn, text, candidate.start, candidate.end),
        "score": float(max(0.0, min(1.0, score))),
        "kind": candidate.kind_hint,
        "evidence": list(candidate.evidence),
    }
