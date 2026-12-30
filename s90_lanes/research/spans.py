from __future__ import annotations

import math
import re
from bisect import bisect_right
from typing import Any

from .core import PUNCT, PRONOUNS, TIME_WORDS, cp_to_span


PARTICLES = frozenset("把被了着过在从和与的才又还都也而给就会能要不没未吗呢请将很")
COMPLEMENTS = frozenset("到在给进上出走去来回开下完掉成坏好透湿")
BREAKS = PARTICLES - COMPLEMENTS
BOUNDARY = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]+")
PREFIX = re.compile(r"没有|可能|已经|正在|终于|随后|后来|一起|如果|[又会没不未还再就才而]")
PROTECTED = re.compile(r"[小老阿][\u3400-\u9fff\U00020000-\U000323af]|没有|是否|正在|现在|后来|我们|他们|你们|她们|大家|" + "|".join(sorted(TIME_WORDS)))


def token_context(text: str, index: int) -> str:
    left = text[max(0, index - 5):index]
    right = text[index + 1:index + 6]
    char = text[index]
    flags = [
        index == 0 or left[-1] in PUNCT,
        not right or right[0] in PUNCT,
        right[:1] in {"了", "过", "着"},
        char in COMPLEMENTS,
        char in PARTICLES,
        bool(left and left[-1] in PARTICLES),
        bool(right and right[0] in COMPLEMENTS),
        "把" in left or "被" in left,
    ]
    return f"{left}[{char}]{right}|" + "|".join(f"F{pos}" for pos, active in enumerate(flags) if active)


def open_spans(text: str):
    for match in BOUNDARY.finditer(text):
        for start in range(match.start(), match.end()):
            if text[start] in PARTICLES or text[start] in PRONOUNS:
                continue
            for end in range(start + 1, min(start + 4, match.end()) + 1):
                phrase = text[start:end]
                if phrase[-1] in BREAKS:
                    break
                if phrase not in TIME_WORDS and phrase not in PRONOUNS:
                    yield start, end


def morphological_spans(text: str):
    for match in BOUNDARY.finditer(text):
        left, right = match.span()
        starts = {cue.end() for pattern in (PREFIX, PROTECTED) for cue in pattern.finditer(text, left, right)}
        for word in PRONOUNS:
            if text.startswith(word, left):
                starts.add(left + len(word))
        for cue in re.finditer(r"[\u3400-\u9fff](?:[了着会]|(?=得))", match.group()):
            start = left + cue.start()
            if text[start] not in PARTICLES - {"请"}:
                yield start, left + cue.end(), 0.45
                if text[cue.end() + left - 1] == "了" and cue.end() + left < right:
                    yield start, left + cue.end() + 1, 0.35
        for cue in re.finditer(r"[很最更][\u3400-\u9fff]|[是给向]", match.group()):
            yield left + cue.start(), left + cue.end(), 0.42
        for end in range(left + 1, right + 1):
            aspect = end < right and text[end] in "了着过"
            compound = text[end - 1] in COMPLEMENTS
            for width in (1, 2, 3):
                start = end - width
                if start < left:
                    continue
                word = text[start:end]
                if word[0] in PARTICLES or word in PRONOUNS or word in TIME_WORDS:
                    continue
                if any(char in PARTICLES for char in word[:-1]) or word[-1] in BREAKS:
                    continue
                if not (aspect or compound and width > 1 or start in starts or end == right and width <= 2):
                    continue
                score = 0.30 + 0.12 * aspect + 0.22 * (start in starts)
                score += 0.23 * (compound and width > 1) + 0.08 * (width == 2)
                if start in starts and (aspect or end == right):
                    score += 0.14
                if compound and width == 2 and "把" in text[left:start]:
                    score += 0.13
                yield start, end, score


def proposals(turn, text, scores, known_mentions):
    protected = {match.span() for match in PROTECTED.finditer(text)}
    for surface in known_mentions:
        if len(surface) < 2:
            continue
        start = text.find(surface)
        while start >= 0:
            protected.add((start, start + len(surface)))
            start = text.find(surface, start + 1)
    boundaries = {index for lower, upper in protected for index in range(lower + 1, upper)}
    return [
        {"predicate": cp_to_span(turn, text, start, end), "confidence": min(score, 0.99), "evidence": evidence}
        for (start, end), (score, evidence) in sorted(scores.items())
        if start not in boundaries and end not in boundaries and (start, end) not in protected
        and not PROTECTED.search(text, start, end)
    ]


def select_intervals(candidates: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    ordered = sorted(
        (item for item in candidates if item["confidence"] > threshold),
        key=lambda item: (item["predicate"][0], item["predicate"][2], item["predicate"][1]),
    )
    ends = [(item["predicate"][0], item["predicate"][2]) for item in ordered]
    scores = [0.0]
    previous = []
    for index, item in enumerate(ordered):
        turn, start, end = item["predicate"]
        compatible = bisect_right(ends, (turn, start), hi=index)
        gain = item["confidence"] - threshold + 0.03 * math.log(end - start)
        previous.append(compatible)
        scores.append(max(scores[-1], scores[compatible] + gain))
    chosen = []
    cursor = len(ordered)
    while cursor:
        if scores[cursor] > scores[cursor - 1]:
            chosen.append(ordered[cursor - 1])
            cursor = previous[cursor - 1]
        else:
            cursor -= 1
    return chosen[::-1]
