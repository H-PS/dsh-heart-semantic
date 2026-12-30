"""Bounded open predicate lattice with optional, explicitly requested POS input."""
from __future__ import annotations

from collections import defaultdict
import re

from baselines.s89_b.lattice import KINDS, HUMAN, TIME
from s90_integrated.schema import utf16_offsets, validate_span, validate_turns
from s90_lanes.research.core import TIME_WORDS, PRONOUNS
from s90_lanes.research.spans import BOUNDARY, COMPLEMENTS, select_intervals
from .features import VERB_SEEDS, suppress_local_non_event
from .model import _kind_for_surface


_LIMIT = 192
_PER_TURN = 8
_LEXICON = frozenset(VERB_SEEDS)
_FUNCTION = frozenset("我你他她它们的地得了着过吗呢嘛啊呀吧呗啦哦唉嗯哎哈哇喂这那哪么谁也就都才再又很最别不没未把被和跟与在从向为")
_AUX = frozenset("给请帮让想要能会该")
_INTERJECTION = re.compile(r"[啊呀嗯哦哈哎哟嘻噢唔嘿喂嗨喔咦诶唉哼呃啧嘘呵咳嗬哇欸哩啦嘛吧哒嘞呢么咯呸嗷诶]+")
_PARTICLE = re.compile(r"[一二三四五六七八九十百千万两零几多少]+[个次天时年只件张箱本杯点份半]?")
_NEG = frozenset(("不是", "没有", "没能", "不行", "不对"))
_BOUNDED = frozenset(("没事", "没事儿", "没关系", "不用了", "没什么", "没啥", "算了", "当然", "真的", "好吧", "对", "对了", "行吧"))
_CUES = re.compile(r"没有|正在|已经|打算|特别|怎么|如果|[我你他她它没别未不又才再就还已先刚也请想要很都]")
_SUFFIX = re.compile(r"一下|一点|一[个下]|[了过着点的得吗吧啊呀呗呢]")
_INTERNAL = frozenset("我你他她它们的了着吗啊呀吧呢呗")
_POSSIBLE = re.compile(r".[得不].")


def _tags(text):
    try:
        from jieba import posseg
    except ImportError:
        # POS is an optional experiment.  Absence of the package must not
        # disable the character-boundary fusion route.
        return {}

    result = {}
    start = 0
    for word, tag in posseg.cut(text):
        if not word or not text.startswith(word, start):
            raise ValueError("POS changed the input text")
        end = start + len(word)
        result[start, end] = tag
        start = end
    if start != len(text):
        raise ValueError("incomplete POS segmentation")
    return result


def _non_predicate(word):
    """Shared rejection of unanchored function words and quantity fragments."""
    return (word in PRONOUNS or word in TIME_WORDS or word in _FUNCTION
            or len(word) > 1 and (any(c in _INTERNAL for c in word) or word[0] in _FUNCTION)
            or bool(_PARTICLE.fullmatch(word) or _INTERJECTION.fullmatch(word)))


def _rank(text, start, end, lower, upper, cues, tags):
    word = text[start:end]
    tag = tags.get((start, end))
    if word in KINDS and len(word) > 1:
        return .89
    if word in _NEG:
        return .39
    if _non_predicate(word):
        return 0.
    if len(word) == 3 and not (_POSSIBLE.fullmatch(word) or word[1] == word[2] or tag or word in _LEXICON):
        return 0.
    if word in _AUX and end < upper:
        return .21
    aspect = end < upper and text[end] in "了过着"
    at_end = end == upper or bool(_SUFFIX.match(text, end, upper))
    at_start = start == lower or start in cues
    lexical = word in _LEXICON or word in KINDS and (at_start or at_end)
    pos = tag and (tag.startswith(("v", "a")) or tag == "z")
    compound = len(word) == 2 and word[-1] in COMPLEMENTS
    potential = bool(_POSSIBLE.fullmatch(word))
    score = .15 + .15 * at_start + .16 * at_end + .16 * aspect
    if end < upper and text[end] in "给向在到成进对":
        score += .17
    if at_end and at_start:
        score += .11
    if lexical or pos or potential:
        score += .42
    elif compound:
        score += .14
    if len(word) == 1 and aspect:
        score += .11
    if word in _BOUNDED:
        score = .25
    if word in KINDS and score < .26:
        score = .35
    if tag and tag.startswith(("n", "t", "m")):
        score -= .13
    return min(.97, score)


def fuse(turns, candidates, *, pos=False, limit=_LIMIT):
    """Keep alternatives for diagnostics, allowing only disjoint strong spans to win."""
    turns = validate_turns(turns)
    by_turn = defaultdict(dict)
    for raw in candidates:
        t, start, end = validate_span(raw["span"], turns)
        if suppress_local_non_event(turns[t]["text"], start, end):
            continue
        previous = by_turn[t].get((start, end))
        if previous is None or raw["score"] > previous["score"]:
            by_turn[t][start, end] = dict(raw, span=[t, start, end], evidence=list(raw["evidence"]))
    output = []
    for t, turn in enumerate(turns):
        text = turn["text"]
        offsets = utf16_offsets(text)
        tags = _tags(text) if pos else {}
        cues = {match.end() for match in _CUES.finditer(text)}
        pool = by_turn[t]
        protected = {i for pattern in (HUMAN, TIME) for m in pattern.finditer(text) for i in range(*m.span())}
        for pattern in (HUMAN, TIME):
            cues.update(m.end() for m in pattern.finditer(text))
        for match in BOUNDARY.finditer(text):
            lower, upper = match.span()
            if match[0] in _BOUNDED or _INTERJECTION.fullmatch(match[0]):
                continue
            for start in range(lower, upper):
                for end in range(start + 1, min(upper, start + 3) + 1):
                    if any(i in protected for i in range(start, end)):
                        continue
                    if suppress_local_non_event(text, start, end):
                        continue
                    score = _rank(text, start, end, lower, upper, cues, tags)
                    key = offsets[start], offsets[end]
                    if score < .26:
                        continue
                    evidence = ["fusion:boundary"]
                    if text[start:end] in KINDS:
                        evidence.append("fusion:b-lexicon")
                    if (start, end) in tags:
                        evidence.append("fusion:pos:" + tags[start, end])
                    if key in pool:
                        item = pool[key]
                        item["score"] = max(item["score"], score)
                        item["evidence"].extend(evidence)
                    else:
                        pool[key] = dict(span=[t, *key], score=score,
                                         kind=_kind_for_surface(text[start:end]), evidence=evidence)
        ranked = sorted(pool.values(), key=lambda c: (-c["score"], c["span"]))[:_PER_TURN]
        best = select_intervals([dict(predicate=c["span"], confidence=c["score"]) for c in ranked], .50)
        active = {tuple(c["predicate"]) for c in best}
        for item in ranked:
            if tuple(item["span"]) not in active:
                item["score"] = min(item["score"], .45)
                item["evidence"].append("fusion:alternative")
        # Reserve one proposal per nonempty turn before allowing a busy turn
        # to consume a second slot. Break ties towards recent turns.
        ranked.sort(key=lambda c: (-c["score"], c["span"]))
        output.extend(enumerate(ranked))
    ordered = sorted(output, key=lambda pair: (pair[0], -pair[1]["score"], -pair[1]["span"][0]))
    return sorted((c for _, c in ordered[:min(limit, _LIMIT)]), key=lambda c: c["span"])
