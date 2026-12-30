"""Deterministic causal features shared by pred89 training and inference.

All spans inside this module use Python codepoint indices. The runtime boundary
converts them to zero-based UTF-16 half-open offsets. Features only inspect the
current turn and earlier turns; future turns are never read.
"""
from __future__ import annotations

import math
from typing import Iterable

PUNCT = set("，。！？；：、,.!?;:\"'“”‘’（）()《》〈〉【】[]{}—…·~～")
SPACE = set(" \t\r\n\u3000")
PRONOUNS = (
    "我们", "你们", "他们", "她们", "它们", "咱们", "大家", "这个", "那个",
    "这里", "那里", "自己", "什么", "怎么", "为什么", "哪", "谁",
    "我", "你", "他", "她", "它", "您", "咱", "这", "那", "其",
)
PURE_PRONOUN = set("我你他她它们咱您这那其")
OBJ_PRON = ("这个", "那个", "这件", "那件", "这里", "那里", "它们", "他们", "她们", "它", "他", "她", "你", "我")
ADVERBS = (
    "已经", "正在", "刚刚", "马上", "然后", "后来", "一起", "一直", "终于",
    "曾经", "忽然", "突然", "没有", "不会", "不能", "不要", "不用", "可以",
    "应该", "可能", "必须", "一定", "其实", "当然", "但是", "不过", "所以",
    "因为", "如果", "要是", "虽然", "而且", "并且", "只能", "只好", "经常",
    "总是", "每天", "也", "都", "很", "就", "还", "又", "再", "不", "没",
    "别", "太", "最", "更", "挺", "真", "先", "才", "只", "常", "在", "便",
    "却", "可", "刚", "正", "会", "要", "能", "想", "曾",
)
PREPOSITIONS = ("在", "从", "到", "向", "给", "对", "把", "被", "将", "跟", "和", "与", "为", "于")
ASPECT = set("了着过起住掉完")
PARTICLE = set("了吗呢吧啊呀嘛哦啦哈")
QUESTION = set("吗呢何时哪谁怎什为几多少")
VERB_HINT = set("去来吃喝看说想做买写读听走跑给送拿放回住用做打叫找等让帮接修换整理签收发拿完")
MODAL = set("会想要能可以该得必须应该可能")

FEATURES = [
    "bias",
    "len_norm", "is_len1", "is_len2", "is_len3", "is_len4p",
    "pos_norm", "pos_rel_clause", "clause_len_norm",
    "is_clause_start", "is_clause_end", "is_sentence_start", "is_turn_end", "is_whole_clause",
    "prev_pronoun", "prev_adverb", "prev_punct", "prev_aspect", "prev_prep", "prev_space",
    "next_aspect", "next_obj_pronoun", "next_particle", "next_punct", "next_de", "next_pronoun",
    "turn_has_pronoun", "turn_has_question", "ends_question", "turn_has_aspect",
    "clause_initial_pronoun", "clause_initial_demon", "clause_has_ba",
    "recovery_present", "recovery_score", "recovery_rank_norm",
    "fl_after_pronoun", "fl_after_pronoun_shifted", "fl_after_pronoun_aspect",
    "fl_after_pronoun_obj", "fl_before_obj", "fl_before_obj_aspect", "fl_before_aspect",
    "fl_subject_to_aspect", "fl_clause_before_obj",
    "ti_is_zero", "ti_norm", "has_prev_turn", "prev_turn_question",
    "n_clauses_norm", "clause_index_norm", "repeat_ratio",
]

GATE_FEATURES = [
    "bias", "len_norm", "log_len", "has_pronoun", "has_question", "ends_qmark",
    "has_aspect", "n_punct_norm", "n_clauses_norm", "has_verb_hint", "ti_zero",
    "ti_norm", "prev_exists", "prev_question", "has_digit", "has_quote",
    "contains_ba", "contains_de", "contains_modal", "nonpunct_ratio", "has_comma",
    "has_exclaim", "has_colon",
]

REC_FLAGS = (
    "after_pronoun", "after_pronoun_shifted", "after_pronoun_aspect", "after_pronoun_obj",
    "before_obj", "before_obj_aspect", "before_aspect", "subject_to_aspect", "clause_before_obj",
)


def u16_offsets(text: str) -> list[int]:
    off = [0]
    for ch in text:
        off.append(off[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return off


def clauses(text: str) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = 0
    for i, ch in enumerate(text):
        if ch in PUNCT or ch in SPACE or ch.isspace():
            if i > start:
                out.append((start, i))
            start = i + 1
    if start < len(text):
        out.append((start, len(text)))
    return out


def candidate_pool(text: str, max_len: int = 6) -> list[tuple[int, int]]:
    """All length 1..max_len substrings that stay inside one non-punctuation segment."""
    pool: list[tuple[int, int]] = []
    seg_start: int | None = None
    for i, ch in enumerate(text + "\n"):
        ok = not (ch in PUNCT or ch in SPACE or ch.isspace())
        if ok and seg_start is None:
            seg_start = i
        elif (not ok) and seg_start is not None:
            seg_end = i
            for a in range(seg_start, seg_end):
                upper = min(seg_end, a + max_len)
                for b in range(a + 1, upper + 1):
                    pool.append((a, b))
            seg_start = None
    return pool


def _clause_of(cps: list[tuple[int, int]], a: int, b: int) -> tuple[int, int, int]:
    for idx, (ca, cb) in enumerate(cps):
        if a >= ca and b <= cb:
            return ca, cb, idx
    # Punctuation boundary fallback (candidates normally never cross clauses).
    for idx, (ca, cb) in enumerate(cps):
        if a < cb:
            return ca, cb, idx
    return 0, max(1, b), 0


def _get_core():
    try:
        from link87 import core as _core  # type: ignore
        return _core
    except Exception:
        try:
            import core as _core  # type: ignore
            return _core
        except Exception:
            return None


def recovery_meta(turns: list[dict], ti: int) -> dict[tuple[int, int], dict]:
    """Reuse link87 structural recovery proposals as causal candidate features."""
    core = _get_core()
    if core is None:
        return {}
    try:
        items = core.propose_recovery_predicates(turns, ti)
    except Exception:
        return {}
    out: dict[tuple[int, int], dict] = {}
    for idx, it in enumerate(items):
        try:
            a, b = int(it["a"]), int(it["b"])
        except Exception:
            continue
        out[(a, b)] = {
            "score": float(it.get("score", 0.0)),
            "rank": idx,
            "flags": set(it.get("flags", ())),
        }
    return out


def span_feature_dict(text: str, a: int, b: int, cps: list[tuple[int, int]],
                      ti: int, prev_text: str, rec: dict | None) -> dict[str, float]:
    n = max(1, len(text))
    ln = b - a
    ca, cb, idx = _clause_of(cps, a, b)
    clen = max(1, cb - ca)
    prev_ch = text[a - 1] if a > 0 else ""
    next_ch = text[b] if b < len(text) else ""
    nxt2 = text[b:b + 2]
    prefix = text[:a]
    clause_text = text[ca:cb]
    surf = text[a:b]
    rec = rec or {}
    flags = rec.get("flags", set()) if rec else set()
    has_pron = any(p in text for p in PRONOUNS) or any(p in PURE_PRONOUN for p in text)
    has_q = any(ch in QUESTION for ch in text)
    ends_q = bool(text.rstrip()) and text.rstrip()[-1] in "?？"
    has_asp = any(ch in ASPECT for ch in text)
    prev_q = bool(prev_text) and (
        any(ch in QUESTION for ch in prev_text) or prev_text.rstrip().endswith(("?", "？"))
    )
    repeat = 1.0 - (len(set(surf)) / max(1, len(surf))) if surf else 0.0
    f: dict[str, float] = {
        "bias": 1.0,
        "len_norm": min(ln, 8) / 8.0,
        "is_len1": float(ln == 1),
        "is_len2": float(ln == 2),
        "is_len3": float(ln == 3),
        "is_len4p": float(ln >= 4),
        "pos_norm": a / n,
        "pos_rel_clause": (a - ca) / clen,
        "clause_len_norm": clen / n,
        "is_clause_start": float(a == ca),
        "is_clause_end": float(b == cb),
        "is_sentence_start": float(a == 0 or prev_ch in PUNCT),
        "is_turn_end": float(b == len(text)),
        "is_whole_clause": float(a == ca and b == cb),
        "prev_pronoun": float(a > 0 and any(prefix.endswith(p) for p in PRONOUNS)),
        "prev_adverb": float(a > 0 and any(prefix.endswith(ad) for ad in ADVERBS)),
        "prev_punct": float(prev_ch in PUNCT),
        "prev_aspect": float(prev_ch in ASPECT),
        "prev_prep": float(a > 0 and any(prefix.endswith(p) for p in PREPOSITIONS)),
        "prev_space": float(prev_ch in SPACE or prev_ch.isspace()),
        "next_aspect": float(next_ch in ASPECT),
        "next_obj_pronoun": float(any(nxt2.startswith(p) for p in OBJ_PRON)),
        "next_particle": float(next_ch in PARTICLE),
        "next_punct": float(next_ch == "" or next_ch in PUNCT or next_ch.isspace()),
        "next_de": float(next_ch == "的"),
        "next_pronoun": float(any(nxt2.startswith(p) for p in PRONOUNS)),
        "turn_has_pronoun": float(has_pron),
        "turn_has_question": float(has_q),
        "ends_question": float(ends_q),
        "turn_has_aspect": float(has_asp),
        "clause_initial_pronoun": float(any(text.startswith(p, ca) for p in PRONOUNS)),
        "clause_initial_demon": float(ca < len(text) and text[ca] in "这那该此"),
        "clause_has_ba": float("把" in clause_text),
        "recovery_present": float(bool(rec)),
        "recovery_score": float(rec.get("score", 0.0)) if rec else 0.0,
        "recovery_rank_norm": (float(rec.get("rank", 40)) / 40.0) if rec else 1.0,
        "ti_is_zero": float(ti == 0),
        "ti_norm": min(ti, 10) / 10.0,
        "has_prev_turn": float(ti > 0),
        "prev_turn_question": float(prev_q),
        "n_clauses_norm": len(cps) / 10.0,
        "clause_index_norm": idx / max(1, len(cps) - 1),
        "repeat_ratio": repeat,
    }
    for flag in REC_FLAGS:
        f["fl_" + flag] = float(flag in flags)
    return f


def span_features(text: str, a: int, b: int, cps: list[tuple[int, int]],
                  ti: int, prev_text: str, rec: dict | None) -> list[float]:
    f = span_feature_dict(text, a, b, cps, ti, prev_text, rec)
    return [float(f.get(name, 0.0)) for name in FEATURES]


def gate_feature_dict(turns: list[dict], ti: int) -> dict[str, float]:
    text = turns[ti].get("text", "")
    prev_text = turns[ti - 1].get("text", "") if ti > 0 else ""
    cps = clauses(text)
    nonpunct = [ch for ch in text if not (ch in PUNCT or ch in SPACE or ch.isspace())]
    has_pron = any(p in text for p in PRONOUNS) or any(p in PURE_PRONOUN for p in text)
    has_q = any(ch in QUESTION for ch in text)
    n_punct = sum(1 for ch in text if ch in PUNCT)
    prev_q = bool(prev_text) and (
        any(ch in QUESTION for ch in prev_text) or prev_text.rstrip().endswith(("?", "？"))
    )
    return {
        "bias": 1.0,
        "len_norm": min(len(text), 200) / 200.0,
        "log_len": math.log1p(len(text)) / 6.0,
        "has_pronoun": float(has_pron),
        "has_question": float(has_q),
        "ends_qmark": float(bool(text.rstrip()) and text.rstrip()[-1] in "?？"),
        "has_aspect": float(any(ch in ASPECT for ch in text)),
        "n_punct_norm": min(n_punct, 10) / 10.0,
        "n_clauses_norm": len(cps) / 10.0,
        "has_verb_hint": float(any(ch in VERB_HINT for ch in text)),
        "ti_zero": float(ti == 0),
        "ti_norm": min(ti, 10) / 10.0,
        "prev_exists": float(ti > 0),
        "prev_question": float(prev_q),
        "has_digit": float(any(ch.isdigit() for ch in text)),
        "has_quote": float(any(ch in "\"'“”‘’" for ch in text)),
        "contains_ba": float("把" in text),
        "contains_de": float("的" in text),
        "contains_modal": float(any(ch in MODAL for ch in text)),
        "nonpunct_ratio": len(nonpunct) / max(1, len(text)),
        "has_comma": float("，" in text or "," in text),
        "has_exclaim": float("!" in text or "！" in text),
        "has_colon": float(":" in text or "：" in text),
    }


def gate_features(turns: list[dict], ti: int) -> list[float]:
    f = gate_feature_dict(turns, ti)
    return [float(f.get(name, 0.0)) for name in GATE_FEATURES]


def sigmoid(z: float) -> float:
    if z >= 0:
        t = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + t)
    t = math.exp(max(z, -60.0))
    return t / (1.0 + t)


def local_predicate_features(text: str, start: int, end: int) -> dict[str, float]:
    """Reuse the predicate lane's local scope constraints when available."""
    try:
        from s90_lanes.predicate.features import local_predicate_features as scoped
    except Exception:
        return {
            "modal_modifier": 0.0,
            "negation_scope": 0.0,
            "light_modifier": 0.0,
            "non_event_surface": 0.0,
            "local_non_event": 0.0,
        }
    return scoped(text, start, end)


def suppress_local_non_event(text: str, start: int, end: int) -> bool:
    return bool(local_predicate_features(text, start, end)["local_non_event"])
