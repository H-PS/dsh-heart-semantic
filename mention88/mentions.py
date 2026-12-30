"""Causal historical-mention augmentation for link87 slot candidates.

Only previous turns and the current predicate turn are inspected.  The public
entry point returns all original candidates first, unchanged and in order,
followed by at most 32 additional historical candidates whose extra features
are finite numeric fields named m88_*.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
import sys

if __package__:
    from link87 import core
else:
    # Preserve the standalone entry point used by the original joint decoders.
    try:
        import core
    except ImportError:  # pragma: no cover - entry point normally adds link87
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "link87"))
        import core

MAX_NEW = 32
MAX_HISTORY_TURNS = 4
MAX_SPAN_U16 = 32

CLAUSE_SEP = set("，。！？；：、,.!?;:\n\r\t")
DELIMITERS = set(core.MENTION_PAIRS) | set(core.MENTION_PAIRS.values())
STRIP_EDGE = CLAUSE_SEP | set(" “”\"‘’[]<>")
TRAIL_PARTICLES = ("好了", "就行", "就可以", "是吧", "好吧", "了吧", "了吗", "了呢", "的话")

# Longest-match tokens used to split a clause at function/action words.  The
# list is intentionally lexical and domain-general rather than query-specific.
BOUNDARY_TOKENS = sorted({
    "为您推荐", "给你推荐", "为您介绍", "给你介绍", "给您推荐", "给你找到",
    "推荐", "介绍", "建议", "请问", "位于", "名叫", "名为", "叫做", "叫作", "称为",
    "是否", "可以", "能够", "还有", "没有", "只有", "包括", "包含", "属于", "符合",
    "提供", "负责", "完成", "准备", "决定", "需要", "喜欢", "想要", "认为", "觉得",
    "表示", "告诉", "发现", "看到", "遇到", "听到", "听说", "来自", "住在", "来自",
    "周边", "附近", "什么", "怎么", "哪里", "在哪", "哪家", "哪个", "哪位", "哪座",
    "好了", "就行", "就可以", "是吧", "好吧", "为什么", "是不是", "有没有", "能不能",
    "可不可以", "就是", "还是", "或是", "以及", "然后", "但是", "不过", "因为", "所以",
    "如果", "要是", "虽然", "而且", "并且", "一个", "一家", "一家", "一座", "一份",
    "我们", "你们", "他们", "她们", "它们", "自己", "大家", "我", "你", "您", "它",
    "去", "到", "是", "有", "的", "在", "叫", "吃", "喝", "住", "买", "找", "要",
    "想", "选", "用", "给", "为", "让", "把", "被", "将", "向", "从", "离", "来",
    "还", "就", "也", "又", "很", "最", "不", "没", "这", "那", "哪", "谁",
    "吗", "呢", "吧", "啊", "呀", "哦", "嘛", "了", "着", "过", "可", "会", "能",
    "对", "比", "跟", "往", "回", "进", "出", "以", "而", "但",
}, key=len, reverse=True)

STRONG_RECOMMEND = ("为您推荐", "给你推荐", "给您推荐", "推荐", "介绍", "建议", "为您介绍", "给你介绍")
STRONG_COPULA = ("是", "有", "叫", "名叫", "名为", "叫做", "叫作", "称为", "作为")
STRONG_ACTION = (
    "去", "到", "吃", "吃到", "喝", "住", "买", "找", "订", "预订", "选", "喜欢", "用",
    "来自", "负责", "完成", "准备", "决定", "需要", "看到", "遇到", "听说", "告诉",
    "提供", "位于", "属于", "符合", "包括", "包含", "住在", "位于",
)
BEFORE_VERB = (
    "是", "有", "位于", "提供", "属于", "符合", "包括", "包含", "是否", "在哪", "在",
    "叫", "为", "可以", "能", "就", "都", "也", "还", "负责", "完成", "推荐", "喜欢",
)

ENTITY_SUFFIXES = tuple(sorted({
    "大酒店", "酒店", "饭店", "餐馆", "餐厅", "饭庄", "茶馆", "面馆", "宾馆", "旅馆",
    "公寓", "别墅", "山庄", "大厦", "广场", "花园", "公园", "博物馆", "纪念馆", "图书馆",
    "水库", "景区", "景点", "医院", "大学", "学院", "学校", "公司", "集团", "商店", "书店",
    "中心", "车站", "机场", "码头", "招待所", "店", "馆", "楼", "院", "厅", "所", "站",
    "城", "园", "山", "湖", "河", "岛", "村", "镇", "区", "市", "省", "县", "号",
    "模型", "算法", "方法", "技术", "系统", "概念", "类型", "型",
}, key=len, reverse=True))

QUERY_HEADS = tuple(sorted({
    "大酒店", "酒店", "饭店", "餐馆", "餐厅", "饭庄", "公寓", "景点", "景区", "公园",
    "博物馆", "水库", "模型", "类型", "地方", "东西", "位置", "时间", "价格", "服务",
    "要求", "菜", "饭", "面", "茶", "店", "馆", "型",
}, key=len, reverse=True))


def _clauses(text: str, protected: list[bool]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    start = 0
    for i, ch in enumerate(text):
        if protected[i]:
            continue
        is_sep = ch in CLAUSE_SEP
        if ch == "." and i > 0 and i + 1 < len(text) and text[i - 1].isdigit() and text[i + 1].isdigit():
            is_sep = False
        if is_sep:
            if i > start:
                out.append((start, i))
            start = i + 1
    if start < len(text):
        out.append((start, len(text)))
    return out


def _boundary_positions(text: str, ca: int, cb: int, protected: list[bool]) -> list[int]:
    pos = {ca, cb}
    i = ca
    while i < cb:
        if protected[i]:
            i += 1
            continue
        hit = None
        for token in BOUNDARY_TOKENS:
            end = i + len(token)
            if end <= cb and text.startswith(token, i) and not any(protected[i:end]):
                hit = token
                break
        if hit:
            pos.add(i)
            pos.add(i + len(hit))
            i += len(hit)
        else:
            i += 1
    # Common colloquial verb reduplication (V一V, e.g. 转一转 / 看一看) marks
    # the end of a preceding object or destination span.  Detect the pattern
    # structurally instead of enumerating individual verbs.
    i = ca
    while i + 2 < cb:
        if (not any(protected[i:i + 3])
                and text[i + 1] == "一" and text[i] == text[i + 2]
                and "\u4e00" <= text[i] <= "\u9fff"):
            pos.add(i)
            pos.add(i + 3)
            i += 3
        else:
            i += 1
    return sorted(pos)


def _trim_edges(text: str, a: int, b: int) -> tuple[int, int]:
    while a < b and (text[a].isspace() or text[a] in STRIP_EDGE):
        a += 1
    a = core.mention_start(text, a, b)
    while b > a and (text[b - 1].isspace() or text[b - 1] in STRIP_EDGE):
        b -= 1
    changed = True
    while changed and b > a:
        changed = False
        for tail in TRAIL_PARTICLES + ("的",):
            if text.endswith(tail, a, b):
                b -= len(tail)
                while b > a and (text[b - 1].isspace() or text[b - 1] in STRIP_EDGE):
                    b -= 1
                changed = True
                break
    return a, b


def _has_entity_suffix(surf: str) -> bool:
    s = surf.strip()
    for sep in ("(", "（"):
        if sep in s:
            base, rest = s.split(sep, 1)
            inner = rest.rsplit(")", 1)[0].rsplit("）", 1)[0]
            if any(base.endswith(x) for x in ENTITY_SUFFIXES):
                return True
            if any(inner.endswith(x) for x in ENTITY_SUFFIXES):
                return True
    return any(s.endswith(x) for x in ENTITY_SUFFIXES)


def _head_key(surf: str) -> str:
    s = surf.strip()
    base = re.split(r"[(（]", s, maxsplit=1)[0]
    for key in QUERY_HEADS:
        if base.endswith(key) or s.endswith(key):
            return key
    return base[-2:] if len(base) >= 2 else base


def _has_latin_digit(surf: str) -> bool:
    return any(ch.isascii() and (ch.isalnum()) for ch in surf)


def _starts_with_discourse(surf: str) -> bool:
    return surf.startswith((
        "为您", "给你", "给您", "推荐", "介绍", "建议", "请问", "我想", "我要", "我们",
        "你们", "他们", "她们", "可以", "能够", "这里", "那里", "然后", "但是", "不过",
    ))


def _prior_role_evidence(turns: list[dict], base_rows: list[dict], pred_turn: int,
                         role: str, *, pred=None):
    exact: set[tuple[int, int, int]] = set()
    heads: set[str] = set()
    for triple in core.history_role_rows(turns, base_rows, pred_turn, MAX_HISTORY_TURNS, pred=pred):
        if triple["role"] != role:
            continue
        sp = triple["span"]
        exact.add(tuple(int(x) for x in sp))
        s = core.surface(turns, sp).strip()
        if s:
            heads.add(_head_key(s))
    return exact, heads


def _empty_pool_context(turns: list[dict], pred: list[int], role: str) -> dict:
    """Build the same context core emits even when no candidate survived."""
    pred_turn = int(pred[0])
    text = turns[pred_turn]["text"]
    off = core.u16_offsets(text)
    pred_start_cp = off.index(pred[1]) if pred[1] in off else 0
    pred_end_cp = off.index(pred[2]) if pred[2] in off else len(text)
    inferred_type, inferred_surf, inferred_span = "missing", "", None
    chosen_occ = core.role_pronouns(text, pred_start_cp, pred_end_cp).get(role)
    if chosen_occ is not None:
        inferred_surf = chosen_occ["surf"]
        inferred_type = core.mention_type(inferred_surf)
        inferred_span = [pred_turn, off[chosen_occ["a"]], off[chosen_occ["b"]]]
    return {
        "pred": pred,
        "role": role,
        "pred_turn": pred_turn,
        "turns": turns,
        "current_speaker": turns[pred_turn]["speaker"],
        "base_span": None,
        "query_span": inferred_span,
        "mention_span": inferred_span,
        "base_surf": inferred_surf,
        "base_type": inferred_type,
        "base_conf": 0.0,
        "has_base_slot": False,
        "recovered": False,
    }


def _make_record(text: str, protected: list[bool], ca: int, cb: int, a: int, b: int) -> tuple[int, int] | None:
    if not (ca <= a < b <= cb):
        return None
    # Neither boundary generation nor trimming may cut through a title or branch.
    a, b = _trim_edges(text, a, b)
    if not (ca <= a < b <= cb):
        return None
    surf = text[a:b]
    if len(surf) < 2 or len(surf) > MAX_SPAN_U16:
        return None
    if surf in core.PURE_PRONOUN or surf in core.NON_ENTITY_DEMON:
        return None
    if not core.content_chars(surf):
        return None
    # An unmatched or crossed delimiter is never masked. Counting opening
    # and closing characters alone would accept e.g. （东区) or 《书（名》）.
    for k in range(a, b):
        if not protected[k] and (text[k] in CLAUSE_SEP or text[k] in DELIMITERS):
            return None
    off_len = len(surf.encode("utf-16-le")) // 2
    if off_len > MAX_SPAN_U16:
        return None
    return a, b


def _rank_and_augment(turns: list[dict], base_rows: list[dict], pred: list[int], role: str,
                      candidates: list[dict], ctx: dict | None = None) -> list[dict]:
    result = list(candidates)
    if ctx is None and result:
        ctx = result[0].get("ctx")
    if not isinstance(ctx, dict):
        return result
    pred_turn = int(pred[0])
    current_text = turns[pred_turn]["text"]
    current_off = core.u16_offsets(current_text)
    pred_start_cp = current_off.index(pred[1]) if pred[1] in current_off else 0
    pred_end_cp = current_off.index(pred[2]) if pred[2] in current_off else len(current_text)
    queries = core.role_pronouns(current_text, pred_start_cp, pred_end_cp)
    current_actor_pronoun = float("actor" in queries)
    current_theme_pronoun = float("theme" in queries)
    existing = {tuple(int(x) for x in it["cand"]["span"]) for it in result}
    prior_exact, prior_heads = _prior_role_evidence(turns, base_rows, pred_turn, role, pred=pred)
    current_chars = core.content_chars(current_text)
    current_speaker = turns[pred_turn]["speaker"]
    pool: dict[tuple[int, int, int], dict] = {}

    first_turn = max(0, pred_turn - MAX_HISTORY_TURNS)
    for j in range(first_turn, pred_turn):
        text = turns[j]["text"]
        off = core.u16_offsets(text)
        protected = core.protected_mask(text)
        prior_pronouns = core.pronoun_occurrences(text)
        prior_has_pronoun = float(bool(prior_pronouns))
        prior_has_resolvable_pronoun = float(any(
            occ["surf"] in core.THIRD or occ["surf"] in core.THING for occ in prior_pronouns
        ))
        clauses = _clauses(text, protected)
        clause_starts = set()
        for ca0, cb0 in clauses:
            ca, _ = _trim_edges(text, ca0, cb0)
            clause_starts.add(ca)
        for ca0, cb0 in clauses:
            ca, cb = _trim_edges(text, ca0, cb0)
            if cb - ca < 2:
                continue
            positions = _boundary_positions(text, ca, cb, protected)
            for ia, a0 in enumerate(positions):
                for b0 in positions[ia + 1:]:
                    trimmed = _make_record(text, protected, ca, cb, a0, b0)
                    if trimmed is None:
                        continue
                    a, b = trimmed
                    u16a, u16b = off[a], off[b]
                    if u16a >= u16b or u16b - u16a > MAX_SPAN_U16:
                        continue
                    span = [j, u16a, u16b]
                    key = tuple(span)
                    if key in existing:
                        continue
                    surf = text[a:b]
                    prefix = text[ca:a].rstrip()
                    suffix = text[b:cb].lstrip()
                    # 买了 + 老师推荐的《…》 starts after the aspect marker.
                    # Keep that boundary competitive with 了老师… in a full pool.
                    verb_prefix = prefix
                    if protected[b - 1] and prefix.endswith(("了", "过", "着")):
                        verb_prefix = prefix[:-1]
                    after_recommend = verb_prefix.endswith(STRONG_RECOMMEND)
                    after_copula = any(prefix.endswith(t) for t in STRONG_COPULA)
                    after_action = verb_prefix.endswith(STRONG_ACTION)
                    after_modifier = bool(prefix) and prefix.endswith(("的", "个", "家", "间", "位", "只", "条", "份", "种", "款"))
                    after_de_object = False
                    if prefix.endswith("的"):
                        stem = prefix[:-1].rstrip()
                        after_de_object = any(stem.endswith(t) for t in STRONG_ACTION + STRONG_COPULA)
                    before_verb = any(suffix.startswith(t) for t in BEFORE_VERB)
                    clause_initial = a == ca or a in clause_starts
                    entity_suffix = _has_entity_suffix(surf)
                    parenthetical = ("(" in surf or "（" in surf) and (")" in surf or "）" in surf)
                    title_alias = surf.startswith(("名叫", "名为", "叫做", "叫作", "称为")) or "名叫" in surf
                    has_latin = _has_latin_digit(surf)
                    subject_like = before_verb and not after_recommend and not after_copula and not after_action
                    head = _head_key(surf)
                    head_match = bool(head and head in current_text)
                    cand_chars = core.content_chars(surf)
                    overlap = (len(cand_chars & current_chars) / len(cand_chars)) if cand_chars else 0.0
                    prior_exact_flag = 1.0 if key in prior_exact else 0.0
                    prior_head = 1.0 if head in prior_heads else 0.0
                    dist = pred_turn - j
                    recency = max(0.0, 1.0 - 0.22 * (dist - 1))
                    same_speaker = 1.0 if turns[j]["speaker"] == current_speaker else 0.0
                    score = recency * 1.15
                    if after_recommend:
                        score += 3.1
                    elif after_copula:
                        score += 2.45
                    elif after_action:
                        score += 2.75
                    elif after_de_object:
                        score += 2.75
                    elif after_modifier:
                        score += 0.75
                    if before_verb:
                        score += 1.15
                    if entity_suffix:
                        score += 2.0
                    if title_alias:
                        score += 2.2
                    if parenthetical and entity_suffix:
                        score += 0.8
                    if clause_initial:
                        score += 0.85
                    if 3 <= len(surf) <= 24:
                        score += 0.35
                    if head_match:
                        score += 1.1
                    score += min(0.9, overlap * 1.2)
                    if prior_exact_flag:
                        score += 2.25
                    if prior_head:
                        score += 0.35
                    if has_latin and (entity_suffix or parenthetical):
                        score += 0.45
                    if _starts_with_discourse(surf):
                        score -= 1.3
                    if len(surf) > 24:
                        score -= 0.25
                    if subject_like:
                        score += 0.35
                    if not (after_recommend or after_copula or after_action or after_de_object or after_modifier or before_verb or entity_suffix or clause_initial):
                        score -= 0.9
                    rec = pool.get(key)
                    if rec is None:
                        rec = {"span": span, "surface": surf, "turn": j, "a": a, "b": b,
                               "score": score, "recency": recency, "dist": dist,
                               "after_recommend": after_recommend, "after_copula": after_copula,
                               "after_action": after_action, "after_de_object": after_de_object,
                               "after_modifier": after_modifier,
                               "before_verb": before_verb, "clause_initial": clause_initial,
                               "entity_suffix": entity_suffix, "parenthetical": parenthetical,
                               "title_alias": title_alias, "latin": has_latin,
                               "subject_like": subject_like, "head_match": head_match,
                               "overlap": overlap, "prior_exact": prior_exact_flag,
                               "prior_head": prior_head, "same_speaker": same_speaker,
                               "prior_has_pronoun": prior_has_pronoun,
                               "prior_has_resolvable_pronoun": prior_has_resolvable_pronoun}
                        pool[key] = rec
                    else:
                        # Same span reached through equivalent boundary pairs.
                        rec["score"] = max(rec["score"], score)
                        for flag, value in (
                            ("after_recommend", after_recommend), ("after_copula", after_copula),
                            ("after_action", after_action), ("after_de_object", after_de_object),
                            ("after_modifier", after_modifier),
                            ("before_verb", before_verb), ("clause_initial", clause_initial),
                            ("entity_suffix", entity_suffix), ("parenthetical", parenthetical),
                            ("title_alias", title_alias), ("latin", has_latin),
                            ("subject_like", subject_like), ("head_match", head_match),
                            ("prior_has_pronoun", prior_has_pronoun),
                            ("prior_has_resolvable_pronoun", prior_has_resolvable_pronoun),
                        ):
                            rec[flag] = rec[flag] or value
    ordered = sorted(pool.values(), key=lambda r: (-r["score"], -r["turn"], r["a"], r["b"], r["surface"]))[:MAX_NEW]
    for rec in ordered:
        span = rec["span"]
        surf = rec["surface"]
        kinds = set()
        if rec["clause_initial"] and rec["before_verb"]:
            kinds.add("hist_prefix")
        elif rec["after_recommend"] or rec["after_copula"] or rec["after_action"]:
            kinds.add("hist_object")
        else:
            kinds.add("hist_chunk")
        cand = {
            "span": [int(x) for x in span],
            "from_base": 0.0,
            "role_actor": 0.0,
            "role_theme": 0.0,
            "base_conf": 0.0,
            "base_source": 0.0,
            "score": float(rec["score"]),
            "kinds": kinds,
            "source_score": float(max(0.0, min(1.0, rec["score"] / 7.0))),
            "clause_initial": 1.0 if rec["clause_initial"] else 0.0,
            "is_history": 1.0,
            "is_current": 0.0,
            "is_pronoun_proposal": 0.0,
            "m88_turn_distance": float(rec["dist"]),
            "m88_recency": float(rec["recency"]),
            "m88_is_prev_turn": 1.0 if rec["dist"] == 1 else 0.0,
            "m88_same_speaker": float(rec["same_speaker"]),
            "m88_speaker_switch": 1.0 - float(rec["same_speaker"]),
            "m88_surface_chars": float(len(surf)),
            "m88_surface_len_norm": float(min(1.0, len(surf) / 16.0)),
            "m88_clause_initial": 1.0 if rec["clause_initial"] else 0.0,
            "m88_after_recommend": 1.0 if rec["after_recommend"] else 0.0,
            "m88_after_copula": 1.0 if rec["after_copula"] else 0.0,
            "m88_after_action": 1.0 if rec["after_action"] else 0.0,
            "m88_after_de_object": 1.0 if rec["after_de_object"] else 0.0,
            "m88_after_modifier": 1.0 if rec["after_modifier"] else 0.0,
            "m88_before_verb": 1.0 if rec["before_verb"] else 0.0,
            "m88_entity_suffix": 1.0 if rec["entity_suffix"] else 0.0,
            "m88_parenthetical_branch": 1.0 if rec["parenthetical"] else 0.0,
            "m88_title_alias": 1.0 if rec["title_alias"] else 0.0,
            "m88_latin_or_digit": 1.0 if rec["latin"] else 0.0,
            "m88_subject_like": 1.0 if rec["subject_like"] else 0.0,
            "m88_query_head_match": 1.0 if rec["head_match"] else 0.0,
            "m88_current_char_overlap": float(rec["overlap"]),
            "m88_prior_role_exact": float(rec["prior_exact"]),
            "m88_prior_surface_head": float(rec["prior_head"]),
            "m88_current_actor_pronoun": current_actor_pronoun,
            "m88_current_theme_pronoun": current_theme_pronoun,
            "m88_prior_turn_pronoun": float(rec["prior_has_pronoun"]),
            "m88_prior_turn_resolvable_pronoun": float(rec["prior_has_resolvable_pronoun"]),
            "m88_salience": float(rec["score"]),
        }
        for k, v in cand.items():
            if k.startswith("m88_"):
                assert isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        result.append({"cand": cand, "ctx": ctx})
    return result


def augment(turns: list[dict], base_rows: list[dict], pred: list[int], role: str,
            candidates: list[dict]) -> list[dict]:
    """Return original slot candidates plus bounded causal historical proposals."""
    original = list(candidates) if isinstance(candidates, list) else []
    if role not in ("actor", "theme") or not core.valid_span(turns, pred):
        return original
    try:
        pred_i = [int(x) for x in pred]
    except (TypeError, ValueError):
        return original
    if not isinstance(base_rows, list):
        base_rows = []
    try:
        ctx = original[0].get("ctx") if original else _empty_pool_context(turns, pred_i, role)
        return _rank_and_augment(turns, base_rows, pred_i, role, original, ctx)
    except (IndexError, KeyError, TypeError, ValueError):
        # Malformed auxiliary inputs must never destroy the original pool.
        return original

