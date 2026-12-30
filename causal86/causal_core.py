"""Shared structural text/span/candidate utilities for S86 rank86.

Pure stdlib.  All spans use [turn, start, end] UTF-16 half-open offsets,
matching lab85/predict85.py and V70/V73 annotations.
"""
from __future__ import annotations

import math
import re

PUNCT = set("，。！？；：,.!?;:\n\r\t “”\"'‘’()（）【】[]《》<>")
LEFT_STOP = set("把被将给对向从到了着过是有让使叫不没会要能可以已经刚刚才随后然后再又还就才都也都很最更真太挺假如若虽因所为但而且或并及与和")
RIGHT_TRIM = set("，。！？；：,.!?;:\n\r\t “”\"'‘’()（）【】[]《》<>了吗呢吧啊呀")

PRONOUN_FIRST = {"我", "我们", "咱", "咱们", "自己"}
PRONOUN_SECOND = {"你", "您", "你们"}
PRONOUN_THIRD = {"他", "她", "他们", "她们", "其", "对方", "前者", "后者",
                 "这人", "那人", "这个人", "那个人", "这位", "那位"}
PRONOUN_THING = {"它", "它们"}
PURE_PRONOUN = PRONOUN_FIRST | PRONOUN_SECOND | PRONOUN_THIRD | PRONOUN_THING
NON_ENTITY_DEMON = {"这样", "那样", "这么", "那么", "这时", "那时", "此时",
                    "这里", "那里", "这儿", "那儿", "这次", "那次", "这些",
                    "那些", "这种", "那种", "这边", "那边", "这么样", "怎么样"}
CLASSIFIERS = set("本领张个件位条把辆间座份些种块根台部页只门盏杯双对片支条件套堆群批")
NUMERALS = set("一二两三四五六七八九十几半每某")
CONTENT_SKIP = PUNCT | PURE_PRONOUN | CLASSIFIERS | NUMERALS | set("的了吧着过在上下里中外的和与及对向从到把被将给是有个这那该此其")

BOUNDARY_RE = re.compile(
    r"[，。！？；：,.!?;:\n\r\t “”\"'‘’()（）【】\[\]《》<> ]+"
    r"|把|被|将|给|对|向|从|到|了|着|过|是|有|让|使|叫|不|没|没有|会|要|能|可以|"
    r"已经|刚|刚才|随后|然后|再|又|还|就|才|都|也|很|最|更|真|太|挺|有点|怎么|如何|为什么|"
    r"哪儿|哪里|什么|谁|哪|和|与|及|并|而|但|因为|如果|要是|假如|虽然|所以|但是|而且|或者|在"
)


def u16_offsets(text: str) -> list[int]:
    out = [0]
    for ch in text:
        out.append(out[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return out


def slice_u16(text: str, start: int, end: int) -> str:
    raw = text.encode("utf-16-le")
    return raw[2 * start:2 * end].decode("utf-16-le")


def surface(turns: list[dict], span: list[int]) -> str:
    t, a, b = int(span[0]), int(span[1]), int(span[2])
    if not (0 <= t < len(turns)):
        return ""
    text = turns[t]["text"]
    n = len(text.encode("utf-16-le")) // 2
    if not (0 <= a < b <= n):
        return ""
    return slice_u16(text, a, b)


def valid_span(turns: list[dict], span) -> bool:
    if not isinstance(span, (list, tuple)) or len(span) != 3:
        return False
    try:
        t, a, b = int(span[0]), int(span[1]), int(span[2])
    except (TypeError, ValueError):
        return False
    if not (0 <= t < len(turns)):
        return False
    n = len(turns[t]["text"].encode("utf-16-le")) // 2
    return 0 <= a < b <= n


def mention_type(surf: str) -> str:
    s = surf.strip()
    if s in PRONOUN_FIRST:
        return "first_person"
    if s in PRONOUN_SECOND:
        return "second_person"
    if s in PRONOUN_THIRD:
        return "third_person"
    if s in PRONOUN_THING:
        return "thing_pronoun"
    if len(s) >= 2 and s[0] in "这那该此" and s not in NON_ENTITY_DEMON:
        return "demonstrative"
    return "explicit"


def classifier_of(s: str):
    s = s.strip()
    i = 0
    if i < len(s) and s[i] in "这那该此":
        i += 1
    while i < len(s) and (s[i] in NUMERALS or s[i] in "0156789"):
        i += 1
    if i < len(s) and s[i] in CLASSIFIERS:
        return s[i]
    # demonstrative without numeral: e.g. 这本书 -> classifier at index 1
    if len(s) >= 2 and s[0] in "这那该此" and s[1] in CLASSIFIERS:
        return s[1]
    for ch in s[:4]:
        if ch in CLASSIFIERS:
            return ch
    return None


def content_chars(s: str) -> set[str]:
    return {ch for ch in s if ch not in CONTENT_SKIP and ("\u4e00" <= ch <= "\u9fff" or ch.isalnum())}


def expand_left(text: str, start_u16: int, end_u16: int, max_chars: int = 10):
    offsets = u16_offsets(text)
    try:
        cp = offsets.index(start_u16)
    except ValueError:
        return start_u16, end_u16
    left = cp
    moved = 0
    while left > 0 and moved < max_chars:
        ch = text[left - 1]
        if ch.isspace() or ch in PUNCT or ch in LEFT_STOP:
            break
        left -= 1
        moved += 1
    return offsets[left], end_u16


def should_expand(surf: str) -> bool:
    s = surf.strip()
    return 2 <= len(s) <= 4 and mention_type(s) == "explicit"


def structural_chunks(turns: list[dict], turn: int, text: str) -> list[dict]:
    """Generic clause/chunk mentions; fallback when upstream has no prior spans."""
    offsets = u16_offsets(text)
    out: dict[tuple, dict] = {}

    def add(a_cp: int, b_cp: int, score: float = 0.35):
        while a_cp < b_cp and (text[a_cp].isspace() or text[a_cp] in PUNCT):
            a_cp += 1
        while b_cp > a_cp and (text[b_cp - 1].isspace() or text[b_cp - 1] in PUNCT):
            b_cp -= 1
        if a_cp >= b_cp:
            return
        piece = text[a_cp:b_cp]
        stripped = piece.strip()
        if len(stripped) < 2 or len(piece) > 24 or stripped in PURE_PRONOUN:
            return
        if stripped[0] in "上下里中内外前后" and len(stripped) <= 8:
            return
        key = (turn, offsets[a_cp], offsets[b_cp])
        old = out.get(key)
        if old is None or score > old["score"]:
            out[key] = {"span": list(key), "score": score, "source": "struct"}

    pos = 0
    for m in BOUNDARY_RE.finditer(text):
        if m.start() > pos:
            a_cp, b_cp = pos, m.start()
            add(a_cp, b_cp)
            piece = text[a_cp:b_cp].strip()
            if len(piece) > 2:
                # short subject prefix (e.g. name + time adverb without boundary)
                lead = 0
                while lead < len(piece) and piece[lead].isspace():
                    lead += 1
                add(a_cp + lead, a_cp + lead + 2, 0.28)
                if "的" in piece:
                    k = piece.rfind("的")
                    if k + 1 < len(piece):
                        add(a_cp + k + 1, b_cp, 0.32)
        pos = m.end()
    if pos < len(text):
        add(pos, len(text))
    return sorted(out.values(), key=lambda x: (x["span"][1], -len(x["span"])))[:24]


def post_predicate_span(turns: list[dict], turn: int, pred_span) -> list[int] | None:
    if not valid_span(turns, pred_span):
        return None
    if int(pred_span[0]) != turn:
        return None
    text = turns[turn]["text"]
    offsets = u16_offsets(text)
    if pred_span[2] not in offsets:
        return None
    cp = offsets.index(pred_span[2])
    n = len(text)
    # skip whitespace and aspect particles immediately after the predicate
    while cp < n and (text[cp].isspace() or text[cp] in "了着过掉完"):
        cp += 1
    if cp >= n or text[cp] in PUNCT:
        return None
    start = cp
    while cp < n and text[cp] not in PUNCT and text[cp] not in "，。！？；,.!?;:\n\r\t":
        # stop before a new coordinated clause
        if text[cp] in "再又还也就都" and cp > start:
            break
        cp += 1
    while cp > start and (text[cp - 1].isspace() or text[cp - 1] in RIGHT_TRIM or text[cp - 1] in "后时前"):
        cp -= 1
    if cp <= start:
        return None
    piece = text[start:cp]
    if len(piece) > 24 or piece in PURE_PRONOUN:
        return None
    return [turn, offsets[start], offsets[cp]]


def _add_cand(pool: dict, span, role=None, conf=0.0, source="base", score=0.0):
    key = tuple(int(x) for x in span)
    c = pool.get(key)
    if c is None:
        c = {"span": list(key), "role_actor": 0.0, "role_theme": 0.0,
             "base_conf": 0.0, "from_base": 0.0, "from_struct": 0.0,
             "source_score": 0.0}
        pool[key] = c
    if role == "actor":
        c["role_actor"] = max(c["role_actor"], float(conf))
    elif role == "theme":
        c["role_theme"] = max(c["role_theme"], float(conf))
    if source == "base":
        c["from_base"] = 1.0
        c["base_conf"] = max(c["base_conf"], float(conf))
    elif source == "struct":
        c["from_struct"] = 1.0
    c["source_score"] = max(c["source_score"], float(score))
    return c


def history_mentions(turns: list[dict], base_rows: list[dict], pred_turn: int,
                     max_turns: int = 4) -> list[dict]:
    """Collect prior-turn mention candidates from upstream spans and fallback chunks."""
    pool: dict[tuple, dict] = {}
    first = max(0, pred_turn - max_turns)
    # 1) upstream spans that land in prior turns (any predicate turn)
    for triple in base_rows:
        if not isinstance(triple, dict):
            continue
        pr = triple.get("predicate")
        # Causal guard: ignore any base triple whose predicate is not in the
        # past or current turn. Without this, a future-predicate triple whose
        # historical span points back to an earlier turn leaks future
        # information into the early-turn ranking.
        if not valid_span(turns, pr):
            continue
        if int(pr[0]) > pred_turn:
            continue
        sp = triple.get("span")
        if not valid_span(turns, sp):
            continue
        t = int(sp[0])
        if first <= t < pred_turn:
            role = triple.get("role")
            if role not in ("actor", "theme"):
                role = None
            try:
                conf = float(triple.get("confidence", 0.5))
            except (TypeError, ValueError):
                conf = 0.5
            if not math.isfinite(conf):
                conf = 0.5
            conf = max(0.0, min(1.0, conf))
            _add_cand(pool, sp, role=role,
                      conf=conf, source="base",
                      score=conf)
    # 2) structural fallback chunks for prior turns (always added with lower score)
    for j in range(first, pred_turn):
        text = turns[j]["text"]
        base_here = [c for c in pool.values() if c["span"][0] == j and c["from_base"]]
        # keep fallback available even with base spans (for missing NP candidates)
        for chunk in structural_chunks(turns, j, text):
            _add_cand(pool, chunk["span"], role=None, conf=0.0, source="struct",
                      score=chunk["score"])
    # include expanded forms of base spans in their own source turn
    extra = []
    for c in list(pool.values()):
        if c["from_base"] and c["span"][0] < pred_turn:
            j = c["span"][0]
            text = turns[j]["text"]
            if should_expand(surface(turns, c["span"])):
                a, b = expand_left(text, c["span"][1], c["span"][2])
                if [j, a, b] != c["span"] and valid_span(turns, [j, a, b]):
                    extra.append(([j, a, b], c))
    for span, c in extra:
        nc = _add_cand(pool, span, role=None, conf=0.0, source="base", score=c["base_conf"])
        nc["role_actor"] = max(nc["role_actor"], c["role_actor"])
        nc["role_theme"] = max(nc["role_theme"], c["role_theme"])
        nc["base_conf"] = max(nc["base_conf"], c["base_conf"])
    # filter: pure first/second person or pure third pronoun chunks are not antecedents
    out = []
    for c in pool.values():
        surf = surface(turns, c["span"]).strip()
        if not surf or surf in PURE_PRONOUN or surf in NON_ENTITY_DEMON:
            continue
        if len(surf) > 32:
            continue
        out.append(c)
    # rank salience: from_base, role prior, recency, source score
    def sal(c):
        return (c["from_base"], max(c["role_actor"], c["role_theme"]),
                c["source_score"], c["span"][0], -abs(c["span"][2] - c["span"][1]))
    out.sort(key=sal, reverse=True)
    return out[:24]


def build_candidates(turns: list[dict], base_rows: list[dict], triple: dict):
    """Return candidate list for one upstream role slot, structural and causal."""
    pred = triple.get("predicate")
    role = triple.get("role")
    base_span = triple.get("span")
    if role not in ("actor", "theme") or not valid_span(turns, pred) or not valid_span(turns, base_span):
        return []
    pred_turn = int(pred[0])
    pool: dict[tuple, dict] = {}
    bkey = tuple(int(x) for x in base_span)
    _add_cand(pool, bkey, role=role, conf=float(triple.get("confidence", 0.5)),
              source="base", score=1.0)
    for c in pool.values():
        c["is_base"] = 1.0

    # Expanded base form in its own turn (still same-turn edit if base is current)
    bt = int(base_span[0])
    if 0 <= bt < len(turns) and should_expand(surface(turns, base_span)):
        text_b = turns[bt]["text"]
        a, b = expand_left(text_b, int(base_span[1]), int(base_span[2]))
        if [bt, a, b] != list(bkey) and valid_span(turns, [bt, a, b]):
            c = _add_cand(pool, [bt, a, b], role=role, conf=float(triple.get("confidence", 0.5)), source="base", score=1.0)
            c["is_expanded"] = 1.0

    base_surf = surface(turns, base_span)
    btype = mention_type(base_surf)
    # Current-turn text
    cur_text = turns[pred_turn]["text"]
    cur_struct = structural_chunks(turns, pred_turn, cur_text)

    # Historical candidates only for referential mentions or already-historical spans.
    if btype in ("third_person", "thing_pronoun", "demonstrative") or bt < pred_turn:
        hist_all = history_mentions(turns, base_rows, pred_turn)
        if role == "actor":
            compatible = [c for c in hist_all if c["role_actor"] > 0]
        else:
            compatible = [c for c in hist_all if c["role_theme"] > 0]
        if compatible:
            # prefer same-role antecedents; keep unknown-role chunks as fallback negatives
            hist_use = compatible + [c for c in hist_all if c["role_actor"] == 0 and c["role_theme"] == 0]
        else:
            hist_use = hist_all
        for c in hist_use:
            nc = _add_cand(pool, c["span"], role=None, conf=0.0, source="base" if c["from_base"] else "struct",
                           score=c["source_score"])
            nc["role_actor"] = max(nc["role_actor"], c["role_actor"])
            nc["role_theme"] = max(nc["role_theme"], c["role_theme"])
            nc["base_conf"] = max(nc["base_conf"], c["base_conf"])
            nc["is_history"] = 1.0
            nc.setdefault("from_history", 1.0)

    # Structural current-turn candidates
    if role == "theme" and not (bt == pred_turn and btype == "explicit"):
        pspan = post_predicate_span(turns, pred_turn, pred)
        if pspan is not None:
            c = _add_cand(pool, pspan, role=None, conf=0.0, source="struct", score=0.55)
            c["is_structural_current"] = 1.0
    # current-turn structural fallback is limited to the immediate post-predicate
    # object span for theme; broader clause chunks were error-prone without POS.

    cands = list(pool.values())
    # stable deterministic ordering; cap total for bounded latency
    cands.sort(key=lambda c: (c.get("is_base", 0), c.get("is_expanded", 0),
                              c.get("is_structural_current", 0), c.get("is_history", 0),
                              c.get("from_base", 0), c["span"][0], -c["span"][1]))
    cands = cands[:28]
    ctx = {
        "pred": [int(x) for x in pred],
        "role": role,
        "base_span": list(bkey),
        "base_surf": base_surf,
        "base_type": btype,
        "base_conf": float(triple.get("confidence", 0.5)),
        "pred_turn": pred_turn,
        "turns": turns,
        "current_speaker": turns[pred_turn]["speaker"],
    }
    return [{"cand": c, "ctx": ctx} for c in cands]


def featurize_link(item: dict) -> dict[str, float]:
    c = item["cand"]
    ctx = item["ctx"]
    turns = ctx["turns"]
    pred = ctx["pred"]
    pred_turn = ctx["pred_turn"]
    role = ctx["role"]
    base_span = ctx["base_span"]
    base_surf = ctx["base_surf"]
    btype = ctx["base_type"]
    span = c["span"]
    surf = surface(turns, span)
    ctype = mention_type(surf)
    is_history = 1.0 if span[0] < pred_turn else 0.0
    same_turn = 1.0 if span[0] == pred_turn else 0.0
    li = {}

    def add(k, v):
        li[k] = li.get(k, 0.0) + float(v)

    add("bias", 1.0)
    add("is_base", c.get("is_base", 0.0))
    add("is_expanded", c.get("is_expanded", 0.0))
    add("is_structural_current", c.get("is_structural_current", 0.0))
    add("is_history", is_history)
    add("same_turn", same_turn)
    add("from_base_prior", c.get("from_base", 0.0))
    add("from_struct", c.get("from_struct", 0.0))
    add("role_is_actor", 1.0 if role == "actor" else 0.0)
    add("role_is_theme", 1.0 if role == "theme" else 0.0)
    add("cand_role_actor", c.get("role_actor", 0.0))
    add("cand_role_theme", c.get("role_theme", 0.0))
    add("cand_role_has_actor", 1.0 if c.get("role_actor", 0.0) > 0 else 0.0)
    add("cand_role_has_theme", 1.0 if c.get("role_theme", 0.0) > 0 else 0.0)
    add("cand_conf", c.get("base_conf", 0.0))
    dist = pred_turn - span[0] if span[0] < pred_turn else 0
    add("turn_distance", min(4, max(0, dist)) / 4.0)
    add("most_recent_turn", 1.0 if dist == 1 else 0.0)
    if is_history:
        src_speaker = turns[span[0]]["speaker"]
        add("same_speaker", 1.0 if src_speaker == ctx["current_speaker"] else 0.0)
        add("speaker_switch", 1.0 if src_speaker != ctx["current_speaker"] else 0.0)
    else:
        add("same_speaker", 1.0 if same_turn else 0.0)
    add("base_conf", ctx["base_conf"])
    add("base_conf_low", 1.0 if ctx["base_conf"] < 0.5 else 0.0)
    for k in ("first_person", "second_person", "third_person", "thing_pronoun", "demonstrative", "explicit"):
        add("btype_" + k, 1.0 if btype == k else 0.0)
    for k in ("first_person", "second_person", "third_person", "thing_pronoun", "demonstrative", "explicit"):
        add("ctype_" + k, 1.0 if ctype == k else 0.0)
    # interactions
    add("third_x_history", (1.0 if btype == "third_person" else 0.0) * is_history)
    add("third_x_same", (1.0 if btype == "third_person" else 0.0) * same_turn)
    add("thing_x_history", (1.0 if btype == "thing_pronoun" else 0.0) * is_history)
    add("thing_x_same", (1.0 if btype == "thing_pronoun" else 0.0) * same_turn)
    add("demon_x_history", (1.0 if btype == "demonstrative" else 0.0) * is_history)
    add("demon_x_same", (1.0 if btype == "demonstrative" else 0.0) * same_turn)
    add("actor_x_cand_actor", (1.0 if role == "actor" else 0.0) * (1.0 if c.get("role_actor", 0) > 0 else 0.0))
    add("theme_x_cand_theme", (1.0 if role == "theme" else 0.0) * (1.0 if c.get("role_theme", 0) > 0 else 0.0))
    # lexical / structural overlap
    if span == base_span:
        add("same_span", 1.0)
    if surf and base_surf and surf == base_surf and span[:1] != base_span[:1]:
        add("exact_surface_history", 1.0)
    bc = content_chars(base_surf)
    cc = content_chars(surf)
    if bc:
        overlap = len(bc & cc) / len(bc)
        add("content_overlap", overlap)
        ordered = [ch for ch in base_surf if ch in bc]
        add("head_match", 1.0 if ordered and ordered[-1] in cc else 0.0)
    else:
        add("content_overlap", 0.0)
        add("head_match", 0.0)
    # bigram overlap
    def bigrams(s):
        s = "".join(ch for ch in s if ch not in PUNCT and not ch.isspace())
        return {s[i:i + 2] for i in range(max(0, len(s) - 1))} if len(s) >= 2 else set()
    bg1, bg2 = bigrams(base_surf), bigrams(surf)
    if bg1 or bg2:
        add("bigram_jaccard", len(bg1 & bg2) / max(1, len(bg1 | bg2)))
    bcl = classifier_of(base_surf)
    ccl = classifier_of(surf)
    add("classifier_base", 1.0 if bcl else 0.0)
    add("classifier_match", 1.0 if bcl and ccl and bcl == ccl else 0.0)
    add("classifier_mismatch", 1.0 if bcl and ccl and bcl != ccl else 0.0)
    add("cand_starts_demonstrative", 1.0 if surf.strip()[:1] in "这那该此" else 0.0)
    # candidate position within its source turn
    if 0 <= span[0] < len(turns):
        stext = turns[span[0]]["text"]
        total = max(1, len(stext.encode("utf-16-le")) // 2)
        add("cand_position", min(1.0, span[1] / total))
        before = stext.encode("utf-16-le")[:2 * span[1]].decode("utf-16-le", "ignore")
        add("cand_sentence_initial", 1.0 if not before or before[-1] in PUNCT else 0.0)
        add("cand_after_ba", 1.0 if before[-1:] in "把被将" else 0.0)
    # predicate position plausibility
    add("violates_actor_before_pred", 1.0 if role == "actor" and same_turn and span[2] > pred[1] else 0.0)
    add("violates_theme_after_pred", 1.0 if role == "theme" and same_turn and span[1] < pred[2] else 0.0)
    return li


LINK_FEATURES = None  # populated by model file


def featurize_accept(ctx: dict, scored: list[dict], best_idx: int) -> dict[str, float]:
    """Slot-level NULL/accept features; before and after candidate link scores."""
    turns = ctx["turns"]
    pred = ctx["pred"]
    pred_turn = ctx["pred_turn"]
    role = ctx["role"]
    base_span = ctx["base_span"]
    btype = ctx["base_type"]
    base_conf = float(ctx["base_conf"])
    li: dict[str, float] = {}

    def add(k, v):
        li[k] = li.get(k, 0.0) + float(v)

    add("bias", 1.0)
    add("base_conf", base_conf)
    add("base_conf_sq", base_conf * base_conf)
    add("base_conf_low", 1.0 if base_conf < 0.5 else 0.0)
    add("role_is_actor", 1.0 if role == "actor" else 0.0)
    add("role_is_theme", 1.0 if role == "theme" else 0.0)
    for k in ("first_person", "second_person", "third_person", "thing_pronoun", "demonstrative", "explicit"):
        add("btype_" + k, 1.0 if btype == k else 0.0)
    n = len(scored)
    add("n_candidates_log", math.log1p(max(0, n)) / 4.0)
    if not scored:
        add("no_candidates", 1.0)
        add("best_link_logit", -4.0)
        add("best_link_prob", 0.0)
        add("margin_logit", 0.0)
        add("has_history_candidates", 0.0)
        return li
    best = scored[best_idx]
    logits = sorted((x["logit"] for x in scored), reverse=True)
    b_logit = float(best["logit"])
    second = float(logits[1]) if len(logits) > 1 else b_logit - 4.0
    add("best_link_logit", b_logit)
    add("best_link_prob", float(best["prob"]))
    add("margin_logit", max(-4.0, min(4.0, b_logit - second)))
    c = best["cand"]
    add("best_is_base", c.get("is_base", 0.0))
    add("best_is_history", c.get("is_history", 0.0))
    add("best_is_expanded", c.get("is_expanded", 0.0))
    add("best_is_structural_current", c.get("is_structural_current", 0.0))
    add("best_from_base_prior", c.get("from_base", 0.0))
    add("best_role_actor_prior", c.get("role_actor", 0.0))
    add("best_role_theme_prior", c.get("role_theme", 0.0))
    add("best_same_turn", 1.0 if c["span"][0] == pred_turn else 0.0)
    align = (role == "actor" and c.get("role_actor", 0) > 0) or (role == "theme" and c.get("role_theme", 0) > 0)
    add("best_role_prior_alignment", 1.0 if align else 0.0)
    add("has_history_candidates", 1.0 if any(x["cand"].get("is_history", 0) for x in scored) else 0.0)
    add("actor_x_best_base", (1.0 if role == "actor" else 0.0) * c.get("is_base", 0.0))
    add("theme_x_best_base", (1.0 if role == "theme" else 0.0) * c.get("is_base", 0.0))
    add("third_x_best_same", (1.0 if btype == "third_person" else 0.0) * (1.0 if c["span"][0] == pred_turn else 0.0))
    add("demon_x_best_same", (1.0 if btype == "demonstrative" else 0.0) * (1.0 if c["span"][0] == pred_turn else 0.0))
    add("third_x_best_history", (1.0 if btype == "third_person" else 0.0) * c.get("is_history", 0.0))
    add("demon_x_best_history", (1.0 if btype == "demonstrative" else 0.0) * c.get("is_history", 0.0))
    add("pred_len_log", math.log1p(max(0, pred[2] - pred[1])) / 3.0)
    add("base_same_turn", 1.0 if base_span[0] == pred_turn else 0.0)
    add("base_is_history", 1.0 if base_span[0] < pred_turn else 0.0)
    sp = c["span"]
    if sp[0] == pred_turn:
        add("best_actor_before_pred", 1.0 if role == "actor" and sp[2] <= pred[1] else 0.0)
        add("best_theme_after_pred", 1.0 if role == "theme" and sp[1] >= pred[2] else 0.0)
        add("best_violates_order", 1.0 if (role == "actor" and sp[2] > pred[1]) or (role == "theme" and sp[1] < pred[2]) else 0.0)
    else:
        add("best_actor_before_pred", 1.0 if role == "actor" else 0.0)
        add("best_theme_after_pred", 1.0 if role == "theme" else 0.0)
        add("best_violates_order", 0.0)
    return li
