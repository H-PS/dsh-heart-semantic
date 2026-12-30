"""link87 core: causal mention proposal, source features, recovery and scoring.

All spans are [turn, start, end] zero-based UTF-16 half-open offsets.
Runtime is pure stdlib; training imports only offline sklearn/numpy.
"""
from __future__ import annotations

from functools import partial
import math
import re

PUNCT = set("，。！？；：,.!?;:\n\r\t “”\"'‘’()（）【】[]《》<>")
RIGHT_TRIM = set("，。！？；：,.!?;:\n\r\t “”\"'‘’()（）【】[]《》<>了吗呢吧啊呀嘛哦哇")
PURE_PRONOUN = {"我", "我们", "咱", "咱们", "自己", "你", "您", "你们",
                "他", "她", "他们", "她们", "其", "对方", "前者", "后者",
                "这人", "那人", "这个人", "那个人", "这位", "那位", "它", "它们"}
THIRD = {"他", "她", "他们", "她们", "其", "对方", "前者", "后者", "这人", "那人", "这个人", "那个人", "这位", "那位"}
THING = {"它", "它们"}
FIRST = {"我", "我们", "咱", "咱们", "自己"}
SECOND = {"你", "您", "你们"}
NON_ENTITY_DEMON = {"这样", "那样", "这么", "那么", "这时", "那时", "此时",
                    "这里", "那里", "这儿", "那儿", "这次", "那次", "这些",
                    "那些", "这种", "那种", "这边", "那边", "这么样", "怎么样"}
CLASSIFIERS = set("本领张个件位条把辆间座份些种块根台部页只门盏杯双对片支条件套堆群批")
NUMERALS = set("一二两三四五六七八九十几半每某")
CONTENT_SKIP = PUNCT | PURE_PRONOUN | CLASSIFIERS | NUMERALS | set("的了吧着过在上下里中外的和与及对向从到把被将给是有个这那该此其")
PRONOUN_RE = re.compile("|".join(sorted((re.escape(x) for x in PURE_PRONOUN), key=len, reverse=True)))

ADVERBS = sorted(["还是", "一直", "已经", "刚才", "刚刚", "马上", "立刻", "赶紧", "终于", "突然", "忽然", "正在", "没有", "不会", "不能", "不要", "不用", "可以", "应该", "可能", "必须", "一定", "根本", "实在", "确实", "其实", "当然", "不过", "但是", "然后", "后来", "首先", "另外", "同时", "所以", "因为", "如果", "要是", "假如", "倘若", "万一", "尽管", "即使", "无论", "只要", "只有", "除非", "虽然", "而且", "并且", "只好", "只能", "曾经", "常常", "经常", "总是", "专门", "一起", "每天", "每周", "每月", "晚上", "早上", "上午", "下午", "中午", "夜里", "昨晚", "今晚", "怎么", "有点", "那天", "当时", "那时", "今天", "昨天", "明天", "现在", "最近", "以前", "之后", "清楚地", "也", "都", "就", "又", "还", "才", "再", "先", "刚", "正", "不", "没", "在", "会", "要", "能", "想", "曾", "便", "却", "竟", "可", "很", "太", "最", "更", "挺", "真", "总", "常", "只"], key=len, reverse=True)
ADVERB_SET = set(ADVERBS)
MARKED_ADVERBS = ("仔细", "悄悄", "亲自") + tuple(w for w in ADVERBS if len(w) > 1)
ASPECT = set("了着过掉完起住成")
OBJ_PRONOUNS = sorted(THIRD | THING, key=len, reverse=True)
REPORT_PREFIX = re.compile(r"[我你他她]们?(?:听说|猜测|估计|觉得|认为|记得|发现|猜|说)|听说|据说")
_PICTOGRAPH_PREFIX = re.compile(
    r"[\u2600-\u27bf\U0001f300-\U0001faff][\u2600-\u27bf\U0001f300-\U0001faff\ufe0f\u200d\s]*")


def u16_offsets(text: str) -> list[int]:
    """Map Python character boundaries (including the end) to UTF-16 offsets."""
    out = [0]
    for ch in text:
        out.append(out[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return out


def slice_u16(text: str, start: int, end: int) -> str:
    raw = text.encode("utf-16-le")
    return raw[2 * start:2 * end].decode("utf-16-le")


def surface(turns: list[dict], span) -> str:
    """Read [turn, start, end) from the original text, or '' for an invalid span."""
    if (not isinstance(span, (list, tuple)) or len(span) != 3
            or any(isinstance(x, bool) or not isinstance(x, int) for x in span)):
        return ""
    t, a, b = span
    if not (0 <= t < len(turns) and 0 <= a < b):
        return ""
    try:
        raw = turns[t]["text"].encode("utf-16-le")
        if 2 * b > len(raw):
            return ""
        return raw[2 * a:2 * b].decode("utf-16-le")
    except UnicodeError:
        # Invalid input text or a boundary inside a surrogate pair.
        return ""


def valid_span(turns: list[dict], span) -> bool:
    """Require three integers and a nonempty, half-open UTF-16 interval."""
    return bool(surface(turns, span))


def argument_geometry(pred, span) -> bool:
    """Check validated UTF-16 spans before a link becomes role evidence."""
    turn, start, end = map(int, pred)
    source, a, b = map(int, span)
    if source != turn:
        return source < turn
    # A compound can include its argument (天 in 天晴). A whole
    # predicate, or a chunk straddling its edge, cannot be that argument.
    return b <= start or a >= end or (start <= a and b <= end and b - a < end - start)


def mention_type(surf: str) -> str:
    s = surf.strip()
    if s in FIRST:
        return "first_person"
    if s in SECOND:
        return "second_person"
    if s in THIRD:
        return "third_person"
    if s in THING:
        return "thing_pronoun"
    if len(s) >= 2 and s[0] in "这那该此" and s not in NON_ENTITY_DEMON:
        return "demonstrative"
    return "explicit"


def classifier_of(s: str):
    s = s.strip()
    i = 1 if len(s) >= 1 and s[0] in "这那该此" else 0
    while i < len(s) and (s[i] in NUMERALS or s[i] in "0156789"):
        i += 1
    if i < len(s) and s[i] in CLASSIFIERS:
        return s[i]
    for ch in s[:4]:
        if ch in CLASSIFIERS:
            return ch
    return None


def content_chars(s: str) -> set[str]:
    return {ch for ch in s if ch not in CONTENT_SKIP and ("\u4e00" <= ch <= "\u9fff" or ch.isalnum())}


def mention_start(text: str, start: int, end: int) -> int:
    """Skip pictograph decoration before a word, preserving original code points."""
    match = _PICTOGRAPH_PREFIX.match(text, start, end)
    if match and match.end() < end and text[match.end()].isalnum():
        return match.end()
    return start


def clauses(text: str) -> list[tuple[int, int]]:
    out = []
    a = 0
    n = len(text)
    for i in range(n + 1):
        if i == n or text[i] in PUNCT:
            x, y = a, i
            while x < y and text[x].isspace():
                x += 1
            while y > x and (text[y - 1].isspace() or text[y - 1] in RIGHT_TRIM):
                y -= 1
            if y > x:
                out.append((x, y))
            a = i + 1
    return out


def pronoun_occurrences(text: str) -> list[dict]:
    return [{"a": m.start(), "b": m.end(), "surf": m.group(0)} for m in PRONOUN_RE.finditer(text)]


_ROLE_PRONOUN_RE = re.compile(r"(?:[我你他她它咱]们?|您)自己|" + PRONOUN_RE.pattern)
_REPORT_CLAUSE = re.compile(
    r"听说|据说|(?<!小)说(?!明|服)|认为|觉得|以为|相信|希望|发现|知道|记得|猜测|担心|"
    r"建议|表示|承认")
_COMPLEMENT = re.compile(_REPORT_CLAUSE.pattern + r"|告诉|提醒|要求|嘱咐|答应|问|让|叫|请(?!来|到|客)")


def _role_pronoun_mentions(text: str, start: int, end: int, phrases: dict) -> dict[str, dict]:
    """Read complete pronominal arguments, including locally bound forms."""
    left, right = start, end
    boundaries = (PUNCT - {" "}) | set("「」『』")
    protected = protected_mask(text[:start])
    while left and (protected[left - 1] or text[left - 1] not in boundaries):
        left -= 1
    while right < len(text) and text[right] not in boundaries:
        right += 1

    # Split marked arguments first. A passive reverses the two pre-verbal
    # positions. In an ordinary clause only a direct object follows the verb.
    marker = next((i for i in range(start - 1, left - 1, -1)
                   if not protected[i] and text[i] in "把将被由"), None)
    subject_end = start if marker is None else marker
    # The subject of an embedded predicate can be a name, a participant
    # or a third person. Reset before looking for *any* of these forms.
    for cue in _COMPLEMENT.finditer(text, left, subject_end):
        if not protected[cue.start()] and not any(
                lo <= cue.start() < hi for lo, hi, _ in phrases.values()):
            left = cue.end()
    queries = {}
    for m in _ROLE_PRONOUN_RE.finditer(text, left, right):
        a, b = m.span()
        word = m.group()
        if a < start and protected[a]:
            continue
        # In 她寄来的那本书, 她 belongs to 寄. Neither that subject nor
        # a demonstrative introducing the head queries the outer frame.
        if any(lo <= a and b <= hi for lo, hi, _ in phrases.values()):
            continue
        if text.startswith("的", b) or text.startswith(("其他", "其实", "其中", "他人"), a):
            continue
        if b <= subject_end:
            if a > left and text[a - 1] in "给替帮向对跟与和":
                continue
            # Bare 自己 after an overt subject is an intensifier in
            # 小王自己去 and 我会自己去. It cannot replace that subject.
            if word == "自己" and _skip_adverbs(text, mention_start(text, left, a), a) != a:
                continue
            role = "theme" if marker is not None and text[marker] in "被由" else "actor"
        elif marker is not None and marker < a and b <= start and not text[marker + 1:a].strip():
            role = "actor" if text[marker] in "被由" else "theme"
        elif a >= end and all(ch in ASPECT or ch.isspace() for ch in text[end:a]):
            # In 她说他来了, 他 is the inner subject. A standalone object
            # (我问他) still belongs to the reporting predicate.
            if _REPORT_CLAUSE.fullmatch(text[start:end]) and text[b:right].strip(" 了呢啊吗吧"):
                continue
            role = "theme"
        else:
            continue
        queries[role] = {"a": a, "b": b, "surf": word}
    return queries


def role_pronouns(text: str, start: int, end: int) -> dict[str, dict]:
    """Locate third-person queries in the predicate's clause (code points)."""
    mentions = _role_pronoun_mentions(text, start, end, _modified_phrases(text, start, end))
    return {role: occ for role, occ in mentions.items() if occ["surf"] in THIRD | THING}


def _local_pronoun(text, start, role, occ, construction):
    """Require an independent role boundary before preferring a local form."""
    if not occ or occ["surf"] in THIRD | THING:
        return False
    a, b = occ["a"], occ["b"]
    if a >= start:
        # Do not shorten 我家, 你同事 or a coordinated object.
        return b == len(text) or text[b] in RIGHT_TRIM | set("了着过」』")
    if construction and construction[1][role] == (a, b):
        return True
    if role != "actor":
        return False
    # Local subjects can occur after a reporting verb, before an adverb
    # chain, or before the object of a disposal construction.
    edge = _skip_adverbs(text, b, start)
    if text.startswith("自己", edge, start):
        edge = _skip_adverbs(text, edge + 2, start)
    return edge == start or (edge < start and text[edge] in "把将" and construction is not None
                             and construction[0] == "disposal")


def _skip_adverbs(text: str, pos: int, end: int) -> int:
    while pos < end:
        hit = None
        for tok in ADVERBS:
            if text.startswith(tok, pos) and pos + len(tok) <= end:
                hit = tok
                break
        if not hit:
            break
        pos += len(hit)
    return pos


def _trim_cp(text: str, a: int, b: int) -> tuple[int, int]:
    while a < b and (text[a].isspace() or text[a] in PUNCT):
        a += 1
    while b > a and (text[b - 1].isspace() or text[b - 1] in PUNCT or text[b - 1] in RIGHT_TRIM):
        b -= 1
    return a, b


def _span_u16(off: list[int], turn: int, a: int, b: int) -> list[int]:
    return [turn, off[a], off[b]]


MENTION_PAIRS = {"（": "）", "(": ")", "《": "》", "【": "】"}
_REVERSE_PAIRS = {v: k for k, v in MENTION_PAIRS.items()}
_MODIFIER_MAX_U16 = 32
_HEAD_CLASSIFIERS = CLASSIFIERS | {"盒", "组"}

# Speech quotes are kept separate from title/parenthetical pairs.  A role
# candidate for a predicate inside a nested quotation must stay in the same
# quotation frame as that predicate.  The decoder cannot import attribution87
# here, so this small balanced-pair scanner is deliberately local and
# deterministic.
_QUOTE_PAIRS = {"“": "”", "「": "」", "『": "』", "‘": "’", '"': '"', "'": "'"}
_QUOTE_REVERSE = {v: k for k, v in _QUOTE_PAIRS.items() if k != v}


def _quote_ranges(text: str) -> list[tuple[int, int]]:
    """Return balanced speech-quote intervals as Python half-open bounds."""
    stack: list[tuple[str, int]] = []
    found: list[tuple[int, int]] = []
    for i, ch in enumerate(text):
        if ch in ('"', "'"):
            if stack and stack[-1][0] == ch:
                _, left = stack.pop()
                found.append((left, i + 1))
            else:
                stack.append((ch, i))
        elif ch in _QUOTE_PAIRS and ch not in ('"', "'"):
            stack.append((ch, i))
        elif ch in _QUOTE_REVERSE and stack:
            opener = _QUOTE_REVERSE[ch]
            match = next((k for k in range(len(stack) - 1, -1, -1)
                          if stack[k][0] == opener), None)
            if match is not None:
                _, left = stack[match]
                del stack[match:]
                found.append((left, i + 1))
    # An open quote still establishes a useful causal boundary.  It is safer
    # to keep its content scoped than to let the outer reporter leak inward.
    for _, left in stack:
        # Closed ranges use (open, close + 1).  Use the same representation
        # for an unclosed quote so its final character remains in scope.
        found.append((left, len(text) + 1))
    return sorted(set(found), key=lambda x: (x[0], -(x[1] - x[0])))


def _quote_scope_at(text: str, pos: int, ranges: list[tuple[int, int]] | None = None):
    """Return the innermost speech quote containing a character position."""
    ranges = _quote_ranges(text) if ranges is None else ranges
    hits = [bounds for bounds in ranges if bounds[0] < pos < bounds[1] - 1]
    return min(hits, key=lambda x: x[1] - x[0]) if hits else None


def _quote_scope_for_span(text: str, a: int, b: int,
                          ranges: list[tuple[int, int]] | None = None):
    """Return a quote scope only when a span is wholly inside one frame."""
    ranges = _quote_ranges(text) if ranges is None else ranges
    hits = [bounds for bounds in ranges if bounds[0] < a and b <= bounds[1] - 1]
    return min(hits, key=lambda x: x[1] - x[0]) if hits else None


def protected_mask(text: str) -> list[bool]:
    """Mark balanced parentheticals and titles, indexed by Python character.

    Delimiters are included. Mismatched groups cannot shield clause boundaries.
    Convert the resulting mention edges with u16_offsets before emitting spans.
    """
    mask = [False] * len(text)
    stack = []
    for i, ch in enumerate(text):
        if ch in MENTION_PAIRS:
            stack.append((MENTION_PAIRS[ch], i))
        elif ch in _REVERSE_PAIRS and stack:
            want, left = stack.pop()
            if ch != want:
                stack.clear()
            elif not stack:
                mask[left:i + 1] = [True] * (i + 1 - left)
        elif ch in "。！？；\n\r":
            stack.clear()
    return mask


def _marked_arguments(text: str, start: int) -> tuple[str, dict[str, tuple[int, int]]] | None:
    """Split two overt preverbal arguments around a passive or disposal marker."""
    left = start
    while left and text[left - 1] not in PUNCT:
        left -= 1
    if left and text[left - 1] in _REVERSE_PAIRS:
        left = _phrase_edge(text, start, -1)
        if left is None:
            return None
    protected = protected_mask(text[left:start])
    visible = [i for i in range(left, start) if not protected[i - left]]
    marker = next((i for i in reversed(visible) if text[i] in "被由把将"), -1)
    if (marker <= left or marker + 1 >= start
            or text.startswith(("被子", "被迫", "被动", "被告", "由于", "由此"), marker)
            or text[marker - 1:marker + 1] in ("自由", "理由", "事由")):
        return None
    passive = text[marker] in "被由"
    if not passive:
        # Exclude classifiers (一把伞), lexical compounds and modal 将.
        preceding = text[marker - 1]
        if (text.startswith(("把握", "把柄", "将要", "将会", "将于", "将在", "将从",
                             "将按", "将近", "将来", "将军"), marker)
                or text[marker:start] == "把手"
                or (text[marker] == "把" and (preceding in NUMERALS or preceding.isdigit()))):
            return None

    def noun(a, b):
        # Avoid splitting nouns like 会议资料 or 总经理 at a single character.
        for _ in range(4):
            # Temporal words inside 昨天买的相机 modify the embedded verb.
            before = "" if "的" in text[a:b] else next(
                (w for w in MARKED_ADVERBS if text.startswith(w, a, b)), "")
            a += len(before)
            after = next((w for w in MARKED_ADVERBS if text.endswith(w, a, b)), "")
            b -= len(after)
            if not before and not after:
                break
        return a, b

    before = noun(mention_start(text, left, marker), marker)
    if passive:
        # A coverb phrase such as 在昨天 can follow a passive agent.
        end = start
        # 从 in 他从外地请来的师傅 belongs to the relative clause.
        last_de = max((i for i in visible if text[i] == "的"), default=-1)
        end = next((i for i in visible if i >= marker + 2 and i > last_de
                    and text[i] in "在从向对给用以于" and start - i >= 3), start)
        args = {"theme": before, "actor": noun(marker + 1, end)}
    else:
        if any(text[i] in "被由" for i in visible):
            return None
        args = {"actor": before, "theme": noun(marker + 1, start)}
    for a, b in args.values():
        if not 0 < b - a <= 24 or any(a <= i < b and text[i] in "把将" for i in visible):
            return None
    return ("passive" if passive else "disposal"), args


def _phrase_edge(text, boundary, direction):
    """Walk outwards from the verb, keeping balanced titles and insertions."""
    opens, closes = ((MENTION_PAIRS, _REVERSE_PAIRS) if direction > 0
                     else (_REVERSE_PAIRS, MENTION_PAIRS))
    stack = []
    i = boundary
    while (i < len(text) if direction > 0 else i > 0):
        ch = text[i if direction > 0 else i - 1]
        if ch in opens:
            stack.append(opens[ch])
        elif ch in closes:
            if not stack or ch != stack.pop():
                return None
        elif ch in "。！？；\n\r" or (not stack and ch in PUNCT):
            break
        i += direction
        if abs(i - boundary) > _MODIFIER_MAX_U16 + 4:
            return None
    return None if stack else i


def _head_word(tail: str) -> str:
    """Read a validated head without title delimiters or parenthetical notes."""
    if tail[0] in "《【" and tail[-1] == MENTION_PAIRS[tail[0]]:
        tail = tail[1:-1]
    word = "".join(ch for ch, hidden in zip(tail, protected_mask(tail)) if not hidden)
    # Removing the outside marks of two adjacent titles exposes 》《.
    if any(ch in MENTION_PAIRS or ch in _REVERSE_PAIRS for ch in word):
        return ""
    return word


def _skip_classifier(text, a, b):
    if b - a > 2 and text[a] in "这那" and text[a + 1] in _HEAD_CLASSIFIERS:
        return a + 2
    return a


def _title_head(text, a, b):
    """Return the opener of a single, bounded title, optionally after 那本."""
    head = _skip_classifier(text, a, b)
    if (head >= b or text[head] not in "《【" or text[b - 1] != MENTION_PAIRS[text[head]]
            or len(text[a:b].encode("utf-16-le")) // 2 > _MODIFIER_MAX_U16):
        return None
    return head if any(ch.isalnum() for ch in _head_word(text[head:b])) else None


def _modifier_head(text, a, b):
    """Locate the last outer 的 and the lexical head, in Python indices."""
    if ("的" not in text[a:b]
            or len(text[a:b].encode("utf-16-le")) // 2 > _MODIFIER_MAX_U16):
        return None
    head = None
    protected = protected_mask(text[a:b])
    for i in range(a, b):
        ch = text[i]
        if protected[i - a]:
            continue
        if ch in PUNCT or ch in "、和与把将被" or text.startswith(("或者", "以及", "然后", "但是"), i, b):
            return None
        if ch == "的" and i > a:
            head = i + 1
    if head is None or head >= b:
        return None
    head = _skip_classifier(text, head, b)
    tail = text[head:b]
    if tail[0] in "《【":
        return _title_head(text, head, b)
    word = _head_word(tail)
    if (len(word) > 8 or word in PURE_PRONOUN or word in ADVERB_SET
            or word in ("时候", "话", "确") or not content_chars(word)
            or any(ch in "他她它我你了着在给向" for ch in word)):
        return None
    return head


def _post_phrase_bounds(text, start):
    right = _phrase_edge(text, start, 1)
    if right is None:
        return None
    while start < right and text[start] in ASPECT:
        start += 1
    while right > start and text[right - 1] in RIGHT_TRIM - PUNCT:
        right -= 1
    return (start, right) if start < right else None


def _modified_phrases(text, start, end):
    """Return role -> (left, right, head) for adjacent attributive phrases."""
    if text.find("的", max(0, start - _MODIFIER_MAX_U16), end + _MODIFIER_MAX_U16 + 4) < 0:
        return {}
    marked = _marked_arguments(text, start)
    if marked:
        bounds = marked[1]
    else:
        bounds = {}
        left = _phrase_edge(text, start, -1)
        if left is not None:
            before = start
            for _ in range(4):
                suffix = next((tok for tok in MARKED_ADVERBS if text.endswith(tok, left, before)), "")
                if not suffix:
                    break
                before -= len(suffix)
            bounds["actor"] = (mention_start(text, left, before), before)
        after = _post_phrase_bounds(text, end)
        if after:
            bounds["theme"] = after
    phrases = {}
    for role, (a, b) in bounds.items():
        head = _modifier_head(text, a, b)
        if head is not None:
            phrases[role] = (a, b, head)
    return phrases


def _head_ranges(text, a, b, head):
    """Contiguous, complete forms of one nominal head in the original text."""
    yield head, b
    if head - a >= 4 and text[head - 3:head - 1] in ("的这", "的那"):
        yield head - 2, b
    if text[head] in "《【":
        yield head + 1, b - 1
    elif text[b - 1] in "）)":
        # Only omit a trailing branch note, never an insertion in a name.
        word = _head_word(text[head:b])
        end = head + len(word)
        if end < b and text[head:end] == word and text[end] in "（(":
            yield head, end


def _align_modifier_edges(text, off, turn, phrases, observed):
    """Expand an edge fragment only when both upstream roles are unambiguous."""
    if (len(observed) != 2 or {role for role, _ in observed} != {"actor", "theme"}
            or any(span[0] != turn for _, span in observed)):
        return {}
    aligned = {}
    for role, (_, left, right) in observed:
        if role not in phrases:
            continue
        a, b, head = phrases[role]
        # A supplied head may include its classifier. At the opposite edge an
        # embedded possessor or subject can have been mistaken for the role.
        heads = tuple(_head_ranges(text, a, b, head))
        suffix = any((left, right) == (off[x], off[y]) for x, y in heads)
        if right == off[b] and off[head] < left and text[head] not in "《【":
            cut = off.index(left)
            suffix = cut <= b - 2 and not protected_mask(text[head:b])[cut - head]
        prefix = False
        if left == off[a] and right < off[head]:
            cut = off.index(right)
            # An object followed by a second action (拿了相机放在姐姐的桌上)
            # is also a prefix. Require a possessive edge or a determiner
            # between the relative clause and the lexical head.
            prefix = text[cut] == "的" or ((head - 2, b) in heads and cut <= head - 3)
        if suffix or prefix:
            aligned[role] = tuple(_span_u16(off, turn, a, b))
    return aligned


def _add_marked_argument(pool, construction, text, off, turn, role, observed):
    kind, arguments = construction
    spans = {r: tuple(_span_u16(off, turn, *bounds)) for r, bounds in arguments.items()}
    words = {r: text[a:b] for r, (a, b) in arguments.items()}
    agreement = bool(observed) and observed <= set(spans.items())
    if (kind == "disposal" and not agreement
            and (words["theme"] in PURE_PRONOUN or words["actor"] in THIRD | THING)):
        return
    marked = _merge_cand(pool, spans[role], kind=kind, is_current=True,
                         source_score=0.86, score=0.86)
    kinds = marked["kinds"]
    kinds.add("actor_prefix" if role == "actor" else "theme_ba")
    # Only transfer role priors when both labels are transposed.
    if observed == {("actor", spans["theme"]), ("theme", spans["actor"])}:
        kinds.add(kind + "_reversal")
    elif agreement:
        kinds.add(kind + "_agreement")
        other = "theme" if role == "actor" else "actor"
        # Keep the pronoun as a query. Its overt partner has a local source
        # even when the upstream frame omitted that role.
        if (observed == {(other, spans[other])} and words[other] in THIRD | THING
                and mention_type(words[role]) == "explicit" and content_chars(words[role])):
            kinds.add("marked_partner")


def actor_prefix_variants(text: str, pred_cp: int) -> list[tuple[int, int, float]]:
    start = 0
    for i in range(pred_cp - 1, -1, -1):
        if text[i] in PUNCT:
            start = i + 1
            break
    a0, b0 = _trim_cp(text, start, pred_cp)
    a0 = mention_start(text, a0, b0)
    out = {}
    if b0 <= a0:
        return []

    def add(a, b, score):
        a, b = _trim_cp(text, a, b)
        if b <= a or b - a > 24:
            return
        piece = text[a:b]
        if piece in PURE_PRONOUN:
            out[(a, b)] = max(out.get((a, b), 0.0), score + 0.15)
        elif piece in ADVERB_SET or piece in NON_ENTITY_DEMON:
            return
        else:
            out[(a, b)] = max(out.get((a, b), 0.0), score)
            if len(piece) > 2 and piece[-1] in "里中上下内":
                out[(a, b - 1)] = max(out.get((a, b - 1), 0.0), score - 0.04)

    add(a0, b0, 0.50)
    # In a disposal construction the actor precedes 把/将.
    head = text[a0:b0]
    for marker in ("把", "将"):
        pos = head.find(marker)
        if pos > 0:
            add(a0, a0 + pos, 0.80)
    for marker in ("由", "让"):
        pos = head.find(marker)
        if pos > 0:
            aa, bb = _trim_cp(text, a0 + pos + len(marker), b0)
            cur2 = bb
            for _ in range(4):
                hit = None
                for tok in ADVERBS:
                    if cur2 - len(tok) >= aa and text[cur2 - len(tok):cur2] == tok:
                        hit = tok
                        break
                if not hit:
                    break
                cur2 -= len(hit)
            add(aa, cur2, 0.74)
    a_variants = [a0]
    a_cur = a0
    for _ in range(4):
        hit = None
        for tok in ADVERBS:
            if text.startswith(tok, a_cur) and a_cur + len(tok) <= b0:
                hit = tok
                break
        if not hit:
            break
        a_cur += len(hit)
        while a_cur < b0 and text[a_cur].isspace():
            a_cur += 1
        a_variants.append(a_cur)
    for aa in a_variants:
        cur = b0
        for step in range(6):
            add(aa, cur, 0.72 if step == 0 else 0.64)
            hit = None
            for tok in ADVERBS:
                if cur - len(tok) >= aa and text[cur - len(tok):cur] == tok:
                    hit = tok
                    break
            if not hit:
                break
            cur -= len(hit)
        for ln in (2, 3, 4):
            if cur - aa > ln:
                add(cur - ln, cur, 0.42)
    return [(a, b, s) for (a, b), s in out.items()]


def theme_post_variants(text: str, pred_cp: int) -> list[tuple[int, int, float]]:
    end = len(text)
    for i in range(pred_cp, len(text)):
        if text[i] in PUNCT:
            end = i
            break
    a = pred_cp
    while a < end and (text[a].isspace() or text[a] in ASPECT):
        a += 1
    a, end2 = _trim_cp(text, a, end)
    if end2 <= a:
        return []
    out = {}

    def add(x, y, score):
        x, y = _trim_cp(text, x, y)
        if y <= x or y - x > 16:
            return
        piece = text[x:y]
        if not piece or any(ch in PUNCT for ch in piece):
            return
        out[(x, y)] = max(out.get((x, y), 0.0), score)

    add(a, end2, 0.80)
    piece = text[a:end2]
    for ln in range(1, min(8, len(piece)) + 1):
        add(a, a + ln, 0.58)
        add(end2 - ln, end2, 0.52)
    return [(x, y, s) for (x, y), s in out.items()]


def theme_ba_variants(text: str, pred_cp: int) -> list[tuple[int, int, float]]:
    """Object phrase between 把/将 and the predicate (and patient before 由)."""
    start = 0
    for i in range(pred_cp - 1, -1, -1):
        if text[i] in PUNCT:
            start = i + 1
            break
    prefix = text[start:pred_cp]
    out = {}

    def add(x, y, score):
        x, y = _trim_cp(text, x, y)
        if not (2 <= y - x <= 24):
            return
        piece = text[x:y]
        if piece in PURE_PRONOUN or piece in NON_ENTITY_DEMON or any(ch in PUNCT for ch in piece):
            return
        out[(x, y)] = max(out.get((x, y), 0.0), score)

    for marker in ("把", "将"):
        pos = prefix.find(marker)
        if pos >= 0:
            sa = start + pos + len(marker)
            a, b = _trim_cp(text, sa, pred_cp)
            b2 = b
            for _ in range(4):
                hit = None
                for tok in ADVERBS:
                    if b2 - len(tok) >= a and text[b2 - len(tok):b2] == tok:
                        hit = tok
                        break
                if not hit:
                    break
                b2 -= len(hit)
            add(a, b2, 0.86)
            add(a, b, 0.62)
            for ln in range(2, min(10, b2 - a) + 1):
                add(a, a + ln, 0.66)
    pos = prefix.rfind("由")
    if pos > 0:
        a, b = _trim_cp(text, start, start + pos)
        a = mention_start(text, a, b)
        for _ in range(3):
            hit = None
            for tok in ADVERBS:
                if b - len(tok) >= a and text[b - len(tok):b] == tok:
                    hit = tok
                    break
            if not hit:
                break
            b -= len(hit)
        add(a, b, 0.74)
        for ln in range(2, min(12, b - a) + 1):
            add(a, a + ln, 0.58)
    return [(x, y, s) for (x, y), s in out.items()]


def turn_mention_candidates(text: str, max_prefix: int = 8) -> list[tuple[int, int, float, bool]]:
    """Generic clause-initial prefixes + short boundary chunks for a source turn."""
    out = {}
    protected = protected_mask(text)
    cl = [(mention_start(text, a, b), b) for a, b in clauses(text) if not protected[a]]
    if any(protected):
        # The ordinary short chunks stop at punctuation. Keep the whole
        # post-aspect object when its right edge includes a title or note.
        for i, ch in enumerate(text):
            if ch not in "了着过" or protected[i]:
                continue
            after = _post_phrase_bounds(text, i + 1)
            if not after:
                continue
            a, b = after
            if any(protected[a:b]) and (_title_head(text, a, b) is not None
                                        or _modifier_head(text, a, b) is not None):
                out[a, b] = 0.28
    for ca, cb in cl:
        piece = text[ca:cb]
        starts = [ca]
        after_adv = _skip_adverbs(text, ca, cb)
        if after_adv > ca and after_adv < cb:
            starts.append(after_adv)
        # A reporting predicate can introduce another subject without an
        # intervening comma. Reuse the usual right boundary for that subject.
        report = REPORT_PREFIX.match(text, after_adv, cb)
        if report and report.end() < cb:
            embedded = _skip_adverbs(text, report.end(), cb)
            if embedded < cb:
                starts.append(embedded)
        elif cb < len(text) and text[cb] in '：“"‘' and piece.endswith(("说", "问", "喊", "道")):
            if cb - after_adv >= 3:
                out[(after_adv, cb - 1)] = 0.92
        for st in starts:
            # clause subject prefix ending at the first adverb/coverb boundary
            boundary = None
            for pos in range(st + 1, cb):
                if any(text.startswith(tok, pos) and pos + len(tok) <= cb for tok in ADVERBS) or text[pos] in "把被将给对向从到跟由在":
                    boundary = pos
                    break
            if boundary is not None and boundary - st >= 2 and (not report or st >= report.end()):
                surf_s = text[st:boundary]
                if surf_s not in PURE_PRONOUN and surf_s not in NON_ENTITY_DEMON and surf_s not in ADVERB_SET:
                    out[(st, boundary)] = max(out.get((st, boundary), 0.0), 0.92)
            for ln in range(2, min(max_prefix, cb - st) + 1):
                a, b = st, st + ln
                surf = text[a:b]
                if surf in PURE_PRONOUN or surf in NON_ENTITY_DEMON:
                    continue
                if any(ch in PUNCT for ch in surf):
                    continue
                score = 0.60 - 0.015 * (ln - 2) - (0.04 if st != ca else 0.0)
                out[(a, b)] = max(out.get((a, b), 0.0), score)
        # Disposal construction (把/将 + NP + light verb + 在/给/到/...):
        # propose the pre-verbal noun phrase as a historical antecedent.
        for m in re.finditer(r"[把将]", piece):
            sa = ca + m.end()
            for k in range(sa + 2, cb):
                if text[k] in "在给到向往回进成":
                    end = k - 1
                    if 2 <= end - sa <= 12:
                        surf_np = text[sa:end]
                        if surf_np not in PURE_PRONOUN and surf_np not in NON_ENTITY_DEMON:
                            out[(sa, end)] = max(out.get((sa, end), 0.0), 0.88)
                    break
        cuts = [ca]
        for m in re.finditer(r"[把被将给对向从到让使叫的了着过]", piece):
            cuts.append(ca + m.start())
            cuts.append(ca + m.end())
        cuts.append(cb)
        cuts = sorted(set(c for c in cuts if ca <= c <= cb))
        for i in range(len(cuts)):
            for j in range(i + 1, min(i + 4, len(cuts))):
                a, b = cuts[i], cuts[j]
                while a < b and text[a].isspace():
                    a += 1
                while b > a and (text[b - 1].isspace() or text[b - 1] in RIGHT_TRIM):
                    b -= 1
                if b - a < 2 or b - a > 16:
                    continue
                surf = text[a:b]
                if surf in PURE_PRONOUN or surf in NON_ENTITY_DEMON or any(ch in PUNCT for ch in surf):
                    continue
                out[(a, b)] = max(out.get((a, b), 0.0), 0.28)
    initials = {a for a, _ in cl}
    return [(a, b, s, a in initials) for (a, b), s in out.items()]


def _merge_cand(pool: dict, span, **kw):
    key = tuple(int(x) for x in span)
    c = pool.get(key)
    if c is None:
        c = {"span": list(key), "from_base": 0.0, "role_actor": 0.0, "role_theme": 0.0,
             "base_conf": 0.0, "base_source": 0.0, "score": 0.0, "kinds": set(),
             "source_score": 0.0, "clause_initial": 0.0, "is_history": 0.0,
             "is_current": 0.0, "is_pronoun_proposal": 0.0}
        pool[key] = c
    role = kw.pop("role", None)
    conf = float(kw.pop("conf", 0.0) or 0.0)
    if role == "actor":
        c["role_actor"] = max(c["role_actor"], conf)
    elif role == "theme":
        c["role_theme"] = max(c["role_theme"], conf)
    kind = kw.pop("kind", None)
    if kind:
        c["kinds"].add(kind)
    if kw.pop("is_history", False):
        c["is_history"] = 1.0
    if kw.pop("is_current", False):
        c["is_current"] = 1.0
    if kw.pop("is_pronoun_proposal", False):
        c["is_pronoun_proposal"] = 1.0
    if kw.pop("from_base", False):
        c["from_base"] = 1.0
        c["base_conf"] = max(c["base_conf"], conf)
    if "score" in kw:
        c["score"] = max(c["score"], float(kw.pop("score")))
    if "source_score" in kw:
        c["source_score"] = max(c["source_score"], float(kw.pop("source_score")))
    if "clause_initial" in kw:
        c["clause_initial"] = max(c["clause_initial"], float(kw.pop("clause_initial")))
    for k, v in kw.items():
        if isinstance(v, (int, float)):
            c[k] = max(float(c.get(k, 0.0)), float(v))
    return c


def history_role_rows(turns, base_rows, pred_turn, max_turns=4, *, pred=None):
    """Yield supported historical links observable at the target predicate."""
    first = max(0, pred_turn - max_turns)
    for triple in base_rows:
        if not isinstance(triple, dict) or triple.get("role") not in ("actor", "theme"):
            continue
        pr = triple.get("predicate")
        if not valid_span(turns, pr) or not first <= int(pr[0]) <= pred_turn:
            continue
        if pred is not None and not _predicate_is_causal(pr, pred):
            continue
        sp = triple.get("span")
        if not valid_span(turns, sp) or not first <= int(sp[0]) < pred_turn:
            continue
        if argument_geometry(pr, sp) and _supported_role(triple):
            yield triple


def history_mentions(turns: list[dict], base_rows: list[dict], pred_turn: int,
                     max_turns: int = 4, *, pred=None) -> list[dict]:
    pool: dict[tuple, dict] = {}
    first = max(0, pred_turn - max_turns)
    for triple in history_role_rows(turns, base_rows, pred_turn, max_turns, pred=pred):
        conf = min(1.0, float(triple.get("confidence", 0.5)))
        _merge_cand(pool, triple["span"], role=triple["role"], conf=conf, kind="hist_base",
                    from_base=True, is_history=True, source_score=conf + 0.35,
                    score=conf, clause_initial=0.5)
    for j in range(first, pred_turn):
        text = turns[j]["text"]
        off = u16_offsets(text)
        for a, b, score, initial in turn_mention_candidates(text):
            hkind = ("hist_subject" if score >= 0.90 else
                     "hist_object" if score >= 0.84 else
                     ("hist_prefix" if initial else "hist_chunk"))
            _merge_cand(pool, _span_u16(off, j, a, b), kind=hkind,
                        is_history=True, source_score=score, score=score,
                        clause_initial=1.0 if initial else 0.0,
                        role_actor=0.55 if hkind == "hist_subject" else 0.0,
                        role_theme=0.60 if hkind == "hist_object" else 0.0)
    out = []
    for c in pool.values():
        surf = surface(turns, c["span"]).strip()
        if not surf or surf in PURE_PRONOUN or surf in NON_ENTITY_DEMON or len(surf) > 32:
            continue
        out.append(c)

    def sal(c):
        return (c["from_base"], max(c["role_actor"], c["role_theme"]), c["clause_initial"],
                c["source_score"], c["span"][0], -abs(c["span"][2] - c["span"][1]))
    out.sort(key=sal, reverse=True)
    return out[:48]


def _preceding_clause(text: str, off: list[int], start: int):
    """UTF-16 bounds of the adjacent clause, without crossing a quote."""
    separators = "，。！？；,.!?;\n"
    boundaries = separators + '“”"‘’「」『』：:'
    protected = protected_mask(text[:start])
    end = start
    while end and (protected[end - 1] or text[end - 1] not in boundaries):
        end -= 1
    if not end or text[end - 1] not in separators:
        return None
    end -= 1
    left = end
    while left and (protected[left - 1] or text[left - 1] not in boundaries):
        left -= 1
    return off[left], off[end]


def _supported_role(row):
    try:
        confidence = float(row.get("confidence", 0.5))
    except (TypeError, ValueError):
        return False
    return math.isfinite(confidence) and confidence > 0


def _predicate_is_causal(pr, pred) -> bool:
    """Return whether a base predicate is observable at ``pred``'s point.

    Turn-level filtering alone lets a later predicate in the same turn leak
    its current-turn mentions into an earlier slot.  A predicate at the same
    turn is causal only when it is the frame being decoded or ends before the
    frame's start offset.
    """
    try:
        pr_turn, pr_start, pr_end = (int(x) for x in pr)
        pred_turn, pred_start, pred_end = (int(x) for x in pred)
    except (TypeError, ValueError):
        return False
    if pr_turn != pred_turn:
        return pr_turn < pred_turn
    if (pr_start, pr_end) == (pred_start, pred_end):
        return True
    return pr_end <= pred_start


def _introduced_topic(turns, rows, pred, previous):
    """Find the overt object introduced just before a thing-subject query."""
    turn = pred[0]
    source_turn = turn if previous else turn - 1
    if source_turn < 0:
        return None
    text = turns[source_turn]["text"]
    left, right = previous or (0, len(text.encode("utf-16-le")) // 2)
    events = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("role") not in ("actor", "theme"):
            continue
        pr, sp = row.get("predicate"), row.get("span")
        if not valid_span(turns, pr) or not valid_span(turns, sp):
            continue
        pr, sp = tuple(map(int, pr)), tuple(map(int, sp))
        if pr[0] != source_turn or not left <= pr[1] < pr[2] <= right:
            continue
        frame = events.setdefault(pr, {"actor": set(), "theme": set()})
        if _supported_role(row):
            frame[row["role"]].add(sp)
    if not events:
        return None
    source = max(events)
    frame = events[source]
    if len(frame["actor"]) != 1 or len(frame["theme"]) != 1:
        return None
    actor, theme = next(iter(frame["actor"])), next(iter(frame["theme"]))
    if not (actor[0] == theme[0] == source_turn and left <= actor[1] < actor[2] <= source[1]
            and source[2] <= theme[1] < theme[2] <= right):
        return None
    # Acquisition and handling verbs can introduce a new discourse object.
    # A competing object, quoted speech or an intervening clause breaks it.
    who, obj = surface(turns, actor), surface(turns, theme)
    introduces = ("买", "拿", "捡", "换", "收养", "收到", "领养", "借", "订", "打开", "带回", "取出")
    if (who in THING or obj in PURE_PRONOUN or not content_chars(obj)
            or not surface(turns, source).startswith(introduces)):
        return None
    gap = slice_u16(text, actor[2], source[1])
    before_object = slice_u16(text, source[2], theme[1])
    tail = slice_u16(text, theme[2], right)
    if (any(ch in PUNCT or ch in "没不未别" for ch in gap)
            or any(ch not in ASPECT and not ch.isspace() for ch in before_object)
            or tail.strip("了呢啊吧，。！？；,.!?; \n\r\t")):
        return None
    return actor, theme


def _fronted_topic(text, actor_start, actor_end, start, end):
    """Recognize a marked noun phrase before a pronominal subject."""
    if (text[actor_start:actor_end] not in FIRST | SECOND | THIRD
            or actor_end > start or _skip_adverbs(text, actor_end, start) != start):
        return None
    while end < len(text) and text[end] in ASPECT:
        end += 1
    if end < len(text) and text[end] not in RIGHT_TRIM:
        return None
    left = actor_start
    while left and text[left - 1] not in PUNCT:
        left -= 1
    left = mention_start(text, left, actor_start)
    topic = text[left:actor_start]
    if not 3 <= len(topic) <= 24:
        return None
    if "的" in topic[1:-1] or (topic[0] in "这那" and topic[1] in CLASSIFIERS):
        return left, actor_start
    return None


def slot_builder(provider):
    """Let a decorated link extractor observe proposals lost to the geometry gate."""
    build = provider.build_slot_candidates
    if build is build_slot_candidates and provider.featurize_link is not featurize_link:
        return partial(build, observe_rejected=provider.featurize_link)
    return build


def build_slot_candidates(turns: list[dict], base_rows: list[dict], pred: list[int], role: str,
                          base_conf: float | None = None, recovered: bool = False, *,
                          observe_rejected=None) -> list[dict]:
    if role not in ("actor", "theme") or not valid_span(turns, pred):
        return []
    pred = [int(x) for x in pred]
    pred_turn = pred[0]
    text = turns[pred_turn]["text"]
    off = u16_offsets(text)
    pred_start_cp = off.index(pred[1])
    pred_end_cp = off.index(pred[2])
    pool: dict[tuple, dict] = {}
    base_span = None
    base_mention = None
    best_conf = -1.0
    construction = _marked_arguments(text, pred_start_cp)
    phrases = _modified_phrases(text, pred_start_cp, pred_end_cp)
    phrase = phrases.get(role)
    observed = set()
    for tr in base_rows:
        if not isinstance(tr, dict) or tr.get("role") != role:
            continue
        pr = tr.get("predicate")
        if not valid_span(turns, pr) or [int(x) for x in pr] != pred:
            continue
        sp = tr.get("span")
        if not valid_span(turns, sp) or not argument_geometry(pred, sp):
            continue
        try:
            cf = float(tr.get("confidence", 0.5))
        except (TypeError, ValueError):
            cf = 0.5
        if not math.isfinite(cf):
            cf = 0.5
        cf = max(0.0, min(1.0, cf))
        if cf > best_conf:
            best_conf = cf
            base_span = [int(x) for x in sp]
            base_mention = tr.get("mention_span")
    if base_conf is None:
        base_conf = max(0.0, best_conf)
    query_span = None
    mentions = _role_pronoun_mentions(text, pred_start_cp, pred_end_cp, phrases)
    occ = mentions.get(role)
    # The surface mention belongs to this clause even when an upstream
    # decoder has already replaced the role with its antecedent. Keep it
    # separate from the missing-slot query used by the ranker.
    mention_span = None
    if occ and occ["surf"] in THIRD | THING:
        mention_span = _span_u16(off, pred_turn, occ["a"], occ["b"])
        # A decoded link may supply both coordinates. Rank the local
        # pronoun again, leaving the resolved span intact in role history.
        if valid_span(turns, base_mention) and list(base_mention) == mention_span:
            base_span = mention_span
        if base_span is None:
            query_span = mention_span
    query_surf = surface(turns, base_span or query_span)
    query_type = mention_type(query_surf) if query_surf else "missing"
    previous = None
    if query_type in ("third_person", "thing_pronoun"):
        previous = _preceding_clause(text, off, pred_start_cp)
    if base_span is not None:
        _merge_cand(pool, base_span, role=role, conf=base_conf, kind="base_slot", from_base=True,
                    is_current=base_span[0] == pred_turn, is_history=base_span[0] < pred_turn,
                    source_score=1.0, score=1.0, clause_initial=0.5)
    for tr in base_rows:
        if not isinstance(tr, dict):
            continue
        pr = tr.get("predicate")
        sp = tr.get("span")
        if not valid_span(turns, pr) or not valid_span(turns, sp):
            continue
        if not _predicate_is_causal(pr, pred) or not argument_geometry(pr, sp):
            continue
        if ((construction or phrases) and list(pr) == pred and tr.get("role") in ("actor", "theme")
                and _supported_role(tr)):
            observed.add((tr["role"], tuple(sp)))
        if int(sp[0]) == pred_turn:
            rr = tr.get("role") if tr.get("role") in ("actor", "theme") else None
            try:
                cf = max(0.0, min(1.0, float(tr.get("confidence", 0.5))))
            except (TypeError, ValueError):
                cf = 0.5
            cand = _merge_cand(pool, sp, role=rr, conf=cf, kind="base_mention", from_base=True,
                               is_current=True, source_score=cf, score=cf, clause_initial=0.5)
            if not construction and role == "theme" and rr == "actor" and list(pr) == pred and base_span is None:
                topic = _fronted_topic(text, off.index(int(sp[1])), off.index(int(sp[2])),
                                       pred_start_cp, pred_end_cp)
                if topic:
                    _merge_cand(pool, _span_u16(off, pred_turn, *topic), kind="theme_topic",
                                is_current=True, source_score=0.86, score=0.86, clause_initial=1.0)
            if (previous and rr == role and cf > 0 and int(pr[0]) == pred_turn
                    and previous[0] <= min(int(pr[1]), int(sp[1]))
                    and max(int(pr[2]), int(sp[2])) <= previous[1]
                    and surface(turns, sp).strip() not in PURE_PRONOUN):
                cand["kinds"].add("prior_clause")
    # Personal deictics and reflexives identify a mention in this clause.
    # Preserve the upstream coordinates for changed-span diagnostics.
    if (_local_pronoun(text, pred_start_cp, role, occ, construction)
            and (not base_span or base_span[0] < pred_turn or query_surf in PURE_PRONOUN
                 or query_surf == occ["surf"])):
        local = _span_u16(off, pred_turn, occ["a"], occ["b"])
        kind = "local_reflexive" if occ["surf"].endswith("自己") else "local_participant"
        cand = _merge_cand(pool, local, kind=kind, is_current=True, is_pronoun_proposal=True,
                           source_score=0.86, score=0.86)
        cand["kinds"].add("pronoun_current")
    for pronoun in pronoun_occurrences(text):
        sp = _span_u16(off, pred_turn, pronoun["a"], pronoun["b"])
        _merge_cand(pool, sp, kind="pronoun_current", is_current=True, is_pronoun_proposal=True,
                    source_score=0.62, score=0.62, clause_initial=1.0 if pronoun["a"] == 0 else 0.0)
    for a, b, sc, initial in turn_mention_candidates(text):
        cand = _merge_cand(pool, _span_u16(off, pred_turn, a, b), kind="current_global", is_current=True,
                           source_score=sc, score=sc, clause_initial=1.0 if initial else 0.0)
        # Use the same high-precision subject boundary as history_mentions
        # when the immediately preceding sentence has no upstream frame.
        if (role == "actor" and query_surf in ("他", "她") and previous and sc >= 0.90
                and previous[0] <= off[a] < off[b] <= previous[1]):
            cand["kinds"].update(("prior_clause", "clause_subject"))
    if role == "actor":
        for a, b, sc in actor_prefix_variants(text, pred_start_cp):
            _merge_cand(pool, _span_u16(off, pred_turn, a, b), kind="actor_prefix", is_current=True,
                        source_score=sc, score=sc, clause_initial=1.0)
    else:
        for a, b, sc in theme_post_variants(text, pred_end_cp):
            _merge_cand(pool, _span_u16(off, pred_turn, a, b), kind="theme_post", is_current=True,
                        source_score=sc, score=sc, clause_initial=0.0)
        if (base_span and best_conf > 0 and query_type == "explicit" and not occ
                and not construction and not phrase
                and _local_pronoun(text, pred_start_cp, "actor", mentions.get("actor"), construction)):
            after = _post_phrase_bounds(text, pred_end_cp)
            if after and base_span == _span_u16(off, pred_turn, *after):
                pool[tuple(base_span)]["kinds"].add("complete_object")
        # A later mention can repeat just the title. Preserve its own marks
        # and offsets even if the earlier role was the bare text inside them.
        if "《" in text or "【" in text:
            after = _post_phrase_bounds(text, pred_end_cp)
            if after:
                a, b = after
                head = _title_head(text, a, b)
                if head is not None:
                    title = _merge_cand(pool, _span_u16(off, pred_turn, a, b), kind="theme_post",
                                        is_current=True, source_score=0.80, score=0.80)
                    title["head_length"] = len(_head_word(text[head:b]))
                    title["head_spans"] = [_span_u16(off, pred_turn, head + 1, b - 1)]
        for a, b, sc in theme_ba_variants(text, pred_start_cp):
            _merge_cand(pool, _span_u16(off, pred_turn, a, b), kind="theme_ba", is_current=True,
                        source_score=sc, score=sc, clause_initial=0.0)
    extensions = _align_modifier_edges(text, off, pred_turn, phrases, observed)
    if construction:
        if extensions:
            observed = {(r, extensions.get(r, sp)) for r, sp in observed}
        _add_marked_argument(pool, construction, text, off, pred_turn, role, observed)
    if phrase:
        a, b, head = phrase
        full = _merge_cand(pool, _span_u16(off, pred_turn, a, b), kind="modified_phrase",
                           is_current=True, source_score=0.86, score=0.86)
        full["head_length"] = len(_head_word(text[head:b]))
        full["head_spans"] = [_span_u16(off, pred_turn, x, y)
                              for x, y in _head_ranges(text, a, b, head)]
        if role in extensions:
            full["kinds"].add("modifier_extension")
            # Preserve the original base_span for changed-span diagnostics.
            # A pronoun inside the modifier is not an anaphor of this verb.
            query_type = mention_type(text[a:b])
        full["kinds"].add("actor_prefix" if role == "actor" else
                          "theme_ba" if construction else "theme_post")
    for c in history_mentions(turns, base_rows, pred_turn, pred=pred):
        nc = _merge_cand(pool, c["span"], role=None, conf=0.0, is_history=True,
                         from_base=bool(c["from_base"]), source_score=c["source_score"],
                         score=c["score"], clause_initial=c["clause_initial"])
        for k in c["kinds"]:
            nc["kinds"].add(k)
        nc["role_actor"] = max(nc["role_actor"], c["role_actor"])
        nc["role_theme"] = max(nc["role_theme"], c["role_theme"])
        nc["base_conf"] = max(nc["base_conf"], c["base_conf"])
    if (role == "actor" and query_type == "thing_pronoun"
            and mentions.get(role, {}).get("surf") == query_surf):
        pair = _introduced_topic(turns, base_rows, pred, previous)
        if pair and pair[1] in pool and pool[pair[1]]["role_theme"] > 0:
            agent, topic = pair
            kinds = pool[topic]["kinds"]
            kinds.add("continued_object")
            kinds.add("prior_clause" if topic[0] == pred_turn else "hist_object")
            if agent in pool:
                pool[agent]["kinds"].add("introducing_agent")
    quote_ranges = _quote_ranges(text)
    predicate_quote = _quote_scope_at(text, pred_start_cp, quote_ranges)

    # A same-turn upstream span from another quote frame is a role leak, not
    # a usable base prior.  Clear it before scoring so the valid inner subject
    # is treated as an independently observed slot instead of being rejected
    # merely because the outer reporter was supplied with high confidence.
    if base_span is not None and base_span[0] == pred_turn:
        base_quote = _quote_scope_for_span(
            text, off.index(base_span[1]), off.index(base_span[2]), quote_ranges)
        base_allowed = (base_quote == predicate_quote if predicate_quote is not None
                        else base_quote is None)
        if not base_allowed:
            base_span = None
            base_mention = None
            if not recovered:
                base_conf = 0.0
            query_surf = surface(turns, query_span) if query_span else ""
            query_type = mention_type(query_surf) if query_surf else "missing"

    def quote_allowed(candidate):
        span = candidate["span"]
        if span[0] != pred_turn:
            return True
        candidate_quote = _quote_scope_for_span(text, off.index(span[1]), off.index(span[2]), quote_ranges)
        if predicate_quote is not None:
            # Nested reported speech has its own subject.  A reporter or an
            # outer quoted subject cannot fill a role inside the inner frame.
            return candidate_quote == predicate_quote
        if candidate_quote is not None:
            # For an outer reporting predicate, quoted content is the report,
            # not an actor or theme of the unquoted frame.
            return False
        return True

    cands, rejected = [], []
    for candidate in pool.values():
        span = candidate["span"]
        if argument_geometry(pred, span):
            if quote_allowed(candidate):
                cands.append(candidate)
        elif observe_rejected is not None and span[0] == pred_turn and quote_allowed(candidate):
            rejected.append(candidate)

    def prio(c):
        is_base = 1.0 if c["span"] == base_span else 0.0
        aligned = 1.0 if (role == "actor" and c["role_actor"] > 0) or (role == "theme" and c["role_theme"] > 0) else 0.0
        kp = 0.0
        for k, w in (("base_slot", 3.0), ("actor_prefix", 2.0), ("theme_post", 2.0), ("theme_ba", 2.1), ("pronoun_current", 1.5), ("current_global", 1.1), ("hist_base", 1.6), ("hist_prefix", 1.0), ("base_mention", 1.2)):
            if k in c["kinds"]:
                kp = max(kp, w)
        local = bool(c["kinds"] & {"local_participant", "local_reflexive"})
        return (is_base, local, aligned, kp, c["source_score"], -c["span"][0], c["span"][1])
    cands.sort(key=prio, reverse=True)
    limit = 100
    cands = cands[:limit]
    ctx = {"pred": pred, "role": role, "pred_turn": pred_turn, "turns": turns,
           "current_speaker": turns[pred_turn]["speaker"], "base_span": base_span,
           "query_span": query_span, "mention_span": mention_span,
           "base_surf": query_surf, "base_type": query_type,
           "base_conf": float(base_conf), "has_base_slot": base_span is not None,
           "recovered": bool(recovered)}
    # The full proposal trace includes losing same-turn chunks. Never pass
    # them to mention augmentation or let them displace a usable argument.
    if rejected:
        rejected.sort(key=prio, reverse=True)
        for candidate in rejected[:limit - len(cands)]:
            observe_rejected({"cand": candidate, "ctx": ctx.copy()})
    return [{"cand": c, "ctx": ctx} for c in cands]


def featurize_link(item: dict) -> dict[str, float]:
    c = item["cand"]
    ctx = item["ctx"]
    turns = ctx["turns"]
    pred = ctx["pred"]
    pred_turn = ctx["pred_turn"]
    role = ctx["role"]
    base_span = ctx["base_span"]
    span = c["span"]
    surf = surface(turns, span)
    ctype = mention_type(surf)
    btype = ctx["base_type"]
    is_hist = span[0] < pred_turn
    same_turn = span[0] == pred_turn
    # A third-person / thing pronoun that upstream emitted is only a query
    # placeholder, never a strong retention anchor. Suppressing the base-span
    # prior lets the learned linker compare it with supported antecedents.
    placeholder_span = base_span if base_span is not None else ctx.get("query_span")
    pronoun_query = placeholder_span is not None and btype in ("third_person", "thing_pronoun")
    pronoun_placeholder = pronoun_query and span == placeholder_span
    f: dict[str, float] = {}

    def add(k, v):
        if v:
            f[k] = f.get(k, 0.0) + float(v)

    if pronoun_placeholder:
        # Upstream third-person/thing pronouns are query placeholders. Their
        # learned score is held at the model intercept (neutral non-resolution)
        # so base-slot/position priors cannot drown supported antecedents.
        return f
    add("bias", 1.0)
    add("is_base_slot", 1.0 if (base_span is not None and span == base_span and not pronoun_query) else 0.0)
    add("is_current", 1.0 if same_turn else 0.0)
    add("is_history", 1.0 if is_hist else 0.0)
    add("from_base_prior", 0.0 if pronoun_placeholder else c["from_base"])
    actor_prior, theme_prior = c["role_actor"], c["role_theme"]
    if c["kinds"] & {"passive_reversal", "disposal_reversal"}:
        actor_prior, theme_prior = theme_prior, actor_prior
    aligned_value = actor_prior if role == "actor" else theme_prior
    # Transfer compatibility only. Preserve both original role priors so
    # downstream acceptance still sees which role the mention came from.
    if "continued_object" in c["kinds"]:
        aligned_value = max(aligned_value, c["role_theme"])
    elif "introducing_agent" in c["kinds"]:
        aligned_value = 0.0
    add("from_base_aligned", aligned_value if c["from_base"] else 0.0)
    add("role_actor_prior", actor_prior)
    add("role_theme_prior", theme_prior)
    align = float(aligned_value > 0)
    add("role_prior_aligned", align)
    has_role_prior = (c["role_actor"] > 0 or c["role_theme"] > 0)
    add("role_prior_mismatch", 1.0 if (has_role_prior and not pronoun_placeholder and not align) else 0.0)
    add("clause_initial", c["clause_initial"])
    if "theme_topic" in c["kinds"]:
        # Share the pre-verbal object feature with marked disposal phrases.
        add("kind_theme_ba", float("theme_ba" not in c["kinds"]))
    for k in ("base_slot", "base_mention", "pronoun_current", "actor_prefix", "theme_post", "theme_ba", "current_global", "hist_base", "hist_subject", "hist_object", "hist_prefix", "hist_chunk"):
        if k in c["kinds"]:
            if pronoun_query and k in ("base_slot", "base_mention"):
                continue
            add("kind_" + k, 1.0)
            if k == "hist_object":
                # Transfer the learned subject-salience coefficient to the
                # structurally extracted disposal-object antecedent.
                add("kind_hist_subject", 1.0)
    for k in ("first_person", "second_person", "third_person", "thing_pronoun", "demonstrative", "explicit", "missing"):
        add("btype_" + k, 1.0 if btype == k else 0.0)
    for k in ("first_person", "second_person", "third_person", "thing_pronoun", "demonstrative", "explicit"):
        add("ctype_" + k, 1.0 if ctype == k else 0.0)
    if role == "actor":
        add("role_actor", 1.0)
    else:
        add("role_theme", 1.0)
    speaker = turns[span[0]]["speaker"]
    if is_hist:
        dist = pred_turn - span[0]
        add("turn_distance", min(4, dist) / 4.0)
        add("is_prev_turn", 1.0 if dist == 1 else 0.0)
        add("is_recent2", 1.0 if dist <= 2 else 0.0)
        same_sp = speaker == ctx["current_speaker"]
        add("same_speaker", 1.0 if same_sp else 0.0)
        add("speaker_switch", 1.0 if not same_sp else 0.0)
        add("prev_turn_other_speaker", 1.0 if dist == 1 and not same_sp else 0.0)
        add("prev_turn_same_speaker", 1.0 if dist == 1 and same_sp else 0.0)
        if pred_turn >= 2:
            add("source_is_two_back", 1.0 if span[0] <= pred_turn - 2 else 0.0)
    else:
        add("turn_distance", 0.0)
        add("current_span_speaker", 1.0)
    if same_turn:
        off = u16_offsets(turns[pred_turn]["text"])
        pc = off.index(pred[2]) if pred[2] in off else 0
        ca = off.index(span[1])
        cb = off.index(span[2])
        total = max(1, len(turns[pred_turn]["text"]))
        add("current_before_pred", 1.0 if cb <= pc else 0.0)
        add("current_after_pred", 1.0 if ca >= pc else 0.0)
        add("current_pred_gap", min(1.0, max(0, pc - cb if cb <= pc else ca - pc) / 16.0))
        add("current_far_from_pred", 1.0 if (cb <= pc and pc - cb > 8) or (ca >= pc and ca - pc > 8) else 0.0)
        add("position_norm", min(1.0, ca / total))
        add("actor_before_pred", 1.0 if role == "actor" and cb <= pc else 0.0)
        add("theme_after_pred", 1.0 if role == "theme" and ca >= pc else 0.0)
        misplaced = (role == "actor" and ca >= pc) or (role == "theme" and cb <= pc)
        add("violates_role_order", float(misplaced and not c["kinds"] & {"passive", "disposal"}))
    else:
        add("position_norm", max(0.0, 1.0 - (pred_turn - span[0]) / 4.0))
    if base_span is not None:
        if span == base_span and not pronoun_query:
            add("same_span_base", 1.0)
        bc = content_chars(ctx["base_surf"])
        cc = content_chars(surf)
        if bc:
            add("content_overlap", len(bc & cc) / len(bc))
            ordered = [ch for ch in ctx["base_surf"] if ch in bc]
            add("head_match", 1.0 if ordered and ordered[-1] in cc else 0.0)

        def bigrams(s):
            s = "".join(ch for ch in s if ch not in PUNCT and not ch.isspace())
            return {s[i:i + 2] for i in range(max(0, len(s) - 1))} if len(s) >= 2 else set()
        bg1, bg2 = bigrams(ctx["base_surf"]), bigrams(surf)
        if bg1 or bg2:
            add("bigram_jaccard", len(bg1 & bg2) / max(1, len(bg1 | bg2)))
        add("surface_exact_history", 1.0 if is_hist and surf == ctx["base_surf"] else 0.0)
    bcl, ccl = classifier_of(ctx["base_surf"]), classifier_of(surf)
    add("classifier_match", 1.0 if bcl and ccl and bcl == ccl else 0.0)
    add("classifier_mismatch", 1.0 if bcl and ccl and bcl != ccl else 0.0)
    s = surf.strip()
    # Measure the noun for lexical length features. Keep the complete source
    # interval for alignment, content matching and emitted role coordinates.
    length = c.get("head_length", len(s))
    if "的" in s and c["kinds"] & {"hist_base", "prior_clause"}:
        head = _modifier_head(s, 0, len(s))
        if head is not None:
            length = len(_head_word(s[head:]))
    add("cand_len_norm", min(1.0, length / 8.0))
    add("cand_len_short", 1.0 if length <= 5 else 0.0)
    add("cand_demonstrative_start", 1.0 if s[:1] in "这那该此" else 0.0)
    add("cand_possessive_start", 1.0 if len(s) >= 2 and s[0] in "你我他她它" and s[1] == "的" else 0.0)
    add("cand_de_phrase", 1.0 if "的" in s else 0.0)
    add("cand_has_classifier", 1.0 if ccl else 0.0)
    for pt in ("it", "he_she", "they", "wo", "ni"):
        is_pt = (btype == "thing_pronoun") if pt == "it" else ((btype == "third_person" and ctx["base_surf"] not in ("他们", "她们")) if pt == "he_she" else ((btype == "third_person") if pt == "they" else ((btype == "first_person") if pt == "wo" else (btype == "second_person"))))
        if is_pt and is_hist:
            add("pt_" + pt + "_history", 1.0)
            add("pt_" + pt + "_x_demon", 1.0 if s[:1] in "这那该此" else 0.0)
            add("pt_" + pt + "_x_possessive", 1.0 if len(s) >= 2 and s[0] in "你我他她它" and s[1] == "的" else 0.0)
            add("pt_" + pt + "_x_de", 1.0 if "的" in s else 0.0)
            add("pt_" + pt + "_x_plain", 1.0 if s[:1] not in "这那该此" and "的" not in s else 0.0)
            add("pt_" + pt + "_x_other_prev", 1.0 if (pred_turn - span[0]) == 1 and speaker != ctx["current_speaker"] else 0.0)
            add("pt_" + pt + "_x_role_actor", 1.0 if role == "actor" else 0.0)
            add("pt_" + pt + "_x_role_theme", 1.0 if role == "theme" else 0.0)
            add("pt_" + pt + "_x_base_prior_role", c["role_actor"] if role == "actor" else c["role_theme"])
    return f


def propose_recovery_predicates(turns: list[dict], turn: int) -> list[dict]:
    text = turns[turn]["text"]
    off = u16_offsets(text)
    pool: dict[tuple, dict] = {}

    def add(a: int, b: int, flag: str, score: float = 0.0):
        a, b = _trim_cp(text, a, b)
        if not (0 < b - a <= 4):
            return
        surf = text[a:b]
        if any(ch in PUNCT for ch in surf) or surf in PURE_PRONOUN or surf in NON_ENTITY_DEMON or surf in ADVERB_SET:
            return
        if all(ch in "了着过掉完起住成" for ch in surf):
            return
        item = pool.setdefault((a, b), {"a": a, "b": b, "flags": set(), "score": 0.0})
        item["flags"].add(flag)
        item["score"] = max(item["score"], score)

    occs = pronoun_occurrences(text)
    by_clause = clauses(text)
    cls_no = {}
    for i, (ca, cb) in enumerate(by_clause):
        for x in range(ca, cb + 1):
            cls_no[x] = (ca, cb)
    for oc in occs:
        j = _skip_adverbs(text, oc["b"], len(text))
        for ln in (1, 2, 3):
            if j + ln <= len(text):
                add(j, j + ln, "after_pronoun", 0.35)
        # serial-verb / light-verb boundary: verb may start one or two chars after
        # the first post-pronoun content char (e.g. 去接 -> predicate 接)
        for shift in (1, 2):
            jj = j + shift
            if jj < len(text) and text[jj] not in PUNCT and text[jj] not in ADVERB_SET:
                for ln in (1, 2):
                    if jj + ln <= len(text):
                        add(jj, jj + ln, "after_pronoun_shifted", 0.28)
        for k in range(j, min(len(text), j + 8)):
            if text[k] in ASPECT:
                add(j, k, "after_pronoun_aspect", 0.65)
                break
            if any(text.startswith(p, k) for p in OBJ_PRONOUNS):
                add(j, k, "after_pronoun_obj", 0.72)
                break
            if text[k] in PUNCT:
                break
    for oc in occs:
        if oc["surf"] not in (THIRD | THING):
            continue
        ca, cb = cls_no.get(oc["a"], (0, len(text)))
        end = oc["a"]
        if end - 1 >= ca and text[end - 1] in ASPECT:
            base_end = end - 1
            for ln in (1, 2, 3):
                if base_end - ln >= ca:
                    add(base_end - ln, base_end, "before_obj_aspect", 0.82)
            add(ca, base_end, "clause_before_obj", 0.35)
        for ln in (1, 2, 3):
            if end - ln >= ca:
                add(end - ln, end, "before_obj", 0.68)
    for ca, cb in by_clause:
        piece = text[ca:cb]
        if not pronoun_occurrences(piece):
            continue
        for pos in range(ca + 1, cb):
            if text[pos] in ASPECT:
                for ln in (1, 2, 3):
                    if pos - ln >= ca:
                        add(pos - ln, pos, "before_aspect", 0.76)
                for oc in pronoun_occurrences(piece):
                    j = ca + oc["b"]
                    j = _skip_adverbs(text, j, pos)
                    if j < pos:
                        add(j, pos, "subject_to_aspect", 0.80)
                break
    out = []
    for (a, b), x in pool.items():
        surf = text[a:b]
        span = _span_u16(off, turn, a, b)
        out.append({"predicate": span, "surface": surf, "score": x["score"], "flags": x["flags"],
                    "a": a, "b": b, "turn": turn})
    out.sort(key=lambda x: (-x["score"], x["a"], -(x["b"] - x["a"])))
    return out[:40]


def featurize_predicate(item: dict, turns: list[dict]) -> dict[str, float]:
    text = turns[item["turn"]]["text"]
    a, b = item["a"], item["b"]
    surf = item["surface"]
    flags = item["flags"]
    f: dict[str, float] = {}

    def add(k, v):
        if v:
            f[k] = f.get(k, 0.0) + float(v)

    add("bias", 1.0)
    add("len1", 1.0 if b - a == 1 else 0.0)
    add("len2", 1.0 if b - a == 2 else 0.0)
    add("len3plus", 1.0 if b - a >= 3 else 0.0)
    add("pos_norm", min(1.0, a / max(1, len(text))))
    add("starts_clause", 1.0 if a == 0 or text[a - 1] in PUNCT else 0.0)
    add("prev_char_aspect", 1.0 if a > 0 and text[a - 1] in ASPECT else 0.0)
    add("prev_char_pronoun", 1.0 if a > 0 and any(text[:a].endswith(p) for p in PURE_PRONOUN) else 0.0)
    add("prev_is_adverb", 1.0 if a > 0 and any(text[:a].endswith(ad) for ad in ADVERBS) else 0.0)
    nxt = text[b:b + 2]
    add("next_aspect", 1.0 if nxt[:1] in ASPECT else 0.0)
    add("next_obj_pronoun", 1.0 if any(nxt.startswith(p) for p in OBJ_PRONOUNS) else 0.0)
    add("next_particle", 1.0 if nxt[:1] in "了吗呢吧啊呀嘛哦" else 0.0)
    add("next_punct", 1.0 if b >= len(text) or text[b] in PUNCT else 0.0)
    for fl in ("after_pronoun", "after_pronoun_aspect", "after_pronoun_obj", "before_obj", "before_obj_aspect", "before_aspect", "subject_to_aspect", "clause_before_obj"):
        add("flag_" + fl, 1.0 if fl in flags else 0.0)
    add("clause_has_pronoun", 1.0 if pronoun_occurrences(text) else 0.0)
    add("all_adverb", 1.0 if surf in ADVERB_SET else 0.0)
    add("ends_particle", 1.0 if surf[-1:] in "了吗呢吧啊呀嘛哦" else 0.0)
    return f


def featurize_accept(ctx: dict, scored: list[dict], best_idx: int, pred_meta: dict | None = None) -> dict[str, float]:
    turns = ctx["turns"]
    pred = ctx["pred"]
    pred_turn = ctx["pred_turn"]
    role = ctx["role"]
    btype = ctx["base_type"]
    base_conf = float(ctx["base_conf"])
    f: dict[str, float] = {}

    def add(k, v):
        if v:
            f[k] = f.get(k, 0.0) + float(v)

    add("bias", 1.0)
    add("base_conf", base_conf)
    add("has_base_slot", 1.0 if ctx.get("has_base_slot") else 0.0)
    add("base_conf_low", 1.0 if base_conf < 0.5 else 0.0)
    add("role_actor", 1.0 if role == "actor" else 0.0)
    add("role_theme", 1.0 if role == "theme" else 0.0)
    for k in ("first_person", "second_person", "third_person", "thing_pronoun", "demonstrative", "explicit", "missing"):
        add("btype_" + k, 1.0 if btype == k else 0.0)
    add("recovered", 1.0 if ctx.get("recovered") else 0.0)
    if pred_meta is not None:
        add("pred_prior", float(pred_meta.get("score", 0.0)))
        add("pred_has_aspect_cue", 1.0 if pred_meta.get("score", 0.0) >= 0.7 else 0.0)
    n = len(scored)
    add("n_candidates_log", math.log1p(max(0, n)) / 4.0)
    if not scored:
        add("no_candidates", 1.0)
        add("best_logit", -4.0)
        return f
    best = scored[best_idx]
    bl = float(best["logit"])
    # A retained or jointly selected link need not lead the unary ranking.
    second = max((float(x["logit"]) for i, x in enumerate(scored) if i != best_idx),
                 default=bl - 4.0)
    add("best_logit", max(-6.0, min(6.0, bl)) / 6.0)
    add("best_prob", float(best["prob"]))
    add("margin_logit", max(-4.0, min(4.0, bl - second)) / 4.0)
    c = best["cand"]
    kinds = set(c.get("kinds", set()))
    structural = kinds - {"base_slot", "base_mention"}
    add("best_only_base_evidence", 1.0 if kinds and not structural else 0.0)
    add("best_has_structural_evidence", 1.0 if structural else 0.0)
    # The prior event supports an anaphor even within a turn. Keep turn
    # identity and speaker features tied to the actual source coordinates.
    anaphor = btype in ("third_person", "thing_pronoun")
    prior_clause = anaphor and "prior_clause" in kinds
    add("best_has_history_evidence", 1.0 if c.get("is_history") or prior_clause else 0.0)
    add("best_is_base", 1.0 if (ctx.get("base_span") is not None and c["span"] == ctx["base_span"]) else 0.0)
    add("best_is_history", c["is_history"])
    add("best_is_pronoun", 1.0 if mention_type(surface(turns, c["span"])) in ("third_person", "thing_pronoun", "first_person", "second_person") else 0.0)
    add("best_clause_initial", c["clause_initial"])
    # A coargument already resolved to the preceding clause also establishes
    # event history, provided that mention occurs in this slot's own pool.
    antecedent = (pred_meta or {}).get("frame_antecedent")
    add("has_history_candidates", 1.0 if any(
        x["cand"]["is_history"] or x["cand"]["span"] == antecedent
        or (anaphor and "prior_clause" in x["cand"]["kinds"])
        for x in scored) else 0.0)
    add("best_same_turn", 1.0 if c["span"][0] == pred_turn else 0.0)
    add("best_speaker_switch", 1.0 if c["is_history"] and turns[c["span"][0]]["speaker"] != ctx["current_speaker"] else 0.0)
    align = (role == "actor" and c["role_actor"] > 0) or (role == "theme" and c["role_theme"] > 0)
    # A marker independently identifies both boundaries. Separate agreement
    # with that parse from ordinary role reuse: the latter's learned penalty
    # would otherwise favor a transposed input over the identical correct one.
    if anaphor and (pred_meta or {}).get("marked_antecedent"):
        # Both roles were grounded by a marker in the source and matched
        # again by the joint decoder, beyond a single role prior.
        add("best_marked_antecedent", float(align))
    elif (pred_meta or {}).get("modifier_pair"):
        add("best_modifier_agreement", float(align))
    elif (pred_meta or {}).get("participant_pair"):
        add("best_participant_agreement", float(align))
    elif "disposal_agreement" in kinds and (pred_meta or {}).get("disposal_pair"):
        add("best_disposal_agreement", float(align))
    elif "passive_agreement" in kinds and (pred_meta or {}).get("passive_pair"):
        add("best_passive_agreement", float(align))
    else:
        add("best_role_aligned", float(align))
    add("actor_best_history", 1.0 if role == "actor" and c["is_history"] else 0.0)
    add("theme_best_history", 1.0 if role == "theme" and c["is_history"] else 0.0)
    add("actor_best_current", 1.0 if role == "actor" and not c["is_history"] else 0.0)
    add("theme_best_current", 1.0 if role == "theme" and not c["is_history"] else 0.0)
    add("third_best_history", 1.0 if btype == "third_person" and c["is_history"] else 0.0)
    add("thing_best_history", 1.0 if btype == "thing_pronoun" and c["is_history"] else 0.0)
    add("pred_len_log", math.log1p(max(0, pred[2] - pred[1])) / 3.0)
    sp = c["span"]
    if sp[0] == pred_turn and not prior_clause:
        add("best_actor_before", 1.0 if role == "actor" and sp[2] <= pred[1] else 0.0)
        add("best_theme_after", 1.0 if role == "theme" and sp[1] >= pred[2] else 0.0)
        misplaced = (role == "actor" and sp[2] > pred[1]) or (role == "theme" and sp[1] < pred[2])
        add("best_order_violation", float(misplaced and not kinds & {"passive", "disposal"}))
    return f

