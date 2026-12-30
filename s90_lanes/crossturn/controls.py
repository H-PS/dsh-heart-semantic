"""Match an explicit cancellation object to bounded, speaker-owned evidence."""
from __future__ import annotations

import re

from s90_integrated.schema import utf16_length
from s90_lanes.joint.scope import proposition_scope

HORIZON = 50
MAX_ANCHORS = 64
_CONTROL = re.compile(r"取消|撤销|作废")
_BREAK = re.compile(r"[，,。！？!?；;：:\n]")
_OWNER = re.compile(r"(?:那|现在|这次|刚才|刚刚|最后|已经|只|就|先|也|都|我自己|我|本人|把|将|已|刚|又|再|还是|决定|[\s])*")
_PREFIX = re.compile(r"(?:(?:那|这)(?:一)?[份张个间笔件本单杯场趟座项套盒]?|原来那[份张个笔件]|之前的)?")
_POSTFIX = re.compile(r"(?:的?(?:订单|预订|预约|计划|安排|申请))?")
_PARTICLES = re.compile(r"(?:已经|刚才|我|只|就|先|也|都|已|刚|又|了|掉|吧|啊|啦|呢|[\s])*")
_DEICTIC = re.compile(r"(?:这|那)(?:个|项|件)?(?:安排|计划|事情|事|订单|预约)?")


def _object(text, start, end):
    """Return an exact field. Never use an arbitrary substring as a named target."""
    left = start
    for particle in ("我把", "我将", "把", "将"):
        if text.startswith(particle, start, end):
            left += len(particle)
            break
    right = end
    while right > left and text[right - 1] in " 了吧啊啦":
        right -= 1
    if left >= right or _DEICTIC.fullmatch(text, left, right):
        return None
    return left, right


def _offset(turn, text, start, end):
    return [turn, utf16_length(text[:start]), utf16_length(text[:end])]


def correction(text):
    """Only the author may edit a claim. Participants in the claim can differ."""
    marker = re.search(r"更正|纠正|我说的是|不是.{1,16}[，,；;。]?\s*是", text)
    if not marker:
        return "uncertain"
    lead = _BREAK.split(text[:marker.start()])
    # A prior clause in this message may itself be the target. If an inline
    # edit could not be bound, never fall back to the previous message.
    if marker[0] in {"更正", "纠正"} and any(
            part.strip() and not re.fullmatch(r"啊|哎呀?|唉|呃|噢|哦", part.strip()) for part in lead[:-1]):
        return "unbound"
    prefix = lead[-1]
    if not _OWNER.fullmatch(prefix) or re.search(r"[?？]|吗|是否", text):
        return "unbound"
    return "recent"


def cancellation(turns, turn):
    """Classify the control before using recency. Use only first-person or elliptical controls."""
    text = turns[turn]["text"]
    marker = _CONTROL.search(text)
    if not marker:
        short = re.search(r"算了|不用了|不想?去了|别去了", text)
        if not short or not _OWNER.fullmatch(_BREAK.split(text[:short.start()])[-1]):
            return "unbound", None
        return ("uncertain" if re.search(r"[?？]|吗", text) else "recent"), None
    start, end = marker.span()
    if _CONTROL.search(text, end) or re.search(r"[?？]|吗|是否|能否", text):
        return "uncertain", None
    scope = proposition_scope(turns, _offset(turn, text, start, end))
    if any(scope[name] for name in ("quoted", "hypothetical", "negated", "double_negation")):
        return "uncertain", None
    # The control's clause has priority. A preceding topic can supply the
    # object only when separated by a comma and the control has no object.
    stops = list(_BREAK.finditer(text, max(0, start - 96), start))
    left = stops[-1].end() if stops else 0
    stop = _BREAK.search(text, end)
    right = stop.start() if stop else len(text)
    if start - left > 48 or right - end > 48:
        return "unbound", None
    before = text[left:start].strip()
    if re.search(r"你|他|她|别人|对方|大家|我们|有人|谁|让|请|希望|准备|打算|应该|想|可能|要|别|勿", before):
        return "unbound", None
    after = _PARTICLES.match(text, end, right).end()
    if after < right:
        if not _OWNER.fullmatch(before):
            return "unbound", None
        obj = _object(text, after, right)
        if obj and text[obj[0]:obj[1]] in {"预约", "计划", "安排", "订单"}:
            return "uncertain", None
    elif _OWNER.fullmatch(before):
        obj = None
        if stops and stops[-1].group() in "，,":
            prev = stops[-2].end() if len(stops) > 1 else 0
            topic = text[prev:left - 1]
            if not topic.startswith(("说回", "回到", "继续说", "不用了", "算了")):
                obj = _object(text, prev, left - 1)
    else:
        obj = _object(text, left, start)
        if obj:
            # A nominative name followed by 取消 cannot be assumed to be
            # the speaker. Accept overt topicalisation or an object marker.
            if (not before.startswith(("我把", "我将", "把", "将", "这", "那"))
                    and marker.group() != "作废"):
                return "unbound", None
    if not obj:
        return "recent", None
    return "named", obj


def match_object(turns, turn, obj, original):
    """Return a UTF-16 link only for a complete matching theme or place."""
    t, lo, hi = original
    if not 0 < turn - t < HORIZON or not 2 <= hi - lo <= 64:
        return None
    raw = turns[t]["text"].encode("utf-16-le")
    term = raw[2 * lo:2 * hi].decode("utf-16-le")
    if len(term) < 2 or _DEICTIC.fullmatch(term) or term in {"自己", "他们", "她们", "它们"}:
        return None
    text = turns[turn]["text"]
    left, end = obj
    for start in (left, _PREFIX.match(text, left, end).end()):
        right = start + len(term)
        if text.startswith(term, start, end) and _POSTFIX.fullmatch(text, right, end):
            return dict(original=list(original), mention=_offset(turn, text, start, right))
    return None


def named_targets(turns, turn, obj, records, *, claim=False, reference=None):
    """Keep ambiguous matches pending. A repeated control cannot consume a namesake."""
    matches = []
    for record in records:
        event = record.event
        if (not record.active or event["speaker"] != turns[turn]["speaker"]
                or event["source"] not in ({"speaker"} if claim else {"speaker", "hypothetical"})
                or event["factuality"] in {"not_asserted", "unknown"}
                or not 0 < turn - record.turn < HORIZON):
            continue
        # The reporter of another person's action does not own that action.
        subjects = [a for a in event["arguments"] if a["role"] in {"actor", "experiencer"}]
        if not claim and subjects and not any(a.get("bound_entity") == "person:speaker:" + event["speaker"]
                                and not a.get("implicit") for a in subjects):
            continue
        for arg in event["arguments"]:
            span = arg.get("mention_span", arg["span"])
            if (arg["role"] not in {"theme", "location"} or span[0] != record.turn
                    or arg.get("implicit") or arg.get("unresolved") or arg["confidence"] < .5):
                continue
            evidence = (reference.link(turns, turn, event['predicate'], span) if reference
                        else match_object(turns, turn, obj, span))
            if evidence:
                matches.append((record, evidence))
                break
    return matches
