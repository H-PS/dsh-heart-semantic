"""Turn-local listener reflections over the existing, reviewed PAS window.

The lines are presentation choices for an already asserted self-report.
They never identify an emotion in raw chat, establish an assistant mood,
or repeat free-form user text in a context field.
"""
from collections import defaultdict
import re

from s90_integrated.schema import utf16_length
from s90_lanes.argument.spans import DAY, DECORATION, NUMBER
from s90_lanes.integration.association import _slice
from s90_lanes.joint import aspect, contrast

_LINES = {
    "担心": "听你说起这份担心，我想再多听一会儿。",
    "害怕": "听你说害怕，我想陪你待一会儿。",
    "喜欢": "你说喜欢，我也有点好奇了。",
    "讨厌": "听你说讨厌，我想知道是怎么回事。",
    "难过": "听你说难过，我想静静陪你一会儿。",
    "失望": "你说失望，我想知道你原本盼着什么。",
    "生气": "听你说生气，我想听听事情的来龙去脉。",
    "高兴": "是什么让你这么高兴呢？我也想听听。",
    "紧张": "听你说紧张，我想陪你缓一缓。",
}

# The emotion view also admits *any* experiencer. Preserve previously
# admitted observation/recall predicates unless explicitly marked as affect.
_OBSERVATIONS = {"记得", "看到", "看见", "听到", "闻到", "明白"}
_RECENT = {"刚", "刚才", "刚刚"}
_PRESENT = _RECENT | {"今天", "现在"}
_DAY = re.compile(DAY)
_CALENDAR_DATE = re.compile(rf"(?:{NUMBER}年)?{NUMBER}月{NUMBER}[日号]")


def _outside_present(events, current, text):
    """Semantic time cues can withhold today's observation, never supply one."""
    if not events:
        # Elliptical follow-ups ("昨天呢？") can lack even a predicate.
        # Use its day grammar solely as a veto. A period of the day can
        # be just a greeting ("晚上好").
        head = DECORATION.sub("", text[:64])
        if head.startswith(("你", "我", "您")):
            head = head[1:].lstrip()
        when = _DAY.match(head) or aspect._FUTURE.match(head) or aspect._PAST.match(head)
        return bool(when and when.group() not in _PRESENT)
    raw = text.encode("utf-16-le")
    for event in events:
        claim = event.get("attribution", {})
        cues = claim.get("cues", {})
        if cues.get("plan") or cues.get("aspect") in {"prospective", "intention", "proposal", "offer"}:
            return True
        if cues.get("aspect") == "previous":
            spans = claim.get("evidence", {}).get("aspect", [])
            if not spans or any(s[0] != current or _slice(raw, s) not in _RECENT for s in spans):
                return True
        for arg in event["arguments"]:
            span = arg["span"]
            if arg["role"] == "time" and (span[0] != current or _slice(raw, span) not in _PRESENT):
                return True
    return False


def _relative_time(event, turn, raw):
    if event.get("attribution", {}).get("cues", {}).get("aspect") == "previous":
        return True
    for arg in event["arguments"]:
        span = arg["span"]
        if arg["role"] == "time" and (span[0] != turn or not _CALENDAR_DATE.fullmatch(_slice(raw, span))):
            return True
    return False


def living_materials(preview, observation):
    """Scope the current assistant pair and whole historical user materials separately.

    Chat versions have no UTC anchor for reinterpreting a relative time
    tomorrow. Veto the whole material before any counter trial. Keep the
    original coordinates, current text and diagnostic frames intact.
    """
    pas = preview["pas"]
    views = preview["consumer_views"]
    current = len(preview["sources"]) - 1
    claims = defaultdict(list)
    for event in views["core"]["events"]:
        claims[event["predicate"][0]].append(event)
    if observation and _outside_present(claims[current], current, pas["current"]["text"]):
        observation = None
    if not pas["context"]:
        return preview, observation
    by_turn = defaultdict(list)
    for event in views["emotion"]["events"]:
        by_turn[event["predicate"][0]].append(event)
    context, links = [], []
    for item, link in zip(pas["context"], preview["association"], strict=True):
        turn = item["turn"]
        raw = item["text"].encode("utf-16-le")
        if any(_relative_time(e, turn, raw) for e in claims[turn]):
            continue
        if any(e.get("emotion") or e.get("kind") in {"feeling", "emotion", "affect"}
               or _slice(raw, e["predicate"]) not in _OBSERVATIONS for e in by_turn[turn]):
            continue
        context.append(item)
        links.append(link)
    used = sum(utf16_length(item["text"]) for item in context)
    return dict(preview, association=links, pas=dict(pas, context=context, used_utf16=used)), observation


def _covered(raw, predicate, roles):
    """Decline a reading that leaves unreviewed words, e.g. a time or ironic tail."""
    remaining = bytearray(raw)
    for _, start, end in [predicate, *roles.values()]:
        remaining[2 * start:2 * end] = b" \x00" * (end - start)
    words = "".join(c for c in remaining.decode("utf-16-le") if c.isalnum())
    if not words:
        return True
    # Only an intervening degree modifier can be outside the reviewed spans.
    gap = raw[2 * roles["experiencer"][2]:2 * predicate[1]].decode("utf-16-le").strip()
    return words == gap and gap in {"很", "有点", "非常", "特别", "挺", "真的"}


def current_voice(preview, *, agent, now):
    """Join on host predicate and version, never on text similarity or a past turn."""
    views = preview["consumer_views"]
    current = len(preview["sources"]) - 1
    source = preview["sources"][current]
    reports = [e for e in views["emotion"]["self_reports"] if e["predicate"][0] == current]
    if not reports:
        return {"status": "unknown", "reason": "no_current_self_report"}
    # Do not choose between readings or express just one side of a mixed state.
    core = views["core"]
    if len(reports) != 1 or sum(e["predicate"][0] == current for e in core["events"]) != 1:
        return {"status": "unknown", "reason": "multiple_claims"}
    event = reports[0]
    predicate = event["predicate"]
    evidence = [item for item in core["personal_evidence"] if item["predicate"] == predicate]
    if (not source or len(evidence) != 1 or evidence[0]["source"] != source
            or source["speaker"] != preview["pas"]["current"]["speaker"]
            or not event.get("id") or not event.get("provenance")
            or event.get("ambiguous") or event.get("alternatives")):
        return {"status": "unknown", "reason": "unverified_source"}
    claim = evidence[0]
    arguments = claim["arguments"]
    roles = {a["role"]: a["span"] for a in arguments}
    if (len(roles) != len(arguments) or "experiencer" not in roles
            or roles.keys() - {"experiencer", "theme", "cause"}
            or any(a["source"] != source or a["span"][0] != current for a in arguments)):
        return {"status": "unknown", "reason": "unsupported_roles"}
    raw = preview["pas"]["current"]["text"].encode("utf-16-le")
    word = _slice(raw, predicate)
    if word not in _LINES or not _covered(raw, predicate, roles):
        return {"status": "unknown", "reason": "unsupported_reading"}
    # A theme can absorb a terminal reversal ("雪景才怪"). Reuse S90's
    # boundary-aware cue only to withhold voice, never to reverse the claim.
    tail = raw[2 * predicate[2]:].decode("utf-16-le")
    if any(contrast._TAIL.search(part) for part in tail.split()):
        return {"status": "unknown", "reason": "possible_reversal"}
    return {
        "status": "eligible", "origin": "emotion.self_reports", "scope": preview["scope"],
        "agent": agent, "lifetime": "current_message_version", "as_of_utc": now,
        "evidence": claim, "event_id": event["id"], "provenance": event["provenance"],
        "text": _LINES[word],
    }
