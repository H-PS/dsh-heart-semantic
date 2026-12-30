"""Resolve speech credits against a bounded history of decoded propositions."""
from collections import defaultdict, deque
import re

from s90_integrated.schema import utf16_length, utf16_offsets
from s90_lanes.argument import voice
from s90_lanes.integration import attribution38, discourse90, report_scope
from s90_lanes.joint import modality, scope
from .controls import HORIZON, MAX_ANCHORS
from .repairs import ClaimReference

_CAPTION = re.compile(
    rf"\s*(?:(?P<relative>{discourse90._REFERENCE})|"
    r"(?P<description>[\w\U00010000-\U0010ffff]{2,64}?)的?[那这]一?句话?)"
    rf"\s*[，,]?\s*(?:其实|就|才)?(?:(?:是|来自|出自)(?P<owner>[\w·]{{1,12}}?)"
    rf"|(?P<disclaim>并?不是|并非)我(?:自己|本人)?){discourse90._VOICE}"
    r"[。！!；;\s]*"
)


def _credit(t, text, offsets, start=0, end=None):
    end = len(text) if end is None else end
    match = _CAPTION.fullmatch(text, start, end)
    if not match or discourse90._NON_ASSERTION.search(text, start, end):
        return None
    cue = [t, offsets[start], offsets[end]]
    if match["disclaim"]:
        left, right = match.span("disclaim")
        credit = dict(kind="disclaimer", span=None, cue=cue, polarity="negative",
                      negation=[[t, offsets[left], offsets[right]]])
    else:
        if match["owner"] in voice._SELF or scope._NEGATION.search(match["owner"]):
            return None
        left, right = match.span("owner")
        credit = dict(kind="caption", span=[t, offsets[left], offsets[right]], cue=cue)
    return credit, match.span("description") if match["description"] else None


def _forward(turns, edge):
    t, start, end = edge["origin"]
    opened = edge["reason"] == "open_quote"
    # Locate the reporting predicate at the edge of the original heading,
    # never by searching for a person in the delivered quotation.
    boundary = start if opened else end
    prefix = voice.surface(turns, (t, 0, boundary))
    verb = scope._report_before(prefix, len(prefix))
    cue, span = edge["origin"], None
    if verb:
        cue = [t, utf16_length(prefix[:verb.start()]), utf16_length(prefix[:verb.end()])]
        span = voice.reporter(turns, cue)
    if not opened:
        scope_info = scope.proposition_scope(turns, cue)
        if (scope_info["negated"] or scope_info["hypothetical"] or scope_info["quoted"]
                or modality.trace(turns, cue, "local")[0]):
            return None
    return dict(kind=edge["reason"], cue=cue, span=span, content=edge["content"])


def _named(turns, t, reference, history):
    for event in history:
        p = event["predicate"]
        if turns[p[0]]["speaker"] != turns[t]["speaker"] or t - p[0] >= HORIZON:
            continue
        for a in event["arguments"]:
            if a["role"] not in ("theme", "location") or a["span"][0] != p[0]:
                continue
            link = reference.link(turns, t, p, a["span"])
            # A single character alone is not a referent. Require a complete
            # verb-object expression whose two parts share a decoded frame.
            if not link and len(voice.surface(turns, a["span"])) == 1:
                left, right = reference.bounds
                text = turns[t]["text"]
                verb, term = voice.surface(turns, p), voice.surface(turns, a["span"])
                if text[left:right] in (verb + term, verb + "了" + term, verb + "过" + term):
                    link = dict(original=a["span"], mention=[t, utf16_length(text[:right-1]),
                                                            utf16_length(text[:right])])
            if link:
                yield tuple(p), link
                break


def _covered(events, content):
    t, left, right = content
    for event in events:
        p = event["predicate"]
        if p[0] == t and left <= p[1] and p[2] <= right:
            yield tuple(p)


def collect(turns, events):
    """Separate adjacent deliveries from named links. Never use recency as a fallback."""
    by_turn = defaultdict(list)
    for e in events:
        by_turn[e["predicate"][0]].append(e)
    links = defaultdict(list)
    history = deque(maxlen=MAX_ANCHORS)
    last_sentence = None
    forward = report_scope.Forward()
    for t, row in enumerate(turns):
        text = row["text"]
        offsets = utf16_offsets(text)
        adjacent = t > 0 and row["speaker"] == turns[t-1]["speaker"]
        if not adjacent or (forward.closing and t - forward.quote_origin[0] >= HORIZON):
            forward = report_scope.Forward()
        edge = forward.advance(t, text, offsets, adjacent=adjacent)
        if edge:
            source = _forward(turns, edge)
            if source:
                for key in _covered(by_turn[t], edge["content"]):
                    links[key].append(source)

        parsed = None if edge else _credit(t, text, offsets)
        if parsed:
            credit, bounds = parsed
            if not bounds:
                if adjacent and last_sentence:
                    for key in _covered(by_turn[t-1], last_sentence):
                        links[key].append(dict(credit, content=last_sentence))
            else:
                ref = ClaimReference(bounds)
                hits = list(_named(turns, t, ref, history))
                for key, target in hits:
                    kind = "named_caption" if credit["span"] else "disclaimer"
                    links[key].append(dict(credit, kind=kind, target=target,
                                           pending=len(hits) > 1))
                # A decoder may emit the mentioned action again inside the
                # caption. It is a mention, never a second occurrence.
                content = [t, offsets[bounds[0]], offsets[bounds[1]]]
                for key in _covered(by_turn[t], content):
                    links[key].append(dict(credit, kind="mention", content=content))
            last_sentence = None
            continue

        cues = discourse90.refine(text, list(attribution38._cues(text, True, True, True)))
        if not edge and not forward.closing:
            final = next((c for c in reversed(cues) if c.kind != "blank"), None)
            if final and final.kind == "head":
                forward.heading = [t, offsets[final.start], offsets[final.end]]
            for segment in attribution38._links(text, cues=cues):
                tail = segment.tail
                if not tail or tail.kind != "last":
                    continue
                parsed = _credit(t, text, offsets, tail.start, tail.end)
                if parsed and not parsed[1]:
                    content = [t, offsets[segment.start], offsets[segment.end]]
                    for key in _covered(by_turn[t], content):
                        links[key].append(dict(parsed[0], content=content))
        start, _, _ = report_scope._tail(text, cues)
        last_sentence = [t, offsets[start], offsets[-1]] if start is not None else None
        history.extend(by_turn[t])
    return links
