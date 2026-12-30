"""Build immutable, JSON-encodable snapshots linked to original UTF-16 spans."""
from __future__ import annotations

from collections import defaultdict

from .attribution38 import in_report, report_ranges


def _readonly(*args, **kwargs):
    raise TypeError("consumer views are read-only")


class _ViewDict(dict):
    __setitem__ = __delitem__ = __ior__ = _readonly
    clear = pop = popitem = setdefault = update = _readonly


class _ViewList(list):
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _readonly
    append = clear = extend = insert = pop = remove = reverse = sort = _readonly


_CONTAINERS = (dict, list, tuple)


def _freeze(value):
    if isinstance(value, dict):
        return _ViewDict({k: _freeze(v) if isinstance(v, _CONTAINERS) else v
                          for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        # Copy integer spans in one step, including the turn of origin.
        if len(value) == 3 and type(value[0]) is int and type(value[1]) is int and type(value[2]) is int:
            return _ViewList(value)
        return _ViewList(map(_freeze, value))
    return value


class _ReportRanges(dict):
    """Scan each referenced turn once, only when a grant needs checking."""

    def __init__(self, turns):
        super().__init__()
        self.turns = turns

    def __missing__(self, turn):
        ranges = report_ranges(self.turns[turn]["text"])
        self[turn] = ranges
        return ranges


def _unquoted_text(turns, span):
    turn, start, end = span
    raw = turns[turn]["text"].encode("utf-16-le")
    prefix = raw[:2 * start].decode("utf-16-le")
    text = raw[2 * start:2 * end].decode("utf-16-le")
    if any(mark in text for mark in '“”‘’「」『』"＂'):
        return None
    if any(prefix.count(mark) % 2 for mark in '"＂'):
        return None
    if any(prefix.count(left) > prefix.count(right) for left, right in ("“”", "‘’", "「」", "『』")):
        return None
    return text


_SELF_SOURCES = ("self", "speaker", "user")
_SUBJECTS = ("actor", "experiencer")
_RISKS = ("negated", "quoted", "reported", "hypothetical", "revoked", "retracted", "cancelled")
_ASSERTIVE_ASPECTS = ("perfective", "previous", "sentence_final")


def _claim_veto(event):
    """Nested claim evidence can withhold permission, never grant it.

    A pending tracker revision also suspends use. It does not establish
    cancellation. The original frame and its trace remain visible in Core.
    """
    # Joint emits source_span only for an explicit report source. A separate
    # speaker label cannot turn that attribution into personal experience.
    if ("revision_provenance" in event or event.get("source_span") is not None
            or event.get("reporter_mention") is not None
            or any(event.get(k) for k in ("ambiguous_source", "ambiguous", "alternatives"))
            or event.get("source") not in _SELF_SOURCES
            or event.get("subject_is_self", True) is not True
            or any(event.get(key, False) is not False for key in _RISKS)):
        return True
    support = event.get("support", {})
    if (not isinstance(support, dict) or support.get("sources") or support.get("alternatives")
            or support.get("target", event["predicate"]) != event["predicate"]
            or support.get("stance", "affirmed") != "affirmed"
            or support.get("modality", "actual") != "actual"
            or support.get("polarity", "positive") != "positive"):
        return True
    if "subject" in support:
        subject = support["subject"]
        if (not isinstance(subject, dict) or subject.get("relation") != "self"
                or subject.get("antecedent") is not None
                or [a["span"] for a in event["arguments"] if a["role"] in _SUBJECTS] != [subject.get("span")]):
            return True
    claim = event.get("attribution", {})
    if (not isinstance(claim, dict)
            or claim.get("claim_source", event["source"]) not in _SELF_SOURCES
            or claim.get("claim_factuality", "asserted") != "asserted"
            or claim.get("reason", "speaker_assertion") not in ("speaker_assertion", "double_negation_resolved")):
        return True
    cues, evidence = claim.get("cues", {}), claim.get("evidence", {})
    if not isinstance(cues, dict) or not isinstance(evidence, dict):
        return True
    if (("aspect" in cues and cues["aspect"] not in _ASSERTIVE_ASPECTS)
            or (evidence.get("aspect") and "aspect" not in cues)
            or any(cues.get(k) for k in ("reporting", "quote", "hypothesis", "plan",
                                  "question", "imperative", "rhetorical"))
            or evidence.get("quoted") or evidence.get("hypothetical")
            or "modality" in evidence or "modality" in cues):
        return True
    if cues.get("negation") or evidence.get("negated"):
        return not (claim.get("reason") == "double_negation_resolved"
                    and cues.get("double_negation") is True
                    and all(isinstance(items, list) and len(items) == 2 for items in
                            (cues.get("negation", [None, None]), evidence.get("negated", [None, None]))))
    return False


def _pending(argument):
    # v1 allows the omission of status. An explicit non-assertion is different.
    return (argument.get("status", "asserted") != "asserted"
            or argument.get("unresolved", False) is not False)


def _personal(event, turns, self_speaker, reports):
    if (event.get("memory_eligible") is not True or event.get("factuality") != "asserted"
            or event["status"] != "asserted" or event["unresolved"] is not False
            or _claim_veto(event)):
        return False
    turn = event["predicate"][0]
    speaker = turns[turn]["speaker"]
    if (speaker != self_speaker or event.get("speaker", speaker) != speaker
            or in_report(event["predicate"], reports)
            or _unquoted_text(turns, event["predicate"]) is None):
        return False
    has_subject = False
    for arg in event["arguments"]:
        origin = arg["span"][0]
        if (_pending(arg) or arg.get("ambiguous_source") or arg.get("antecedent") is not None
                or origin > turn or turns[origin]["speaker"] != speaker
                or arg.get("speaker", speaker) != speaker or any(arg.get(key) for key in _RISKS)):
            return False
        if arg["role"] in _SUBJECTS:
            has_subject = True
            if (in_report(arg["span"], reports)
                    or _unquoted_text(turns, arg["span"]) not in ("我", "我自己", "本人")):
                return False
    return has_subject or event["source"] == "self" or event.get("subject_is_self") is True


def _object_echoes(frames, personal, turns):
    """Find bare re-proposals of an already grounded local object.

    Never suppress the original event stream. A repeated object can also
    attract an unknown historical link to the identical surface. Require
    that exact repetition and never import a historical role as evidence.
    """
    owners = defaultdict(set)
    for frame in personal:
        turn, _, end = frame["predicate"]
        args = frame["arguments"]
        if any(a["span"][0] != turn or a.get("status") != "asserted" for a in args):
            continue
        subjects = [tuple(a["span"]) for a in args if a["role"] in _SUBJECTS]
        for arg in args:
            if arg["role"] == "theme" and arg["span"][1] >= end and subjects:
                owners[tuple(arg["span"])].update(subjects)
    if not owners:
        return
    for frame in frames:
        span = frame["predicate"]
        subjects = owners.get(tuple(span))
        if (not subjects or _claim_veto(frame) or frame["factuality"] != "asserted"
                or frame.get("speaker", turns[span[0]]["speaker"]) != turns[span[0]]["speaker"]):
            continue
        args = frame["arguments"]
        speaker = turns[span[0]]["speaker"]
        if not args or any(any(a.get(k) for k in _RISKS) or a.get("unresolved", False) is not False
                           or a.get("speaker", speaker) != speaker for a in args):
            continue
        if (frame["memory_eligible"] is True and frame["unresolved"] is False
                and frame["status"] == "asserted" and all(
                    a["role"] in _SUBJECTS and tuple(a["span"]) in subjects
                    and a.get("status") == "asserted"
                    for a in args)):
            yield frame
        elif (frame["memory_eligible"] is False and frame["unresolved"] is True
              and frame["status"] == "unknown" and any(a["role"] == "theme" for a in args)
              and all(a.get("status") == "unknown" and (
                  (a["role"] in _SUBJECTS and tuple(a["span"]) in subjects)
                  or (a["role"] == "theme" and a["span"][0] < span[0]
                      and turns[a["span"][0]]["speaker"] == turns[span[0]]["speaker"]
                      and _unquoted_text(turns, a["span"]) == _unquoted_text(turns, span)))
                      for a in args)):
            yield frame


def _ambiguity(result):
    """Find distinct fillers for one slot and overlapping predicate alternatives."""
    first = {}
    ambiguous = set()
    for item in result["argument_candidates"]:
        predicate, span = tuple(item["predicate"]), tuple(item["span"])
        if first.setdefault((predicate, item["role"]), span) != span:
            ambiguous.add(predicate)
    previous = None
    for p in sorted(tuple(c["predicate"]) for c in result["candidates"]):
        if previous and previous[0] == p[0] and previous[2] > p[1]:
            ambiguous.update((previous, p))
            if previous[2] >= p[2]:
                continue
        previous = p
    return ambiguous


def consumer_views(result, turns, *, self_speaker, threshold):
    # Share frozen frames across consumers, separate from the mutable v1 payload.
    frames = _freeze(result["events"])
    ambiguous = _ambiguity(result) if frames else set()
    ranges = _ReportRanges(turns)
    personal = [frame for frame in frames if _personal(frame, turns, self_speaker, ranges)]
    echoes = {id(e) for e in _object_echoes(frames, personal, turns)}
    attention = _ViewList(
        e for e in frames if e["unresolved"] or e["status"] in ("unknown", "possible")
        or e["confidence"] < threshold or tuple(e["predicate"]) in ambiguous
        or e.get("alternatives") or e.get("ambiguous")
        or id(e) in echoes or any(_pending(a) or a.get("confidence", 1) < threshold for a in e["arguments"])
    )
    settled = {tuple(e["predicate"]) for e in frames}
    settled.difference_update(tuple(e["predicate"]) for e in attention)
    emotion = _ViewList(
        e for e in frames if e.get("kind") in ("feeling", "mental", "emotion", "affect")
        or e.get("emotion") or any(a["role"] == "experiencer" for a in e["arguments"])
    )
    life = _ViewList(e for e in personal if id(e) not in echoes)
    own = {id(e) for e in life}
    reports = _ViewList(e for e in emotion if id(e) in own)
    return _ViewDict(
        core=_ViewDict(events=frames),
        emotion=_ViewDict(events=emotion, self_reports=reports),
        attention=_ViewDict(
            events=attention,
            candidates=_freeze([c for c in result["candidates"]
                                if tuple(c["predicate"]) not in settled or c["confidence"] < threshold]),
            argument_candidates=_freeze([a for a in result["argument_candidates"]
                                         if tuple(a["predicate"]) not in settled
                                         or a.get("confidence", 1) < threshold]),
        ),
        life=_ViewDict(events=life),
    )
