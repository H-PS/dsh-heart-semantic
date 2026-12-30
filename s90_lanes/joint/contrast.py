"""Optional local focus and denial operators with bounded competing targets.

Borrow directional scope, pseudo-cue and termination semantics from ConText.
No shared runtime state. All input/output coordinates outside resolve are UTF-16.
"""
from bisect import bisect_left
from collections import Counter, defaultdict
import re

from s90_integrated.schema import ContractError
from s90_lanes.argument.spans import PERSON, PLACE, TIME
from .scope import _last

POLICY = "contrast-v1"
KINDS = ("focus", "denial", "reversal", "nested", "qualified")
_HEAD = re.compile(r"并不是|并非|不是|否认|何曾")
_CANCEL = re.compile(r"(?:从未|从来没(?:有)?|不|未曾?|没(?:有)?|并非|不是|岂|要|是否|不能|难以|无法|从不|没有必要)$")
_PERSON = re.compile(rf"(?:{PERSON.pattern}|咱们|本人)")
_BRIDGE = re.compile(
    rf"(?:(?:{TIME.pattern}|当时)的?)?(?P<subject>{_PERSON.pattern})"
    rf"(?:(?:{TIME.pattern}|亲自|自己|刚|当时))?"
    rf"(?:(?:给|替|帮|为|向){_PERSON.pattern}|[在从](?P<place>[\u3400-\u9fff]{{1,6}}))?"
)
_TAIL = re.compile(
    r"(?P<body>[\u3400-\u9fff]{0,6}?)[ \t　]*[，,]?[ \t　]*"
    r"(?P<cue>才怪|这话不对|这事是假的)(?=$|[。！!；;…\r\n”’」』])"
)
# A perfective object may run up to a terminal retraction. A new subject,
# modal, aspect change or predicate breaks that link even without punctuation.
_RESTART = re.compile(r"[我你他她它不没未而又再就才却过了的还会能得真也都想敢让要很]|然后|马上|已经")
_RESULT = re.compile(r"得[着到起下住动懂好]")


def targets(candidates):
    """Index primary proposals before joint boosting. Alternatives cannot split scope."""
    groups = defaultdict(list)
    for item in candidates:
        if "fusion:alternative" not in item["evidence"]:
            t, start, _ = item["span"]
            groups[t].append(start)
    return {t: sorted(starts) for t, starts in groups.items()}


def _bridge(text):
    parsed = _BRIDGE.fullmatch(text)
    if not parsed:
        return False
    place = parsed["place"]
    return not place or (PLACE.search(place) and not _RESTART.search(place))


def resolve(text, left, start, end, negatives, offsets, base, starts):
    """Return a scope type and local Python slices before conversion to UTF-16."""
    if len(negatives) >= 2:
        return None, negatives, []
    stop = negatives[0][0] if negatives else start
    head = _last(_HEAD, text, max(left, stop - 24), stop) if stop <= start else None
    if head:
        gap = text[head.end():stop]
        cue = head.group()
        cancel = _CANCEL.search(text, left, head.start())
        if cue == "否认" and gap.startswith(("了", "过")):
            gap = gap[1:]
        if cue == "何曾":
            if not negatives and not gap and not cancel:
                return "denial", [head.span()], []
        elif _bridge(gap):
            if cue == "否认" and cancel:
                # The outer operator qualifies the speech act, not the
                # embedded proposition. It cannot prove its occurrence.
                return "qualified", negatives, [cancel.span(), head.span()]
            if not cancel and not negatives:
                return ("denial" if cue == "否认" else "focus"), [head.span()], []
            # Keep both operators but don't promote a newly discovered
            # cancellation to a personal assertion.
            if (not cancel and cue != "否认" and negatives
                    and text[slice(*negatives[0])] in ("不", "没", "没有", "未")):
                return "nested", [head.span(), *negatives], []
    if negatives:
        return None, negatives, []

    tail = _TAIL.match(text, end)
    if tail:
        body = tail["body"]
        if body and not _RESULT.fullmatch(body):
            if body[0] not in "过了" or _RESTART.search(body[1:]):
                return None, negatives, []
        next_index = bisect_left(starts, base + offsets[end])
        if next_index == len(starts) or starts[next_index] >= base + offsets[tail.start("cue")]:
            return "reversal", [tail.span("cue")], []
    return None, negatives, []


def summary(events):
    counts = Counter(e["attribution"].get("contrast") for e in events)
    return dict(status="RUN", policy=POLICY, **{k: counts[k] for k in KINDS})


def verify(result, turns, candidates):
    """Rebind cue kind, polarity and exact source spans before exporting views."""
    from .scope import proposition_scope

    positions = targets(candidates)
    for event in result["events"]:
        p = event["predicate"]
        scope = proposition_scope(turns, p, contrast_targets=positions)
        claim = event["attribution"]
        kind = scope.get("contrast")
        evidence = scope["evidence"]["negated"]
        if (claim.get("contrast") != kind or event["negated"] is not scope["negated"]
                or claim["evidence"]["negated"] != evidence
                or claim["evidence"].get("qualification") != scope["evidence"].get("qualification")
                or any(event[k] is not scope[k] or claim["evidence"][k] != scope["evidence"][k]
                       for k in ("quoted", "hypothetical"))
                or claim["cues"]["double_negation"] is not scope["double_negation"]):
            raise ContractError("unverified polarity")
        if kind:
            raw = turns[p[0]]["text"].encode("utf-16-le")
            cues = [raw[lo*2:hi*2].decode("utf-16-le") for _, lo, hi in evidence]
            if (cues != claim["cues"]["negation"] or event["memory_eligible"] is not False
                    or "asserted" in (event["factuality"], event["status"], claim["claim_factuality"])
                    or any(a["status"] == "asserted" for a in event["arguments"])):
                raise ContractError("unsafe contrast decision")
    info = result["diagnostics"].get("contrastive_negation")
    expected = summary(result["events"])
    if (type(info) is not dict or info != expected
            or any(type(info[k]) is not type(v) for k, v in expected.items())):
        raise ContractError("invalid polarity metadata")
