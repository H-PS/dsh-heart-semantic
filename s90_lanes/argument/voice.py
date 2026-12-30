"""Bind person mentions to a clause or a reporting predicate in original coordinates."""
import re

from s90_integrated.schema import utf16_length
from s90_lanes.joint.scope import _MARK, _PAUSE, _REPORT, _STOP, _context, report_details
from .spans import MARK, MODAL, PERSON, PREFIX_ROLE, TIME, animate

_SELF = {"我", "我自己", "本人", "我本人"}
_PERSON = rf"(?:我自己|我本人|本人|{PERSON.pattern})"
_DIRECTED = re.compile(rf"(?P<agent>{_PERSON})(?:对|向|跟){_PERSON}$")
_HEAD = re.compile(rf"\W*(?:(?:{TIME.pattern}|如果|要是|假如|所以|然后|至于|那|而)\W*){{0,3}}"
                   rf"(?P<subject>{_PERSON})(?!的|们|家)")
_BOUNDARY = re.compile(f"(?:{_MARK.pattern})|(?:{_PAUSE.pattern})|(?:{_STOP.pattern})")


def surface(turns, span):
    t, a, b = span
    return turns[t]["text"].encode("utf-16-le")[2*a:2*b].decode("utf-16-le")


def relation(turns, span, first_person="self"):
    if not span:
        return "unknown"
    word = surface(turns, span)
    if word in _SELF:
        return first_person
    if word in {"我们", "自己", "大家", "咱"}:
        return "unknown"
    return "other"


def reporter(turns, cue):
    """A directed report takes its agent, never the recipient or the whole prefix."""
    _, _, span = report_details(turns, [cue])
    if span:
        name = surface(turns, span)
        boundary = max((m.end() for pattern in (_REPORT, _STOP) for m in pattern.finditer(name)),
                       default=0)
        if boundary:
            span[1] += utf16_length(name[:boundary])
            name = name[boundary:]
        if not name or MODAL.fullmatch(name) or TIME.fullmatch(name):
            return None
        directed = _DIRECTED.fullmatch(name)
        if directed:
            return [span[0], span[1], span[1] + utf16_length(directed["agent"])]
        if (re.search(r"对|向|跟|是否|如果|假如|可能|据说|没|不|并未", name)
                or name in {"听", "有人", "据", "大家", "别人", "自己", "谁"}):
            return None
    return span


def subject(turns, event, sources, *, ambiguous=False):
    """Only direct discourse shifts the referent of first person.

    A selected role outside this complement, including a historical filler or
    the agent of 'say', cannot identify its subject. A missing role can still
    have an explicit clause-initial person mention. Never add a role to a frame.
    """
    t, start, _ = p = event["predicate"]
    text, end, _ = _context(turns, p)
    left = max((m.end() for m in _BOUNDARY.finditer(text, 0, end)), default=0)
    lower = start - utf16_length(text[left:end])
    voice = "unknown" if ambiguous else "self"
    for edge in sources:
        if edge["kind"] != "indirect":
            voice = edge["relation"]
        turn, _, stop = edge["cue"]
        if turn == t and stop <= start:
            lower = max(lower, stop)
    # A passive agent or a pivot is the subject of the embedded action.
    # Recipient markers leave the matrix subject in force.
    prefix = surface(turns, (t, lower, start))
    pivot = max((m.end() for m in MARK.finditer(prefix) if PREFIX_ROLE.get(m[0]) == "actor"),
                default=0)
    lower += utf16_length(prefix[:pivot])
    prefix = prefix[pivot:]
    roles = {tuple(a["span"]) for a in event["arguments"]
             if a["role"] in ("actor", "experiencer") and a["span"][0] == t
             and lower <= a["span"][1] < a["span"][2] <= start}
    match = _HEAD.match(prefix)
    if match:
        lo, hi = match.span("subject")
        span = [t, lower + utf16_length(prefix[:lo]), lower + utf16_length(prefix[:hi])]
        # The initial 我 of 我同事 is a possessor inside the selected role.
        if len(roles) == 1:
            selected = next(iter(roles))
            if (selected[1] == span[1] and selected[2] > span[2]
                    and animate(surface(turns, selected))):
                span = list(selected)
        basis = "role" if tuple(span) in roles else "clause"
    elif len(roles) == 1:
        span = list(next(iter(roles)))
        word = surface(turns, span)
        before = surface(turns, (t, lower, span[1]))
        after = surface(turns, (t, span[2], start))
        if (not animate(word) or before.endswith(("对", "给", "替", "帮", "让", "向", "请"))
                or after.startswith(("的", "们", "家"))):
            span = None
        basis = "role"
    else:
        span = None
    return dict(span=span, relation=relation(turns, span, voice), basis=basis if span else "unbound")
