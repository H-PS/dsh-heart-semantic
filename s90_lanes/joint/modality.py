"""Bounded, event-local modal operators. Never infer polarity from uncertainty."""
from collections import Counter
import re

from s90_integrated.schema import ContractError, utf16_offsets
from .scope import _context, _MARK, _PAUSE, _STOP


POLICIES = ("local", "bridge", "scoped")
_CUE = re.compile(
    r"(?P<uncertain>不(?:太|大|敢|能|很)?确定|不敢肯定|说不准|拿不准|搞不清|记不(?:清楚|清|得))"
    r"|(?P<belief>以为|误以为|怀疑|担心|推测|猜测|猜想|猜(?!谜|拳)|估计|恐怕)"
    r"|(?P<imagined>梦见|梦到|做梦|幻想|想象|想像|假装|装作|设想|假想)"
    r"|(?P<near_miss>差一?点儿?|险些|几乎|差一?些)"
    r"|(?P<modal>也许|或许|大概|可能|应该|似乎|好像|兴许|没准儿?|大约|说不定|仿佛|貌似)"
)
_CANCEL = re.compile(r"(?:没有|没|并不|从未|未曾|毫不|不再|不|无需|不必)\s*$")
_NOMINAL = re.compile(r"(?:的|性|程度|之中|这件事|这个词)")
_RESET = re.compile(r"结果|可我|可是|实际上|最终|最后|醒来|事实上|原来|反倒|而我|倒是")
_BACK_INTRO = re.compile(
    r"\s*(?P<ref>这(?:一?点|件事|个|些)?|那(?:件事|个|点)?)?\s*(?:我(?:自己)?|自己)?"
    r"(?:也|还|实在|真的|现在|已经)?(?:只是|不过是|仅仅是|是)?(?:我的)?\s*"
)
_BACK_END = re.compile(r"\s*(?:了|而已|罢了)?[呀啊呢吧嘛]?\s*")
_BACK_CUE = {"推测", "猜测", "猜想", "做梦", "幻想", "想象", "假想"}
_STATUS = {"imagined": "not_asserted", "near_miss": "not_asserted", "uncertain": "unknown"}


def backward_cue(text, left, right, *, require_ref=False):
    """A closed evaluation with no complement. Boundaries are Python offsets."""
    cue = _CUE.search(text, left, right)
    if not cue or (cue.lastgroup != "uncertain" and cue.group() not in _BACK_CUE):
        return None
    intro = _BACK_INTRO.fullmatch(text, left, cue.start())
    if (intro and (not require_ref or intro["ref"])
            and _BACK_END.fullmatch(text, cue.end(), right)):
        return cue
    return None


def _prefix(text, start, end, policy):
    left = max(0, start - 64)
    for boundary in (_STOP, _MARK, _RESET):
        for match in boundary.finditer(text, left, start):
            left = match.end()
    for cue in _CUE.finditer(text, left, end + 8):
        if cue.start() >= end:
            break
        # An operator split off as a predicate (e.g. 差 in 差点) is not
        # independent evidence. Preserve a genuine parent such as 梦见.
        if cue.start() >= start or cue.end() >= end:
            if cue.lastgroup not in ("near_miss", "modal"):
                continue
        # Negating the possibility of a proposition cannot confirm it.
        # Only an explicitly cancelled doubt loses its qualifying force.
        if cue.group() == "怀疑" and _CANCEL.search(text, left, cue.start()):
            continue
        if _NOMINAL.match(text, cue.end()):
            continue
        between = text[cue.end():start]
        direction = "local"
        if _PAUSE.search(between):
            if (policy == "local" or cue.lastgroup not in ("belief", "imagined", "uncertain")
                    or not re.fullmatch(r"(?:了|过)?\s*[，,:：][^，,:：、]*", between)):
                continue
            # A closed retrospective comment does not open a new complement.
            pause = _PAUSE.search(text, cue.end(), start)
            intro = max((m.end() for m in _PAUSE.finditer(text, left, cue.start())), default=left)
            if (_CANCEL.search(text, left, cue.start())
                    or backward_cue(text, intro, pause.start(), require_ref=True)
                    or (cue.lastgroup == "uncertain" and between.startswith("了"))):
                continue
            direction = "bridge"
        yield cue, direction


def _suffix(text, end):
    right = min(len(text), end + 48)
    first = _boundary(text, end, right)
    if not first or first.group() not in ("，", ",", "。", "."):
        return
    following = _boundary(text, first.end(), right)
    if not following and right != len(text):
        return  # truncated tail cannot prove closure
    stop = following.start() if following else right
    # A dangling cue introducing another clause cannot also look back.
    # Across sentences require an explicit reference to the prior assertion.
    require_ref = first.group() in ("。", ".") or bool(following and _PAUSE.fullmatch(following.group()))
    cue = backward_cue(text, first.end(), stop, require_ref=require_ref)
    if cue:
        yield cue, "suffix"


def _boundary(text, start, end):
    hits = (p.search(text, start, end) for p in (_STOP, _MARK, _PAUSE))
    return min((m for m in hits if m), key=lambda m: m.start(), default=None)


def trace(turns, predicate, policy):
    """Return ordered cue readings and source spans in original coordinates."""
    text, start, end = _context(turns, predicate)
    matches = list(_prefix(text, start, end, policy))
    if policy == "scoped":
        matches.extend(_suffix(text, end))
    if not matches:
        return [], []
    offsets = utf16_offsets(text)
    base = predicate[1] - offsets[start]
    readings = [[cue.lastgroup, direction] for cue, direction in matches]
    spans = [[predicate[0], base + offsets[cue.start()], base + offsets[cue.end()]]
             for cue, _ in matches]
    return readings, spans


def restrict(turns, predicate, decision, policy):
    readings, spans = trace(turns, predicate, policy)
    if not spans:
        return
    decision["scope"]["evidence"]["modality"] = spans
    decision["cues"]["modality"] = readings
    decision["memory_eligible"] = False
    if decision["factuality"] == "asserted":
        kind = readings[0][0]
        decision.update(factuality=_STATUS.get(kind, "possible"), unresolved=True,
                        reason="modal_" + kind)


def summary(events, policy):
    readings = [event["attribution"]["cues"].get("modality", []) for event in events]
    counts = Counter(direction for items in readings for _, direction in items)
    return dict(status="RUN", policy=policy, affected=sum(map(bool, readings)),
                **{key: counts[key] for key in ("local", "bridge", "suffix")})


def verify(result, turns, policy):
    """Reject missing, invented or misplaced evidence before projecting any views."""
    for event in result["events"]:
        readings, spans = trace(turns, event["predicate"], policy)
        claim = event["attribution"]
        if (("modality" in claim["evidence"]) != bool(spans)
                or ("modality" in claim["cues"]) != bool(readings)
                or claim["evidence"].get("modality", []) != spans
                or claim["cues"].get("modality", []) != readings):
            raise ContractError("invalid modal evidence")
        if spans and (event["memory_eligible"] is not False
                      or "asserted" in (event["status"], event["factuality"], claim["claim_factuality"])
                      or any(arg["status"] == "asserted" for arg in event["arguments"])):
            raise ContractError("unsafe modal claim")
    info = result["diagnostics"].get("modality")
    expected = summary(result["events"], policy)
    if (type(info) is not dict or info != expected
            or any(type(info[key]) is not type(value) for key, value in expected.items())):
        raise ContractError("invalid modality metadata")
