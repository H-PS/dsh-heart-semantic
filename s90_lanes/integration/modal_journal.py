"""Message-level scope candidates. Python offsets here, UTF-16 in ReportBook.

A credit can only restrict an existing version. These functions neither
decide truth nor turn a grammatical subject into a verified speaker.
"""
import re
import unicodedata

from s90_lanes.joint import modality
from s90_lanes.joint.scope import _MARK, _STOP, _report_before
from . import attribution38, clause73, qualifiers

# Only an unfinished, standalone attitude may take the next message.
_INTRO = re.compile(r"(?:我(?:自己)?)?(?:还|本来|原来|当时|刚才|一直|曾经|也)?\s*")
_DELIMITER = re.compile(r"\s*[:：]\s*")
_FINAL = re.compile(r"[。.!！;；\r\n]")
_DECORATION = re.compile(r"[^\w，,：:。.!！?？;；“”‘’「」『』\"＂']*")


def _layout(text, cue, base=0):
    """Transparent at a passage edge only. Punctuation and quotes are barriers."""
    if cue.kind == "blank":
        return True
    if cue.kind != "text":
        return False
    return all(ch.isspace() or ch in "\u200d\ufe0e\ufe0f" or unicodedata.category(ch) in ("So", "Sk")
               for ch in text[base + cue.start:base + cue.end])


def _attributed(text, cue, after=0):
    return any(after + link.start < cue.end() and cue.start() < after + link.end
               for link in attribution38._links(text[after:]))


def opening(text, cues, *, after=0, passage=False, qualified=False, clausal=False):
    """Expose only an unattributed opening to callers looking for live speech."""
    reading = forward_reading(text, cues, after=after, passage=passage, qualified=qualified, clausal=clausal)
    return reading[0] if reading and reading[1] == "modal_forward" else None


def forward_reading(text, cues, *, after=0, passage=False, qualified=False, clausal=False):
    scoped = forward_scope(text, cues, after=after, passage=passage, qualified=qualified, clausal=clausal)
    return scoped[:2] if scoped else None


def forward_scope(text, cues, *, after=0, passage=False, qualified=False, clausal=False):
    """Find a live trailing introduction, excluding attributed words.

    A quote begun in a previous message can close mid-clause here. Parse
    the remaining text in its own domain so a closing mark cannot start a
    new quotation. Return offsets into the original string in both cases.
    """
    passage = passage or clausal
    qualified = qualified or clausal
    if after:
        cues = list(attribution38._cues(text[after:], True, True, True))
    last = next((c for c in reversed(cues)
                 if c.kind != "blank" and not (passage and _layout(text, c, after))), None)
    if not last or last.kind != "text":
        return None
    right = after + last.end
    left = _DECORATION.match(text, after + last.start, right).end()

    def reading(cue):
        if _attributed(text, cue, after):
            return None
        if qualified:
            # A reporting verb may govern across a comma. Discarding this
            # reading would promote the next sentence to a personal claim.
            boundary = after + last.start
            if clausal and boundary > after and text[boundary - 1] in "，,":
                # The bounded walk respects explicit returns to live speech.
                ambiguous = clause73.owner_unknown(text, after, boundary)
            else:
                report = _report_before(text, boundary)
                ambiguous = report and report.start() >= after
            if ambiguous:
                return cue, "modal_owner_unknown", left, right
        return cue, "modal_forward", left, right

    if qualified:
        extra = qualifiers.opening(text, left, right)
        if clausal and not extra:
            extra = clause73.opening(text, left, right)
        if extra:
            return reading(extra)
    cue = modality._CUE.search(text, left, right)
    if not cue or not _INTRO.fullmatch(text, left, cue.start()):
        return None
    if cue.lastgroup not in ("belief", "imagined", "uncertain"):
        return None
    # Bare uncertainty may be an independent reply. Never turn it into
    # simultaneous permission to modify both neighbours.
    if not (_DELIMITER.fullmatch(text, cue.end(), right) or
            (cue.lastgroup == "belief" and cue.end() == right)):
        return None
    # A standalone text clause can itself be part of an unquoted report.
    return reading(cue)


def evaluation(text, *, passage=False, qualified=False, clausal=False):
    """Accept an explicit anaphor with a closed evaluation at the beginning."""
    passage = passage or clausal
    start = _DECORATION.match(text).end()
    stop = _FINAL.search(text, start)
    end = stop.start() if stop else len(text)
    if passage:
        # Use the same raw line boundaries as attribution and forward scope.
        # The reference must close before any following independent line.
        boundary = attribution38._LINE_BREAK.search(text, start, end)
        if boundary:
            end = boundary.start()
    cue = modality.backward_cue(text, start, end, require_ref=True)
    if (qualified or clausal) and not cue:
        cue = qualifiers.evaluation(text, start, end)
    if clausal and not cue:
        cue = clause73.evaluation(text, start, end)
    if passage and cue and _attributed(text, cue):
        return None
    return cue


def complement(text, cues, *, passage=False):
    """First independent sentence only. A quote is a separate attribution domain."""
    end = len(text)
    start = len(text) - len(text.lstrip())
    waiting = passage
    for cue in cues:
        if waiting and _layout(text, cue):
            start = cue.end
            continue
        if waiting:
            start = cue.start
            while start < cue.end and text[start].isspace():
                start += 1
            waiting = False
        if cue.kind != "text":
            end = cue.start
            break
    if start >= end:
        return None
    boundaries = (_STOP, _MARK, modality._RESET)
    if passage:
        boundaries += (attribution38._LINE_BREAK,)
    for pattern in boundaries:
        boundary = pattern.search(text, start, end)
        if boundary:
            end = boundary.start()
            if _FINAL.fullmatch(boundary.group()):
                end = boundary.end()
    if any(ch.isalnum() for ch in text[start:end]):
        return start, end
    return None
