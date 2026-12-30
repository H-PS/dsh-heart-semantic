"""Directional attribution in an authorized projection of a versioned journal.

A credit is evidence against personal use. It never identifies a real speaker.
All coordinates returned here refer to the active decoder window.
"""
from collections import defaultdict

from s90_integrated.schema import utf16_offsets

from . import attribution38 as attribution


class Forward:
    """One speaker's quote and adjacent heading state, with no stored prose."""

    def __init__(self):
        self.closing = []
        self.heading = self.quote_origin = None

    def advance(self, i, text, offsets, *, adjacent, inaccessible=False):
        if not adjacent:
            self.heading = None
        end = 0
        origin = reason = None
        if inaccessible:
            end = len(text)
            reason = "predecessor_unavailable"
        elif self.heading:
            # A bare header attaches to one delivery only. Do not let it
            # overrun a clear return to live speech or an explicit end.
            end = len(text)
            origin, reason = self.heading, "pending_report"
            first = len(text) - len(text.lstrip())
            for cue in attribution._cues(text, True, True, True):
                if cue.kind == "quote" and cue.start <= first:
                    end = cue.end
                    break
                if cue.kind == "live":
                    end = min(end, cue.start)
                if cue.kind in ("all", "many"):
                    end = cue.start
                    break
                if cue.kind in ("end", "last"):
                    end = min(end, cue.start)
                    break
        inherited = bool(self.closing)
        if inherited:
            end = len(text)
            origin, reason = self.quote_origin, "open_quote"
        for j, char in enumerate(text):
            if self.closing and self.closing[-1] == char:
                self.closing.pop()
                if inherited and not self.closing:
                    end = j + 1
                    inherited = False
            elif char in attribution._PAIRS:
                if not self.closing:
                    self.quote_origin = [i, offsets[j], offsets[j + 1]]
                self.closing.append(attribution._PAIRS[char])
        self.heading = None
        if not self.closing:
            # A completed quotation or a header with existing content does
            # not attach to an independent subsequent message.
            tail = end if reason == "open_quote" else 0
            for cue in attribution._cues(text[tail:], True, True, True):
                if cue.kind != "blank":
                    self.heading = ([i, offsets[tail + cue.start], offsets[tail + cue.end]]
                                    if cue.kind == "head" else None)
        if end:
            return dict(reason=reason, origin=origin, content=[i, 0, offsets[end]])


def _tail(text, cues):
    """Return starts of the trailing sentence and passage, and whether it can extend."""
    sentence = passage = None
    new_sentence = extend = True
    pending_break = False
    for cue in cues:
        if cue.kind == "blank":
            # A trailing separator cannot become a sentence. Commit the
            # paragraph boundary only when another passage actually starts.
            pending_break = True
            continue
        if cue.kind != "text":
            # Do not jump over a quote, attribution, blank line or explicit
            # return to live speech when walking a passage backwards.
            sentence = passage = None
            extend = False
            new_sentence = True
            continue
        if not any(ch.isalnum() for ch in text[cue.start:cue.end]):
            # Standalone decoration stays in the original UTF-16 range.
            continue
        if pending_break:
            passage = None
            extend = pending_break = False
            new_sentence = True
        start = cue.start
        while start < cue.end and text[start].isspace():
            start += 1
        if passage is None:
            passage = start
        if new_sentence or cue.indent is not None or sentence is None:
            sentence = start
        new_sentence = text[cue.end - 1] in "。！？!?；;"
    return sentence, passage, extend


def captions(rows, order, forward):
    """Resolve explicit replies by version and implicit ones by delivery order.

    A singular credit covers the last sentence. An aggregate can reach a
    contiguous block. An explicit reply is bounded by its named message.
    """
    ordinals = {key: i for i, key in enumerate(order)}
    positions = [ordinals[r["id"], r["version"], r["speaker"]] for r in rows]
    suspended = {edge["content"][0] for edge in forward}
    targets = {}
    tails = []
    for i, row in enumerate(rows):
        text = row["text"]
        offsets = utf16_offsets(text)
        cues = list(attribution._cues(text, True, True, True))
        first = next((cue for cue in cues if cue.kind != "blank"), None)
        sentence, passage, extend = _tail(text, cues)
        tails.append((None if sentence is None else offsets[sentence],
                      None if passage is None else offsets[passage], offsets[-1], extend))
        if i and i not in suspended and first and first.kind in ("last", "all", "many"):
            explicit = "reply_to" in row
            if explicit:
                target = targets.get(tuple(row["reply_to"]))
            else:
                target = i - 1 if positions[i] == positions[i - 1] + 1 else None
            origin = [i, offsets[first.start], offsets[first.end]]
            while target is not None and rows[target]["speaker"] == row["speaker"]:
                last, block, end, continuous = tails[target]
                start = last if first.kind == "last" else block
                if start is None:
                    break
                yield dict(reason="caption_" + first.kind, origin=origin, content=[target, start, end])
                if (explicit or first.kind == "last" or not continuous or target in suspended
                        or "reply_to" in rows[target] or not target
                        or positions[target] != positions[target - 1] + 1):
                    break
                target -= 1
        targets[row["id"], row["version"]] = i


def _ranges(edges):
    """Normalize the union for overlap checks, retain the original edges for audit."""
    pending = defaultdict(list)
    for edge in edges:
        i, start, end = edge["content"]
        pending[i].append((start, end))
    ranges = defaultdict(list)
    for i, spans in pending.items():
        merged = ranges[i]
        for start, end in sorted(spans):
            if merged and merged[-1][1] >= start:
                merged[-1] = merged[-1][0], max(merged[-1][1], end)
            else:
                merged.append((start, end))
    return dict(ranges)


def dependents_of(rows, ranges, *, visible=None):
    """Propagate restrictions in delivery order, even through replies with no events."""
    blocked = set()
    dependents = set()
    for i, row in enumerate(rows):
        if visible is not None and i not in visible:
            continue
        if tuple(row.get("reply_to", ())) in blocked:
            dependents.add(i)
        if i in ranges or i in dependents:
            blocked.add((row["id"], row["version"]))
    return dependents


def restrict(views, rows, edges):
    """Veto intersecting events, whole PAS materials and dependent replies separately."""
    ranges = _ranges(edges)
    dependents = dependents_of(rows, ranges)

    def keep(event):
        spans = [event["predicate"], *(arg["span"] for arg in event["arguments"])]
        return not any(span[0] in dependents or
                       (span[0] in ranges and attribution.in_report(span, ranges)) for span in spans)

    life = [e for e in views["life"]["events"] if keep(e)]
    reports = [e for e in views["emotion"]["self_reports"] if keep(e)]
    personal = dict(views, life=dict(events=life), emotion=dict(views["emotion"], self_reports=reports))
    # PAS transports whole messages. A remaining personal clause must never
    # cause an adjacent report or an unresolved prefix to be packed with it.
    clean = [e for e in life if e["predicate"][0] not in ranges]
    return personal, dict(personal, life=dict(events=clean))
