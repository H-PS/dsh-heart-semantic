"""One-hop continuation hypotheses, each licensed by one earlier frame."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import exp, log
import re

from baselines.s89_b.lattice import KINDS
from s90_integrated.schema import utf16_length
from s90_lanes.argument.link import _QUANTITY, _SLOTS, _SUBJECT, _WINDOW
from s90_lanes.argument.readings import Reading, condition_question
from s90_lanes.argument.spans import (
    EXIST, INTRANSITIVE, NUMBER, RESULTATIVE, THIRD, TOOL, Proposal, Span, animate,
)
from s90_lanes.argument.subject_type import _DEGREE
from s90_lanes.crossturn.api import CANCEL_CUES, SWITCH_CUES, _indirect, _is_correction
from s90_lanes.crossturn.repairs import _OPERATION
from s90_lanes.joint.scope import _REPORT


@dataclass(frozen=True)
class Inherited(Proposal):
    source: Span
    source_role: str | None  # None when the referent is the event itself.
    source_span: Span
    source_confidence: float
    source_prior: float | None


def _inherit(frame, source, item, role, cue, *, word=None, span=None):
    confidence = source.candidate["joint_confidence"]
    return Inherited(frame.predicate, role, span or item.span, "continuation",
                     min(item.prior, confidence), cue, word or item.surface,
                     source.frame.predicate, item.role, item.span, confidence, item.prior)


class Sources:
    """Advance over empty turns too, including controls with no predicate."""

    def __init__(self, turns):
        self.turns = turns
        self.live = deque(maxlen=4)
        self.speakers = set()
        self.cursor = -1
        self.blocked = False

    def advance(self, turn):
        while self.cursor < turn:
            self.cursor += 1
            entry = self.turns[self.cursor]
            text = entry["text"]
            self.speakers.add(entry["speaker"])
            self.blocked = (_indirect(text) or _is_correction(text) or bool(_REPORT.search(text))
                            or bool(re.search(_OPERATION, text))
                            or any(cue in text for cue in CANCEL_CUES + SWITCH_CUES))
            if self.blocked:
                self.live.clear()
        while self.live and turn - self.live[0].frame.turn > _WINDOW:
            self.live.popleft()

    def remember(self, head, event):
        if (not self.blocked and not head.ambiguous and not event["negated"]
                and not event["quoted"] and not event["hypothetical"]
                and event["factuality"] in ("asserted", "unknown")
                and any(not isinstance(a, Inherited) for a in head.reading.arguments)):
            self.live.append(head)

    def expand(self, frame, readings):
        if not self.live:
            return False
        local = readings[0]
        carried = {}
        for source in reversed(self.live):
            extra = self._continuation(frame, local, source)
            if not extra:
                continue
            keys = tuple((a.role, a.span) for a in extra)
            carried.setdefault(keys, extra)
        local_count = len(readings)
        for extra in carried.values():
            slots = {_SLOTS[a.role] for a in extra}
            kept = tuple(a for a in local.arguments if _SLOTS[a.role] not in slots)
            score = local.score
            if any(a.cue == "state-bearer" for a in extra):
                # A null slot and its unresolved pronoun become the same
                # binding. Marginalise both paths, holding other slots fixed.
                score = log(sum(exp(r.score) for r in readings[:local_count]
                                if tuple(a for a in r.arguments if _SLOTS[a.role] not in slots) == kept
                                and all(a.surface in THIRD for a in r.arguments if _SLOTS[a.role] in slots)))
            for item in extra:
                # Adjacent-clause probes can have this same span. Export
                # the stronger evidence with the actual source event.
                frame.options[item.role, item.span] = item
            # Split one unit of prior mass across possible antecedents. A
            # larger history must not multiply support for the current head.
            readings.append(Reading(kept + extra, score - log(len(carried))))
        return len(carried) > 1

    def _continuation(self, frame, local, source):
        previous = source.frame
        distance = frame.turn - previous.turn
        same = distance == 0
        if same and (previous.end > frame.start or re.search(r"[。！？!?；;]", frame.text[previous.end:frame.start])):
            return ()
        explicit = {_SLOTS[a.role] for a in local.arguments if a.surface not in THIRD}
        mentions = {a.role for a in frame.options.values() if a.surface in THIRD}
        echo = previous.word == frame.word
        answer = (previous.text.endswith(("?", "？")) and distance == 1
                  and _SLOTS["actor"] not in explicit)
        personal = self.turns[previous.turn]["speaker"] == self.turns[frame.turn]["speaker"]
        present = {a.role for a in local.arguments}
        existential = bool(EXIST.fullmatch(previous.word))
        # An elliptical property question can target the noun inside a
        # quantified object. Its measurement and the agent stay at the source.
        descriptive = (not local.arguments and not frame.gaps and
                       (KINDS.get(frame.word) == "condition" or
                        _DEGREE.search(frame.text[max(0, frame.start - 8):frame.start]) or
                        frame.start == 0 and frame.text.startswith("吗", frame.end)
                        and frame.word not in KINDS))
        extra = []
        for a in source.reading.arguments:
            if isinstance(a, Inherited) or a.surface in THIRD or a.frame == "topic-clause":
                continue
            if not same and (a.surface in ("自己", "你们", "我们") or
                             "我" in a.surface and not personal or
                             "你" in a.surface and not (answer and not personal and len(self.speakers) == 2)):
                continue
            role = a.role
            cue = "parallel" if same else "history"
            if descriptive:
                if role != "theme" or animate(a.surface):
                    continue
                if not _QUANTITY.match(a.surface) and KINDS.get(frame.word) != "condition":
                    continue
                cue = "property"
            if role in _SUBJECT:
                if mentions and a.surface in ("我", "你", "我们", "你们", "自己"):
                    continue
                if "recipient" in mentions and animate(a.surface):
                    role = "recipient"
                elif same or echo or answer or mentions & _SUBJECT or (
                        distance == 1 and animate(a.surface) and "theme" in present):
                    role = frame.subject
                else:
                    continue
            elif role == "theme":
                if frame.kind == "motion" or INTRANSITIVE.fullmatch(frame.word):
                    continue
                if not (descriptive or echo or answer or existential or "theme" in mentions or
                        KINDS.get(previous.word) == "condition" or
                        same and ("recipient" in present or not local.arguments)):
                    continue
            elif role in ("time", "location"):
                if not same and not (role == "location" and existential):
                    continue
            else:
                continue
            if _SLOTS[role] in explicit:
                continue
            word, span = a.surface, a.span
            if role == "theme" and not echo:
                quantity = _QUANTITY.match(word)
                if quantity:
                    if quantity.end() == len(word):
                        continue
                    word = word[quantity.end():]
                    span = span[0], span[1] + utf16_length(quantity[0]), span[2]
            extra.append(_inherit(frame, source, a, role, cue, word=word, span=span))
        return tuple(extra)


_VERBAL_MEASURE = re.compile(rf"{NUMBER}(?:次|遍|趟|下|眼|番|回|阵|通)")


class ComposedSources(Sources):
    """Keep questions, intentions and property bearers distinct at a gap."""

    def __init__(self, turns):
        super().__init__(turns)
        self.answered = None

    def remember(self, head, event):
        if (self.blocked or head.ambiguous or event["negated"] or event["quoted"]
                or event["hypothetical"]):
            return
        if event["attribution"]["reason"] == "intention":
            # Only a denial of permission may consume this non-factual frame.
            head.candidate["context_role"] = "intention"
            self.live.append(head)
            return
        super().remember(head, event)
        for a in head.reading.arguments:
            if (isinstance(a, Inherited) and a.role == "actor" and a.surface == "你"
                    and a.source[0] == head.frame.turn - 1):
                self.answered = (head.frame.turn, a.source)

    def _dialogue_pair(self, frame, local, source):
        previous = source.frame
        distance = frame.turn - previous.turn
        roles = {a.role: a for a in source.reading.arguments
                 if not isinstance(a, Inherited) and a.surface not in THIRD}
        actor, theme = roles.get("actor"), roles.get("theme")
        if source.candidate.get("context_role") == "intention":
            if (distance == 1 and actor and theme and not local.arguments and not frame.gaps
                    and actor.surface not in ("我", "你", "我们", "你们", "自己")
                    and frame.text[max(0, frame.start - 2):frame.start] in ("不让", "没让")
                    and (frame.word == previous.word or previous.kind == "transfer" and frame.word in TOOL)):
                return tuple(_inherit(frame, source, a, a.role, "controlled") for a in (actor, theme))
            return ()
        if not (actor and actor.surface == "你" and previous.text.endswith(("？", "?"))
                and len(self.speakers) == 2):
            return None
        same_speaker = self.turns[previous.turn]["speaker"] == self.turns[frame.turn]["speaker"]
        subject = next((a for a in local.arguments if a.role in _SUBJECT), None)
        if (distance == 1 and not same_speaker and theme and theme.frame == "topic"
                and (not subject or subject.surface == "我")
                and any(a.role == "theme" and a.frame == "object" and _VERBAL_MEASURE.fullmatch(a.surface)
                        for a in local.arguments)):
            # A verbal count measures an action, leaving the topical NP open.
            missing = (theme,) if subject else (actor, theme)
            return tuple(_inherit(frame, source, a, a.role, "measured-answer") for a in missing)
        if (distance == 2 and same_speaker and self.answered == (frame.turn - 1, previous.predicate)
                and frame.text.startswith("请") and not subject
                and any(a.cue == "把" and a.role == "theme" for a in local.arguments)):
            return (_inherit(frame, source, actor, "actor", "addressee"),)
        return None

    def _condition_subject(self, frame, source):
        if (len(self.speakers) != 2 or
                self.turns[frame.turn]["speaker"] == self.turns[source.frame.turn]["speaker"]):
            return None
        for a in source.reading.arguments:
            if (a.role not in _SUBJECT or isinstance(a, Inherited) or a.surface in THIRD
                    or a.surface in ("你", "你们", "我们", "自己")):
                continue
            # A neighbouring injury can license the original subject, even
            # though the injury's own subject was elided. Never copy a relay.
            if a.role == "experiencer" or any(
                    h.frame.turn == source.frame.turn and h.frame.word.endswith("伤")
                    and any(b.role == "actor" and b.span == a.span for b in h.reading.arguments)
                    and any(b.role == "theme" and not animate(b.surface) and not isinstance(b, Inherited)
                            for b in h.reading.arguments) for h in self.live):
                return _inherit(frame, source, a, "experiencer", "condition-question")
        return None

    def _continuation(self, frame, local, source):
        pair = self._dialogue_pair(frame, local, source)
        if pair is not None:
            return pair
        previous = source.frame
        if frame.turn == previous.turn + 1:
            if not local.arguments and not frame.gaps and condition_question(frame):
                subject = self._condition_subject(frame, source)
                return (subject,) if subject else ()
            # An overt experiencer supplies person evidence even for an
            # unknown name. Keep dialogue participants out of third person.
            person = next((a for a in source.reading.arguments if a.role == "experiencer"
                           and not isinstance(a, Inherited) and a.surface not in THIRD
                           and not re.search("[我你您咱]|自己", a.surface)), None)
            if person and "recipient" in frame.gaps and any(
                    a.role == "recipient" and a.surface in ("他", "她") for a in frame.options.values()):
                return (_inherit(frame, source, person, "recipient", "experiencer"),)
            if (person and frame.start == 1 and frame.text[0] == "又" and frame.text.endswith(("?", "？"))
                    and not frame.gaps and any(a.role == "theme" for a in local.arguments)
                    and not any(a.role in _SUBJECT for a in local.arguments)):
                return (_inherit(frame, source, person, frame.subject, "experiencer"),)
        state = (KINDS.get(previous.word) == "condition"
                 or len(previous.word) == 3 and previous.word[1] == previous.word[2])
        if frame.turn > previous.turn and state:
            bearer = next((a for a in source.reading.arguments
                           if a.role == "theme" and a.frame == "nominal-head"
                           and a.span[2] <= previous.predicate[1] and a.surface not in THIRD
                           and a.surface not in ("我", "你", "我们", "你们", "自己")), None)
            if bearer is not None:
                if ("recipient" in frame.gaps and
                        any(a.role == "recipient" and a.surface == "它" and a.cue == "给"
                            for a in frame.options.values()) and
                        not any(a.role == "recipient" and a.surface not in THIRD for a in local.arguments)):
                    return (_inherit(frame, source, bearer, "recipient", "state-bearer"),)
                if (not local.arguments and not frame.gaps and len(frame.word) == 2
                        and frame.word[-1] in RESULTATIVE and frame.text.startswith("了", frame.end)
                        and self._in_focus(source, frame.turn)):
                    return (_inherit(frame, source, bearer, "theme", "state-change"),)
        return super()._continuation(frame, local, source)

    def _in_focus(self, source, turn):
        # A bridge may establish continuity, never provide another source span.
        return source.frame.turn == turn - 1 or any(
            isinstance(a, Inherited) and a.cue == "state-bearer" and a.source == source.frame.predicate
            for head in self.live if head.frame.turn == turn - 1 for a in head.reading.arguments)
