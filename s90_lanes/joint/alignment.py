"""Ground response fragments against the immediately preceding speaker's frame."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

from baselines.s89_b.lattice import KINDS
from s90_lanes.argument.link import _PERSONAL
from s90_lanes.argument.readings import Reading, _CALENDAR, _PERIOD
from s90_lanes.argument.spans import CLASSIFIER, DECORATION, Frame, INTRANSITIVE, PLACE, PUNCT, THIRD, animate

from .antecedents import ComposedSources, Inherited, _inherit
from .aspect import _FUTURE


_ATTENDABLE = re.compile(r"[试巡公预排义联汇展加]演|演[出讲奏]|[巡试宣]讲|开会|上课|考试|比赛|培训|聚会")
_PLACEMENT = re.compile(r"[放搁摆挂存收藏塞晾晒锁插贴堆]")


@dataclass(frozen=True)
class Alignment:
    relation: str
    reading: Reading
    anchors: tuple[dict, ...]
    ambiguous: bool = False

    def alternatives(self, readings):
        if self.reading is readings[0]:
            return readings
        if self.relation == "reported-answer":
            # The entire prefix is the report clause. Preserve its raw
            # probes in the pool, but it cannot be an NP of the answer.
            return [r for r in readings if not r.arguments] + [self.reading]
        slots = {(a.role, a.span) for a in self.reading.arguments}
        return [r for r in readings if {(a.role, a.span) for a in r.arguments} != slots] + [self.reading]

    def support(self):
        # One observation per response. A shared destination of two verbs
        # or a question with multiple roles must not multiply the odds.
        if self.ambiguous:
            return 1.
        p = min(min(a["confidence"], a.get("argument_prior", 1.)) for a in self.anchors)
        return p / (1 - p)


def _anchor(head, item):
    return dict(predicate=list(head.frame.predicate), role=item.role, span=list(item.span),
                argument_prior=item.prior, confidence=head.candidate["joint_confidence"],
                provenance=head.candidate["provenance"])


def _topic_mention(frame, start):
    """Verify one exact span before 呢？ without crediting a source event."""
    turn = frame.turn - 1
    text = frame.dialogue.texts[turn]
    probe = Frame(frame.dialogue, frame.predicate)
    probe.gaps.add("theme")
    probe.mention(turn, start, len(text) - 1)
    offsets = frame.dialogue.offsets[turn]
    topic = probe.options.get(("theme", (turn, offsets[start], offsets[len(text) - 2])))
    if topic and topic.frame == "history-topic" and topic.prior > .5:
        return topic
    return None


def _mention_anchor(topic):
    return dict(kind="mention", span=list(topic.span), confidence=topic.prior, argument_prior=topic.prior)


def _bind(frame, local, relation, bindings):
    """Compete with one whole local reading. Conflicting slots stay local."""
    anchors = []
    slots = {}
    for role, head, item in bindings:
        inherited = _inherit(frame, head, item, role, relation)
        frame.options[role, inherited.span] = inherited
        anchors.append(_anchor(head, item))
        slots[role] = inherited
    ambiguous = len(slots) != len(anchors)
    if not ambiguous:
        kept = tuple(a for a in local.arguments if a.role not in slots)
        local = Reading(kept + tuple(slots.values()), local.score)
    return Alignment(relation, local, tuple(anchors), ambiguous)


class AlignedSources(ComposedSources):
    """The focus of a question can be a directive, even when it is not a fact."""

    def __init__(self, turns, *, feedback):
        super().__init__(turns)
        self.feedback = feedback
        self.earlier = []
        self.previous = []
        self.current = []

    def advance(self, turn):
        if turn != self.cursor:
            self.earlier = self.previous if turn == self.cursor + 1 else []
            self.previous = self.current if turn == self.cursor + 1 else []
            self.current = []
        super().advance(turn)

    def remember(self, head, event):
        if any(a.frame == "history-topic" for a in head.reading.arguments):
            # A bare mention cannot become a source event via its reply.
            return
        super().remember(head, event)
        if (not self.blocked and not head.ambiguous and not event["negated"]
                and not event["quoted"] and not event["hypothetical"]
                and event["attribution"]["reason"] in ("directive", "speaker_assertion", "question")
                and len(self.current) <= self.live.maxlen):
            self.current.append((head, event["attribution"]["reason"]))

    def _question(self):
        if len(self.previous) != 1 or self.previous[0][1] != "question":
            return None
        question = self.previous[0][0]
        if re.search(r"还是|或者|什么|怎么|为何|多少|哪|谁", question.frame.text):
            return None
        roles = {a.role: a for a in question.reading.arguments}
        actor, theme = roles.get("actor"), roles.get("theme")
        if (not actor or not theme or isinstance(theme, Inherited) or theme.surface in THIRD
                or "recipient" in roles or animate(theme.surface)):
            return None
        return question, actor, theme

    def _placement(self, frame, readings):
        """Resolve two existing continuations of a short answer plus placement.

        The answer licenses the local actor. The question must independently
        license the patient. Never carry an inherited role through the reply.
        """
        local = readings[0]
        if (len(local.arguments) != 1 or frame.gaps or not _PLACEMENT.fullmatch(frame.word)
                or self.blocked or len(self.speakers) != 2 or len(self.current) != 1
                or len(self.previous) != 1 or self.previous[0][1] != "question"
                or self.current[0][1] != "speaker_assertion"
                or self.turns[frame.turn]["speaker"] == self.turns[frame.turn - 1]["speaker"]):
            return None
        site, = local.arguments
        reply, question = self.current[0][0], self.previous[0][0]
        if (site.role != "location" or site.cue != "在" or site.frame != "postposition"
                or reply.frame.kind in ("motion", "state") or INTRANSITIVE.fullmatch(reply.frame.word)
                or frame.start - reply.frame.end != 2 or frame.text[reply.frame.end:frame.start] not in ("了，", "了,")
                or len(frame.text) - frame.end > 50
                or frame.text[frame.end:].rstrip("。！!") != "在" + site.surface):
            return None
        answered = {a.role: a for a in reply.reading.arguments}
        asked = {a.role: a for a in question.reading.arguments}
        person, item = answered.get("actor"), asked.get("theme")
        prompt = question.frame.text
        if (not person or isinstance(person, Inherited) or person.surface != "我"
                or not item or isinstance(item, Inherited) or item.surface in THIRD or animate(item.surface)
                or answered.keys() - {"actor", "theme"} or asked.keys() - {"actor", "theme"}
                or len(prompt) > 64 or re.search("还是|或者|和|、|什么|怎么|哪|谁", prompt)):
            return None
        actor = frame.options.get(("actor", person.span))
        theme = frame.options.get(("theme", item.span))
        if (not isinstance(actor, Inherited) or actor.source != reply.frame.predicate
                or not isinstance(theme, Inherited) or theme.source != question.frame.predicate):
            return None
        # Replace only the question's continuation, preserving its prior
        # mass and the separate actor-only and local readings.
        index = next((i for i in (-1, -2) if theme in readings[i].arguments), None)
        if index is None:
            return None
        echoed = answered.get("theme")
        if echoed is not None:
            if (not isinstance(echoed, Inherited) or echoed.source != theme.source or echoed.span != theme.span
                    or question.frame.word != reply.frame.word
                    or "actor" in asked and asked["actor"].surface != "你"):
                return None
            anchor = _anchor(question, item)
        else:
            # An upstream cut on the possessor in "小林的帽子呢？" can
            # expose the noun. Verify it as a mention, never as a verb link.
            owner = question.frame.word
            if (len(asked) != 1 or len(owner) > 8 or owner in KINDS or PUNCT.search(owner)
                    or "的" in owner or "的" in item.surface
                    or not prompt.endswith(("呢？", "呢?"))
                    or DECORATION.sub("", prompt[:-2]) != owner + "的" + item.surface):
                return None
            topic = _topic_mention(frame, question.frame.end + 1)
            if not topic or topic.span != item.span:
                return None
            frame.options["theme", item.span] = theme = topic
            anchor = _mention_anchor(topic)
        readings[index] = Reading((site, actor, theme), readings[index].score)
        return Alignment("placement", readings[index], (_anchor(reply, person), anchor))

    def _reschedule(self, frame, local, pair):
        question, actor, theme = pair
        if (actor.surface != "你" or isinstance(actor, Inherited) or len(local.arguments) > 1
                or frame.text[frame.end:] not in ("", "。", "！", "!", "吧", "吧。")
                or frame.word not in (question.frame.word, "弄", "做", "处理")):
            return None
        if local.arguments:
            item, = local.arguments
        else:
            # An earlier predicate probe can cause 再 to be cut as a
            # conjunction. Reopen only the suffix of this reply clause.
            probe = Frame(frame.dialogue, frame.predicate)
            left = max(0, frame.start - 48)
            for mark in PUNCT.finditer(frame.text, left, frame.start - 1):
                left = mark.end()
            probe.subject_np(left, frame.start - 1)
            item = next((a for a in probe.options.values() if a.frame == "subject"), None)
        if not item or item.frame != "subject" or item.span[2] != frame.predicate[1] - 1:
            return None
        # Competing cuts of the same NP: a subject, or an optional explicit
        # respondent followed by a calendar adjunct. Only the latter opens
        # the original patient slot and, if absent, the addressee slot.
        date = item.surface.removeprefix("我")
        if not (_PERIOD.fullmatch(date) or _FUTURE.fullmatch(date)):
            return None
        turn, start, end = item.span
        explicit = date != item.surface
        when = replace(item, span=(turn, start + int(explicit), end), role="time",
                       surface=date, frame="deferred", cue="再")
        subject = (replace(item, span=(turn, start, start + 1), surface="我") if explicit
                   else _inherit(frame, question, actor, "actor", "reschedule"))
        args = (subject, when, _inherit(frame, question, theme, "theme", "reschedule"))
        for a in args:
            frame.options[a.role, a.span] = a
        return Alignment("reschedule", Reading(args, local.score),
                         (_anchor(question, actor), _anchor(question, theme)))

    def _reported_answer(self, frame, local, pair):
        # A report normally closes the history window. Only a complete
        # third-person polar answer may refer to the question it denies.
        if (frame.text[frame.end:] not in ("", "。", "！", "!")
                or not re.fullmatch(r"[他她](?:说(?:道)?|回答|回复|表示)", frame.text[:frame.start])):
            return None
        question, actor, theme = pair
        if actor.surface in THIRD | _PERSONAL:
            return None
        origin = question
        if isinstance(actor, Inherited):
            # Reopen the original person independently. An intervening
            # pronoun or a chain of inferred arguments is not a new source.
            if len(self.earlier) != 1 or self.earlier[0][1] != "speaker_assertion":
                return None
            origin = self.earlier[0][0]
            if actor.source != origin.frame.predicate:
                return None
            original = actor
            actor = next((a for a in origin.reading.arguments if not isinstance(a, Inherited)
                          and a.role == original.source_role and a.span == original.span), None)
        if not actor or not (actor.role == "experiencer" or animate(actor.surface)):
            return None
        args = (_inherit(frame, origin, actor, "actor", "reporter"),
                _inherit(frame, question, theme, "theme", "polar-answer"))
        for a in args:
            frame.options[a.role, a.span] = a
        return Alignment("reported-answer", Reading(args, local.score),
                         (_anchor(origin, actor), _anchor(question, theme)))

    def _attendance(self, frame, local):
        """Resolve an omitted event through an intervening attendance question."""
        if (not self.earlier or len(self.earlier) > self.live.maxlen or len(self.previous) != 1
                or self.turns[frame.turn - 2]["speaker"] != self.turns[frame.turn]["speaker"]
                or frame.gaps or not re.fullmatch(r"过?了?[。！!]?", frame.text[frame.end:])):
            return None
        question, reason = self.previous[0]
        if (reason != "question" or question.frame.word not in ("去", "来", "参加")
                or not re.fullmatch(r"你也?(?:来|去|参加)(?:过|了)?(?:吗|没(?:有)?)?[?？]", question.frame.text)):
            return None
        roles = {a.role: a for a in local.arguments}
        if (roles.keys() - {"actor", "cause", "time"} or "actor" not in roles
                or roles["actor"].surface != "我"):
            return None
        if any(reason != "speaker_assertion" or "purpose_marker" not in source.candidate
               or not _ATTENDABLE.fullmatch(source.frame.word) for source, reason in self.earlier):
            return None
        anchors = []
        ambiguous = len(self.earlier) > 1
        for source, _ in self.earlier:
            # Cite the original event, never a synthetic role on that
            # event or a role copied through the intervening question.
            span = source.frame.predicate
            confidence = source.candidate["joint_confidence"]
            theme = Inherited(frame.predicate, "theme", span, "continuation", confidence,
                              "attendance", source.frame.word, source=span, source_role=None,
                              source_span=span, source_confidence=confidence, source_prior=None)
            frame.options["theme", span] = theme
            anchors.append(dict(kind="event", predicate=list(span), span=list(span), confidence=confidence,
                                question=list(question.frame.predicate)))
            if not ambiguous:
                local = Reading(local.arguments + (theme,), local.score)
        return Alignment("attendance", local, tuple(anchors), ambiguous)

    def _parallel_motion(self, frame, local):
        # An additive reply changes the traveller. Only the destination
        # of the repeated motion is shared, never its time or subject.
        if (not re.fullmatch(r"了?吗?[。！？!?]?", frame.text[frame.end:])
                or not any(a.role == "actor" and animate(a.surface) for a in local.arguments)
                or any(a.role not in ("actor", "time") for a in local.arguments)):
            return None
        matches = {}
        for head, _ in self.previous:
            if head.frame.word != frame.word:
                continue
            for item in head.reading.arguments:
                if (item.role == "location" and not isinstance(item, Inherited)
                        and item.span[1] >= head.frame.predicate[2]):
                    matches.setdefault(item.span, (head, item))
        # A place suffix licenses the construction, but cannot resolve a
        # competition against another destination with an unfamiliar name.
        if not any(PLACE.search(item.surface) for _, item in matches.values()):
            return None
        return _bind(frame, local, "parallel-motion",
                     (("location", head, item) for head, item in matches.values()))

    def _marked_pronoun(self, frame, local):
        # The preposition determines the new role even when the raw pronoun
        # lost to the empty slot. The new object must have its own evidence.
        if len(self.previous) != 1 or "theme" in frame.gaps:
            return None
        marker = next((a for a in frame.options.values() if a.frame == "preposition"
                       and a.span[2] == frame.predicate[1] and a.role in frame.gaps
                       and (a.cue in ("用", "拿") and a.surface == "它"
                            or a.cue == "给" and a.surface in ("他", "她"))), None)
        current = {a.role: a for a in local.arguments}
        if (not marker or "actor" not in current or "theme" not in current
                or marker.role in current and current[marker.role] != marker):
            return None
        head, _ = self.previous[0]
        old = {a.role: a for a in head.reading.arguments}
        obj = old.get(marker.role) if marker.role == "instrument" else None
        if obj is None:
            obj = old.get("theme")
        if (not obj or any(isinstance(a, Inherited) for a in old.values())
                or obj.surface in THIRD | _PERSONAL or re.search("和|或|、|还是|什么|谁|哪", obj.surface)):
            return None
        people = [a for a in old.values() if a.role in ("actor", "experiencer", "recipient", "theme")
                  and animate(a.surface) and a.surface not in THIRD | _PERSONAL | {"您", "咱", "大家"}]
        if marker.role == "recipient":
            if obj not in people or current["actor"].surface in THIRD:
                return None
            return _bind(frame, local, "marked-recipient", (("recipient", head, a) for a in people))
        if animate(obj.surface):
            return None
        bindings = [("instrument", head, obj)]
        if current["actor"].surface in ("他", "她"):
            bindings.extend(("actor", head, a) for a in people)
        return _bind(frame, local, "marked-instrument", bindings)

    def _nominal_topic(self, frame, local):
        turn = frame.turn - 1
        text = self.turns[turn]["text"]
        if (self.blocked or self.current or not text.endswith(("呢？", "呢?"))
                or frame.text.endswith(("？", "?")) or frame.gaps - {"theme"}):
            return None
        # Require a single demonstrative NP, with no competing clause.
        decoration = DECORATION.match(text)
        start = decoration.end() if decoration else 0
        classifier = CLASSIFIER.match(text, start)
        if not classifier or text[start] not in "这那":
            return None
        noun = text[classifier.end():-2]
        if (not 0 < len(noun) <= 16 or animate(noun) or PUNCT.search(noun)
                or re.search("和|或|、|还是|什么|谁|哪", noun)):
            return None
        roles = {a.role: a for a in local.arguments}
        if "actor" not in roles or "theme" in roles and roles["theme"].surface != "它":
            return None
        marked = any(a.role == "theme" and a.surface == "它" and a.cue in ("被", "把", "将")
                     for a in frame.options.values())
        if not marked and not (KINDS.get(frame.word) == "action" and roles["actor"].surface == "我"
                               and not frame.gaps and set(roles) <= {"actor", "time"}
                               and re.fullmatch(r"(?:过了?|了)[。！!]?", frame.text[frame.end:])):
            return None
        topic = _topic_mention(frame, start)
        if not topic:
            return None
        frame.options[topic.role, topic.span] = topic
        kept = tuple(a for a in local.arguments if a.role != "theme")
        return Alignment("nominal-topic", Reading(kept + (topic,), local.score), (_mention_anchor(topic),))

    def align(self, frame, local):
        if (len(self.previous) > self.live.maxlen or len(self.speakers) != 2
                or self.turns[frame.turn - 1]["speaker"] == self.turns[frame.turn]["speaker"]):
            return None
        if not self.previous:
            return self._nominal_topic(frame, local)
        if frame.word == "没有":
            pair = self._question()
            return self._reported_answer(frame, local, pair) if pair else None
        if not self.blocked and not self.current and frame.word in ("参加", "出席", "赶上", "错过"):
            return self._attendance(frame, local)
        if not self.blocked and not self.current and frame.gaps & {"instrument", "recipient"}:
            marked = self._marked_pronoun(frame, local)
            if marked:
                return marked
        if (not self.blocked and not self.current and frame.kind == "motion"
                and frame.start and frame.text[frame.start - 1] == "也"):
            return self._parallel_motion(frame, local)
        if not self.blocked and not self.current and frame.start and frame.text[frame.start - 1] == "再":
            pair = self._question()
            return self._reschedule(frame, local, pair) if pair else None
        if (self.blocked or frame.start or frame.word not in ("不是", "是")
                or not frame.text.endswith(("？", "?")) or len(local.arguments) != 1):
            return None
        item, = local.arguments
        # 在 licenses both dates and places. Only consume the marker
        # identified by this reading, never a motion verb inside the NP.
        marked = item.frame == "postposition" and item.cue == "在"
        complement = item.cue + item.surface if marked else item.surface
        if frame.text[frame.end:-1] not in (complement, complement + "吗"):
            return None
        if _CALENDAR.fullmatch(item.surface):
            slot = "time"
        elif PLACE.search(item.surface):
            slot = "location"
        else:
            return None
        matches = {}
        for head, _ in self.previous:
            for old in head.reading.arguments:
                if old.role == slot and not isinstance(old, Inherited):
                    matches.setdefault(old.span, _anchor(head, old))
        if not matches:
            return None
        # Reinterpret the local NP. Its referent never comes from the old turn.
        if item.role != slot:
            item = replace(item, role=slot, frame="contrast", cue=item.cue or frame.word)
            frame.options[slot, item.span] = item
            local = Reading((item,), local.score)
        return Alignment("contrast", local, tuple(matches.values()), len(matches) > 1)
