"""Opt-in, causal antecedent selection on one set of decoded predicates."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field
import re

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import provenance, utf16_length, utf16_offsets, validate_result, validate_turns
from s90_lanes.argument.spans import CLASSIFIER, DECORATION, MODAL, NUMBER, PERSON, STATE, TIME, animate
from s90_lanes.argument.voice import surface as _surface
from s90_lanes.crossturn.api import CrossTurnTracker
from s90_lanes.crossturn.controls import HORIZON, MAX_ANCHORS, cancellation, match_object
from s90_lanes.crossturn.repairs import speech_edit
from s90_lanes.joint.scope import _context


_ROUTE = "revision_history"
_RETURN = re.compile(r"\s*(?:说回|回到|继续说|再说说|再聊聊)([^，,。！!？?；;：:\s]{1,24})(?=[，,。！!；;：:]|$)")
_SWITCH = re.compile(r"\s*(?:换个(?:话题|问题)|说点别的|另外|顺便说|对了)[，,。！!；;：:\s]")
_CLAUSE = re.compile(r"[，,。！？!?；;：:\n]")
_OBJECT = re.compile(r"(?:^|把|将)它(?!们|的)")
_PERSON = re.compile(r"^(?:后来|然后|那)?[他她](?!们|的)")
_DEICTIC = re.compile(r"^(?:它(?!们|的)|[那这](?:件东西|个(?=已经|现在|还|又|也|就)))")
_DIRECTED = re.compile(rf"(?P<subject>{PERSON.pattern})(?:去\w{{1,6}}?)?(?:昨天|今天|刚才|刚|还|又)?"
                       r"(?:给|帮|替)(?P<recipient>[我你他她它])$")
_QUESTION_TOPIC = re.compile(r"([\w·]{1,12}?)(?:怎么|为什么|为何)$")
_POSSESSION = re.compile(rf"(?:{PERSON.pattern})的([\w·]{{1,10}})呢[？?]?")
_CONTAINER = re.compile(
    rf"(?:{DECORATION.pattern})?(?P<location>[\w·]{{1,12}}?)(?:里[面边]?|上面?|内)"
    r"(?:怎么|为什么|为何)(?:还|又|会|竟然)?有(?P<theme>[\w·]{1,12}?)(?:呢|啊)?[？?]\s*"
)
_PLACE_ACTION = re.compile(r"放|塞|加|搁|摆|装|放入|放进|塞进|放上")
_PLACEMENT_REPLY = re.compile(
    rf"(?:[\w·]{{1,6}}(?:{_PLACE_ACTION.pattern})的[，,])?(?:不是|是)?"
    rf"(?:{PERSON.pattern})(?:没(?:有)?|也没|刚才|刚)?"
)
_COUNT = re.compile(rf"{NUMBER}[遍次回趟眼下]")
_BENEFICIARY = re.compile(rf"给(?:{PERSON.pattern})(?={CLASSIFIER.pattern})")
_COMPLEMENT = re.compile(r"记得|忘记|准备|开始|学会|打算|需要|决定")
_NOMINAL = re.compile(r"了([\w·]{2,10})(?=$|[，,。；;！!？?])")
_INDEXICAL = {"我", "你", "他", "她", "它", "我们", "你们", "他们", "她们", "自己", "大家"}
_REPORT_SOURCES = ("reported", "reported_other", "quoted_other")
_ACKNOWLEDGEMENT = re.compile(r"\s*(?:嗯+|哦+|好(?:的)?|知道了|明白了)[。！!\s]*")
_ALIAS = re.compile(r"([\w·]{2,6}?)(?:的)?[，,]?(?:又叫|也叫|昵称是|又名|小名叫)([\w·]{2,8})")
_INTRO = re.compile(r"我叫([\w·]{2,8})(?:[，,](?:大家|朋友们)?(?:也|都)?叫我([\w·]{2,8}))?[。！!]?")
_CALL_ME = re.compile(r"叫我([\w·]{2,8}?)(?:也行|就好|就行|吧)?[。！!]?")
_INDIRECT = re.compile(r"说|听闻|如果|假如|可能|据称|不是|并非|或许")
_IMPLICIT_PLAN = re.compile(rf"(?:(?P<day>{TIME.pattern})要|打算|计划|决定|准备)")
_VALUE = re.compile(
    r"\s*(?:我?(?:说错|记错|写错|口误|更正|纠正)了?[，,：:]?\s*)?"
    r"(?:不是(?P<old>[^，,。！？；;\s]{1,16})[，,]\s*)?(?:而?是)"
    r"(?P<new>[^，,。！？!?；;\s]{1,16})[。！!]?\s*"
)


@dataclass
class _Alias:
    owner: str
    primary: str
    name: str
    origin: tuple
    mention: tuple
    active: bool = True


def _declaration(turns, turn):
    text = turns[turn]["text"]
    speaker = turns[turn]["speaker"]

    def span(t, match, group):
        offsets = utf16_offsets(turns[t]["text"])
        return t, offsets[match.start(group)], offsets[match.end(group)]

    intro = _INTRO.fullmatch(text)
    if intro and intro[2]:
        return _Alias(speaker, intro[1], intro[2], span(turn, intro, 1), span(turn, intro, 2))
    name = _CALL_ME.fullmatch(text)
    if name and turn and turns[turn - 1]["speaker"] == speaker:
        intro = _INTRO.fullmatch(turns[turn - 1]["text"])
        if intro:
            return _Alias(speaker, intro[1], name[1], span(turn - 1, intro, 1), span(turn, name, 1))
    alias = _ALIAS.search(text)
    if alias:
        # Keep an inactive mention to block a raw alias inherited from B.
        direct = text.strip(" \t。！!") == alias[0] and not _INDIRECT.search(text)
        return _Alias(speaker, alias[1], alias[2], span(turn, alias, 1), span(turn, alias, 2), direct)
    return None


@dataclass
class _Frame:
    predicate: tuple
    local: dict
    current: dict
    direct: bool
    event: dict
    reason: str = ""
    reference: tuple | None = None
    voice: tuple | None = None
    replacements: dict = field(default_factory=dict)

    def suspend(self, reason):
        self.current.clear()
        self.reason = reason
        if self.event.get("memory_eligible"):
            self.event["memory_eligible"] = False


def _revise_claim(event, cue, stance="withdrawn"):
    """A retracted assertion retains its original participants and polarity."""
    if "support" not in event or event["source"] != "speaker" or event["status"] not in {"asserted", "possible"}:
        return
    event.update(status="not_asserted", factuality="not_asserted", memory_eligible=False)
    event["support"]["stance"] = stance
    event["support"]["evidence"]["revision"] = [list(cue)]
    for argument in event["arguments"]:
        argument["status"] = event["status"]


def _repair_role(turns, frame, replacement):
    """A bare correction needs a unique slot of the same semantic type."""
    if TIME.fullmatch(replacement):
        return "time" if "time" in frame.current else None
    if PERSON.fullmatch(replacement):
        persons = [role for role, span in frame.current.items()
                   if role in {"actor", "experiencer", "recipient", "theme"}
                   and _surface(turns, span) not in _INDEXICAL and PERSON.fullmatch(_surface(turns, span))]
        return persons[0] if len(persons) == 1 else None
    if ("theme" in frame.current and "actor" in frame.current
            and _surface(turns, frame.current["actor"]) == "我"):
        return "theme"


def _voice(event):
    """Indirect speech does not shift the first-person referent."""
    support = event.get("support", {})
    for source in reversed(support.get("sources", ())):
        if source["kind"] != "indirect":
            return tuple(source["cue"])
    if support.get("alternatives"):
        return tuple(event["predicate"])


def _contested_source(event, speaker):
    """Rescoping a statement cannot make a disputed origin an independent witness."""
    if (event.get("speaker", speaker) != speaker
            or any(event.get(k) for k in ("ambiguous_source", "retracted", "revoked", "cancelled"))):
        return True
    if event["source"] != "speaker":
        return False
    prior = event.get("upstream", {})
    claim = prior.get("attribution", event.get("attribution", {}))
    return (prior.get("source_span") is not None or event.get("reporter_mention") is not None
            or not isinstance(claim, dict) or claim.get("claim_source") in _REPORT_SOURCES)


def _placement_roles(turns, turn, word, prefix, tail, slots):
    """An elliptical placement reply inherits both arguments from one question."""
    if not turn:
        return {}
    previous = turns[turn - 1]
    title = tail == "的" and re.fullmatch(r"[\u3400-\u9fff]{2,4}", prefix) and animate(prefix)
    if (previous["speaker"] == turns[turn]["speaker"] or not _PLACE_ACTION.fullmatch(word)
            or not (title or _PLACEMENT_REPLY.fullmatch(prefix)) or tail not in ("", "了", "的", "过", "进去的")
            or any(role in slots and slots[role][0] == turn for role in ("location", "theme"))):
        return {}
    question = _CONTAINER.fullmatch(previous["text"])
    if not question or _INDIRECT.search(previous["text"]):
        return {}
    offsets = utf16_offsets(previous["text"])
    return {role: ((turn - 1, offsets[question.start(role)], offsets[question.end(role)]), "placement_question")
            for role in ("location", "theme")}


def _assistance(event):
    evidence = event.get("support", {}).get("evidence", {})
    if evidence.get("beneficiary"):
        return {"actor": tuple(evidence["completed_subject"][0]),
                "recipient": tuple(evidence["beneficiary"][0])}
    return {}


def _directed(turns, predicate):
    """Separate the agent from a pre-verbal beneficiary in the same clause."""
    text, start, _ = _context(turns, predicate)
    prefix = _CLAUSE.split(text[:start])[-1]
    prefix = DECORATION.sub("", prefix)
    match = _DIRECTED.fullmatch(prefix)
    if not match:
        return None
    left = predicate[1] - utf16_length(prefix)
    return (predicate[0], left, left + utf16_length(match["subject"])), match["recipient"]


def _question_topic(turns, event):
    if event["status"] != "unknown" or event["kind"] not in {"condition", "feeling"}:
        return None
    t, start, _ = event["predicate"]
    prefix = _surface(turns, (t, 0, start))
    topic = _QUESTION_TOPIC.fullmatch(DECORATION.sub("", prefix))
    if topic:
        left = start - utf16_length(topic[0])
        return t, left, left + utf16_length(topic[1])
    return None


def _noun_span(turns, span, verb):
    """Restrict the inherited object to a contiguous nominal in its source."""
    t, left, right = span
    text = _surface(turns, span)
    if text.endswith("吗") and len(text) > 1:
        right -= 2 if text.endswith("了吗") and len(text) > 2 else 1
    recipient = _BENEFICIARY.match(text)
    if recipient:
        left += utf16_length(recipient[0])
    elif (verb and text.startswith(verb) and _COMPLEMENT.search(_surface(turns, (t, 0, left)))
          and left + utf16_length(verb) < right):
        left += utf16_length(verb)
    return t, left, right


def _overt_object(event, following, suffix):
    """An adjacent predicate may be inside a compound nominal after perfective 了."""
    match = _NOMINAL.match(suffix)
    if not match or not following or re.search(r"[了过着又再也把被将]", match[1]):
        return None
    t, _, end = event["predicate"]
    start = end + 1
    stop = start + utf16_length(match[1])
    _, head, tail = following["predicate"]
    if head == start and tail < stop and any(
            a["role"] == "theme" and a["span"][0] == t and tail <= a["span"][1] < a["span"][2] == stop
            for a in following["arguments"]):
        return t, start, stop
    return None


class _History:
    def __init__(self, turns, reported=frozenset()):
        self.turns = turns
        self.reported = reported
        self.tracker = CrossTurnTracker(max_events=MAX_ANCHORS)
        self.frames = deque(maxlen=MAX_ANCHORS)
        self.aliases = deque(maxlen=MAX_ANCHORS)
        self.boundary = 0
        self.focus = None

    def _names(self, turn, edit):
        while self.aliases and turn - self.aliases[0].origin[0] >= HORIZON:
            self.aliases.popleft()
        alias = _declaration(self.turns, turn)
        if alias:
            if turn in self.reported or alias.origin[0] in self.reported:
                alias.active = False
            self.aliases.append(alias)
        # A declaration or correction need not have produced any predicate in B.
        if edit and edit.kind in {"message", "sentence", "own", "repair"}:
            for entry in self.aliases:
                if edit.accepts(self.turns, entry.origin) or edit.accepts(self.turns, entry.mention):
                    entry.active = False
            for frame in self.frames:
                if frame.reason == "corrected" and any(
                        s[0] != frame.predicate[0] and edit.accepts(self.turns, s) for s in frame.current.values()):
                    frame.suspend("withdrawn")

    def _owners(self, turn, name):
        speaker = self.turns[turn]["speaker"]
        return {a.primary for a in self.aliases if a.active and a.name == name and a.owner == speaker}

    def _definition(self, predicate, prefix, actor):
        """B can select only the kinship suffix of a complete name."""
        turn, start, _ = predicate
        if not self.aliases or not actor or actor[0] != turn:
            return None
        entry = self.aliases[-1]
        prefix = DECORATION.sub("", prefix)
        if (entry.mention[0] != turn - 1 or not entry.active or entry.owner != self.turns[turn]["speaker"]
                or not prefix.startswith(entry.name) or self._owners(turn, entry.name) != {entry.primary}):
            return None
        left = start - utf16_length(prefix)
        right = left + utf16_length(entry.name)
        rest = prefix[len(entry.name):]
        if left <= actor[1] < actor[2] == right and (not rest or MODAL.fullmatch(rest) or TIME.fullmatch(rest)):
            return entry.origin, (turn, left, right)

    def _matching(self, turn, topic, *, actor_only=False):
        owners = self._owners(turn, topic)
        if len(owners) > 1:
            return
        for frame in self.frames:
            if frame.predicate[0] >= turn or not frame.direct:
                continue
            if owners and self.turns[frame.predicate[0]]["speaker"] != self.turns[turn]["speaker"]:
                continue
            for role in ("actor",) if actor_only else ("actor", "theme"):
                span = frame.current.get(role)
                if not span:
                    continue
                name = _surface(self.turns, span)
                if name == topic or (role == "actor" and name in owners):
                    yield frame.predicate
                    break
                # B strips leading symbols. Restore a symbol only if it is
                # contiguous in the source and explicitly repeated in the cue.
                prefix = topic.removesuffix(name)
                if role == "theme" and topic.endswith(name) and re.fullmatch(r"[\U0001f300-\U0001faff]+", prefix):
                    start = span[1] - utf16_length(prefix)
                    if start >= 0 and _surface(self.turns, (span[0], 0, span[1])).endswith(prefix):
                        frame.current[role] = (span[0], start, span[2])
                        yield frame.predicate
                        break

    def _revisions(self, turn, events, value):
        """Apply edits to the current version while retaining the original span as a key."""
        updates = {tuple(u["predicate"]): u for u in self.tracker.updates}
        message = self.turns[turn]
        if re.search("取消|撤销|作废", message["text"]):
            strategy, obj = cancellation(self.turns, turn)
            if strategy == "named":
                # The speech tracker indexes the original frame. For a named
                # cancellation its current value is authoritative.
                for f in self.frames:
                    actor, theme = f.current.get("actor"), f.current.get("theme")
                    if (f.direct and actor and theme and self.turns[f.predicate[0]]["speaker"] == message["speaker"]
                            and _surface(self.turns, actor) == "我" and match_object(self.turns, turn, obj, theme)):
                        f.suspend("withdrawn")
                return
        targets = []
        if value and value["old"]:
            # Explicit contrasts can address an older frame or a previous repair.
            for f in self.frames:
                if (not f.direct or f.predicate[0] >= turn or
                        self.turns[f.predicate[0]]["speaker"] != self.turns[turn]["speaker"]):
                    continue
                targets.extend((f, r) for r, s in f.current.items() if _surface(self.turns, s) == value["old"])
        else:
            for f in self.frames:
                update = updates.get(f.predicate)
                if not update:
                    continue
                if update.get("pending") and not update.get("target"):
                    # A possible edit does not erase the original binding,
                    # but the assertion cannot be used until it is settled.
                    f.event["memory_eligible"] = False
                    continue
                if value and not update.get("pending") and f.direct:
                    role = _repair_role(self.turns, f, value["new"])
                    if role:
                        targets.append((f, role))
                        continue
                    # The speaker disowned the original claim. Do not guess a
                    # replacement when no single role can accept the value.
                if not update.get("pending") and update["type"] == "correction":
                    _revise_claim(f.event, update["span"])
                f.suspend("pending" if update.get("pending") else "withdrawn")
        if len(targets) == 1:
            frame, role = targets[0]
            offsets = utf16_offsets(self.turns[turn]["text"])
            start, end = (offsets[i] for i in value.span("new"))
            if not any(start <= e["predicate"][1] < end for e in events):
                frame.current[role] = (turn, start, end)
                # B can point directly at a replacement even after it is
                # corrected or withdrawn. Keep it on the same bounded frame.
                frame.replacements[frame.current[role]] = role
                frame.reason = "corrected"
                _revise_claim(frame.event, (turn, 0, offsets[-1]))

    def observe(self, turn, events):
        while self.frames and turn - self.frames[0].predicate[0] >= HORIZON:
            self.frames.popleft()
        message = self.turns[turn]
        live = turn not in self.reported
        edit = speech_edit(self.turns, turn) if live else None
        self._names(turn, edit)
        value = _VALUE.fullmatch(message["text"]) if live else None
        if value and not value["old"] and not re.search(r"说错|记错|写错|口误|更正|纠正", message["text"]):
            value = None
        resume = _RETURN.match(message["text"]) if live else None
        if resume:
            # Empty and ambiguous selections are distinct from ordinary recency.
            self.focus = set(self._matching(turn, resume[1]))
            self.boundary = turn
        elif live and _SWITCH.match(message["text"]):
            self.focus = None
            self.boundary = turn
        # Never write an inherited link back as independent local evidence.
        local = [dict(e, arguments=[a for a in e["arguments"] if a["span"][0] == turn])
                 for e in events]
        if live:
            self.tracker.feed(turn, message["speaker"], message["text"], local)
        inline = edit and edit.kind == "inline"
        if live and not inline:
            self._revisions(turn, events, value)
        for e, original in zip(local, events, strict=True):
            slots = {a["role"]: tuple(a["span"]) for a in e["arguments"]}
            direct = e["source"] == "speaker" and e["status"] in {"asserted", "possible"}
            current = slots.copy()
            if e["source"] == "speaker" and e["status"] != "not_asserted":
                directed = _directed(self.turns, e["predicate"])
                if directed and directed[1] in {"我", "你"}:
                    current["actor"] = directed[0]
                    direct = True
                topic = _question_topic(self.turns, e)
                if topic:
                    current["theme" if e["kind"] == "condition" else "experiencer"] = topic
                    direct = True
            current.update(_assistance(e))
            if _contested_source(e, message["speaker"]):
                original.update(ambiguous_source=True, memory_eligible=False)
                direct = False
            frame = _Frame(tuple(e["predicate"]), slots, current, direct, original, voice=_voice(e))
            # Do not veto a replacement action elsewhere in the same turn.
            if (e["lemma"] in {"取消", "撤销", "作废"} or value or (edit and edit.covers(e["predicate"]))):
                frame.suspend("control")
                if edit and edit.kind == "reference" and edit.covers(frame.predicate):
                    _revise_claim(original, edit.evidence(turn, message["text"]), "mention")
                if e["status"] in {"unknown", "not_asserted"} and "theme" in slots:
                    theme = _noun_span(self.turns, slots["theme"], "")
                    matches = [f.predicate for f in self.frames if f.direct and "theme" in f.current
                               and self.boundary <= f.predicate[0] < turn
                               and _surface(self.turns, f.current["theme"]) == _surface(self.turns, theme)]
                    if len(matches) == 1:
                        frame.reference = matches[0]
                frame.direct = False
            self.frames.append(frame)
            if frame.direct and "theme" in slots and not resume:
                self.focus = None
        if inline:
            self._revisions(turn, events, value)

    def _revision(self, turn, span, voice, target_role):
        for frame in reversed(self.frames):
            if (frame.voice != voice and span in frame.local.values()
                    and _surface(self.turns, span) in {"我", "我们", "你", "你们"}):
                return None, "voice_boundary"
            if (not frame.reason and frame.reference and target_role in {"actor", "experiencer"}
                    and span in (frame.local.get("actor"), frame.local.get("experiencer"))):
                subject = frame.event["support"]["subject"]
                if subject.get("antecedent") and subject["span"] == list(span):
                    # The report mentions a person but is not a new independent
                    # anchor. Only a surviving original frame licenses reuse.
                    origin = tuple(subject["antecedent"])
                    prior = next((f for f in self.frames if f.predicate == frame.reference), None)
                    if prior and origin[0] >= self.boundary:
                        for role in ("actor", "experiencer"):
                            if prior.local.get(role) == origin:
                                return prior.current.get(role), prior.reason or "reported_subject"
                    return None, "reported_subject"
            if not frame.reason and frame.local.get("actor") == span:
                mention = frame.current.get("actor")
                if mention and mention[1] < span[1] and mention[2] == span[2]:
                    return mention, "full_mention"
            if frame.reason and (span in frame.local.values() or span in frame.replacements):
                role = frame.replacements.get(span) or next(r for r, s in frame.local.items() if s == span)
                if role == "theme" and frame.reference and frame.reason in {"control", "placement_answer"}:
                    if frame.reason == "placement_answer" and target_role != "theme":
                        return span, ""
                    prior = next((f for f in self.frames if f.predicate == frame.reference), None)
                    return prior.current.get(role) if prior else None, frame.reason
                return frame.current.get(role), frame.reason
        for entry in reversed(self.aliases):
            if span == entry.mention or (span == entry.origin and entry.mention[0] == entry.origin[0]):
                if (entry.active and entry.owner == self.turns[turn]["speaker"]
                        and self._owners(turn, entry.name) == {entry.primary}):
                    return entry.origin, "alias"
                return None, "unresolved_alias"
        return span, ""

    def _recent(self, turn, *, person):
        """Resolve only unique local evidence across one intervening message."""
        found = set()
        for frame in reversed(self.frames):
            if frame.predicate[0] < max(self.boundary, turn - 2):
                break
            if not frame.direct or frame.predicate[0] == turn:
                continue
            for role in ("actor", "experiencer", "theme") if person else ("theme", "experiencer"):
                span = frame.current.get(role)
                if not span or span[0] >= turn:
                    continue
                name = _surface(self.turns, span)
                if name not in _INDEXICAL and (not person or role == "experiencer" or PERSON.fullmatch(name)):
                    found.add(span)
        return next(iter(found)) if len(found) == 1 else None

    def _report_question(self, event, source):
        """Bridge one alternating, subjectless question with a matching reply."""
        t, start, end = event["predicate"]
        if t - 2 < self.boundary or t - 1 in self.reported or source["kind"] != "indirect":
            return None
        original, prompt, reply = self.turns[t - 2:t + 1]
        if (original["speaker"] != reply["speaker"] or prompt["speaker"] == reply["speaker"]
                or not prompt["text"].rstrip().endswith(("？", "?")) or PERSON.search(prompt["text"])):
            return None
        questions = [f for f in self.frames if f.predicate[0] == t - 1 and not f.reason
                     and f.event["source"] == "speaker" and f.event["status"] == "unknown"
                     and not f.event["hypothetical"] and not {"actor", "experiencer"}.intersection(f.local)]
        if len(questions) > 1:
            # An extra predicate may have been selected inside the object.
            # Only an exact shared mention can distinguish the question heads.
            theme = next((tuple(a["span"]) for a in event["arguments"]
                          if a["role"] == "theme" and a["span"][0] == t - 1), None)
            if not theme:
                return None
            questions = [f for f in questions if f.local.get("theme") == theme
                         and f.predicate[2] <= theme[1]]
        if len(questions) != 1 or questions[0].event.get("ambiguous_source"):
            return None
        question = questions[0]
        content = _surface(self.turns, (t, source["cue"][2], end))
        if (event["negated"] and content == "没有" and event["lemma"] in {"有", "没有"}
                and not _surface(self.turns, (t, end, utf16_length(reply["text"]))).strip("。！!啊呀 \t")):
            return question.predicate
        prefix = _surface(self.turns, (t, source["cue"][2], start))
        if (question.event["lemma"] == event["lemma"] and
                re.fullmatch(r"(?:自己)?(?:没(?:有)?|不|也|确实|已经)?", prefix)):
            return question.predicate

    def _previous_reporter(self, turn, *, answer=False):
        """A denial can introduce a person without establishing the denied action."""
        previous = turn - 1
        if previous < self.boundary or previous in self.reported:
            return None
        text = self.turns[previous]["text"]
        names = (m for m in PERSON.finditer(text) if m[0] not in {"我", "你", "您"})
        name = next(names, None)
        if not name and answer:
            # An experiencer can be a name outside the person lexicon.
            # Require an explicit initial mention, never an inherited person.
            heads = [(f, f.current["experiencer"]) for f in self.frames
                     if f.predicate[0] == previous and "experiencer" in f.current and not f.reason
                     and not f.event.get("ambiguous_source")
                     and f.event["support"]["stance"] in {"affirmed", "denied"}]
            if len(heads) == 1:
                frame, person = heads[0]
                word = _surface(self.turns, person)
                if (word not in _INDEXICAL and re.fullmatch(r"[\w·]{2,6}", word)
                        and not DECORATION.sub("", _surface(self.turns, (previous, 0, person[1])))):
                    return frame, person
            return None
        if not name or name[0] in _INDEXICAL or next(names, None):
            return None
        offsets = utf16_offsets(text)
        person = previous, offsets[name.start()], offsets[name.end()]
        for frame in reversed(self.frames):
            if frame.predicate[0] < previous:
                break
            if frame.predicate[0] != previous or frame.reason or frame.event.get("ambiguous_source"):
                continue
            support = frame.event["support"]
            if (support["stance"] in {"affirmed", "denied"} and support["subject"]["span"] == list(person)
                    and person in (frame.current.get("actor"), frame.current.get("experiencer"))):
                return frame, person

    def _same_reporter(self, turn, mention, prior, anchor):
        """A verified reflexive can corroborate an owner, never replace its origin."""
        row = self.turns[turn]
        if row["speaker"] != self.turns[mention[0]]["speaker"]:
            return False
        frames = [f for f in self.frames if f.predicate[0] == turn]
        reports = [f for f in frames if f.reference == prior.predicate and not f.reason]
        if len(reports) != 1:
            return False
        report = reports[0]
        support = report.event["support"]
        if (report.event.get("ambiguous_source") or support["subject"].get("antecedent") != anchor
                or support["stance"] != "attributed" or len(support["sources"]) != 1):
            return False
        source = support["sources"][0]
        pronoun = _surface(self.turns, mention)
        return (source.get("antecedent") == anchor and _surface(self.turns, source["span"]) == pronoun
                and [m[0] for m in PERSON.finditer(row["text"])] == [pronoun, "自己"]
                and all(f is report or f.predicate == tuple(source["cue"]) for f in frames))

    def _aligned_reporter(self, mention, anchor, question):
        """Check a historical endpoint against the bounded, live frames."""
        turn = mention[0]
        if not self.boundary <= anchor[0] < turn or turn - anchor[0] >= HORIZON:
            return None
        resolved = self._previous_reporter(anchor[0] + 1, answer=True)
        if not resolved or resolved[1] != tuple(anchor):
            return None
        for t in range(anchor[0] + 1, turn):
            if question and t == question[0]:
                continue
            if t in self.reported:
                return None
            if (not _ACKNOWLEDGEMENT.fullmatch(self.turns[t]["text"])
                    and not self._same_reporter(t, mention, resolved[0], anchor)):
                return None
        return resolved

    def _resolve_reporter(self, event, source, question, pronoun):
        """A supplied owner constrains inference even if its link fails."""
        turn = event["predicate"][0]
        upstream = event.get("upstream", {})
        anchor = upstream.get("source_span")
        mention = event.get("reporter_mention")
        if anchor is not None or mention is not None:
            claim = upstream.get("attribution", {})
            if (upstream.get("source") not in _REPORT_SOURCES or upstream.get("quoted") is not True
                    or not isinstance(claim, dict)
                    or claim.get("claim_source", "reported") not in _REPORT_SOURCES
                    or (mention is not None and mention != source["span"])
                    or (not pronoun and anchor is not None and anchor != source["span"])):
                event["ambiguous_source"] = True
                return None
        if not pronoun:
            return None, tuple(source["span"])
        # The local pronoun is a mention, not a competing person. Only a
        # checked pair of endpoints may bridge an intervening acknowledgement.
        historical = anchor is not None and anchor != source["span"]
        if historical and mention is not None:
            resolved = self._aligned_reporter(mention, anchor, question)
        else:
            resolved = self._previous_reporter(turn - 1, answer=True) if question else self._previous_reporter(turn)
        if historical and (not resolved or resolved[1] != tuple(anchor)):
            # Preserve the veto if this local projection is consumed again.
            event["ambiguous_source"] = True
            return None
        return resolved

    def _reported_participants(self, event, slots, changes):
        """Resolve the reporting head separately from its embedded subject."""
        support = event.get("support")
        if (not support or support["stance"] != "attributed" or not event.get("source_span")
                or event.get("ambiguous_source")
                or len(support["sources"]) != 1 or support["alternatives"]):
            return
        source = support["sources"][0]
        turn, start, _ = event["predicate"]
        mention = source["span"]
        if source["kind"] not in {"indirect", "direct"} or not mention or mention[0] != turn:
            return
        name = _surface(self.turns, mention)
        pronoun = name in {"他", "她"}
        if pronoun and DECORATION.sub("", _surface(self.turns, (turn, 0, mention[1]))):
            return
        if not pronoun and (not PERSON.fullmatch(name) or name in _INDEXICAL):
            return
        question = self._report_question(event, source) if pronoun else None
        resolved = self._resolve_reporter(event, source, question, pronoun)
        if not resolved:
            return
        prior, reporter = resolved
        subject = support["subject"]
        local = subject["span"]
        left = source["cue"][2]
        reflexive = (source["kind"] == "indirect" and local and local[1] == left
                     and _surface(self.turns, local) == "自己")
        if reflexive and any(a["role"] in {"actor", "experiencer"} and a.get("mention_span") == local
                             and tuple(a["span"]) != reporter for a in event["arguments"]):
            event["ambiguous_source"] = True
            return
        if prior:
            if (event.get("reporter_mention") == mention
                    and event["upstream"].get("source_span") == list(reporter)):
                source["basis"] = "upstream_reporter"
            if question:
                source["question"] = list(question)
            source["antecedent"] = list(reporter)
            event["source_span"] = list(reporter)
        if source["kind"] != "indirect":
            return
        if reflexive:
            for role in ("actor", "experiencer"):
                # A previous projection can already have selected the original
                # person. Require the same local reflexive as its witness.
                repeated = slots.get(role) == reporter and any(
                    a["role"] == role and a.get("mention_span") == local for a in event["arguments"])
                if slots.get(role) == tuple(local) or repeated:
                    subject.update(antecedent=list(reporter), relation=source["relation"], basis="role")
                    changes[role] = reporter, "reported_subject", tuple(local)
                    for frame in reversed(self.frames):
                        if prior and frame.event is event and not frame.reason:
                            frame.reference = prior.predicate
                            break
                    break
        elif (not local and support["modality"] == "planned" and event["kind"] in {"action", "motion"}
              and "experiencer" not in slots):
            plan = _IMPLICIT_PLAN.fullmatch(_surface(self.turns, (turn, left, start)))
            if not plan:
                return
            day = (turn, left, start - 1) if plan["day"] else None
            if "actor" in slots and slots["actor"] != day:
                return
            if day and "time" not in slots:
                changes["time"] = day, "reported_schedule"
            subject.update(antecedent=list(reporter), relation=source["relation"], basis="reporter")
            changes["actor"] = reporter, "reported_plan"

    def _participants(self, event, prefix, slots, changes):
        turn = event["predicate"][0]
        actor = slots.get("actor")
        deictic = _DEICTIC.match(prefix)
        if deictic and actor and actor[0] < turn and "被" not in prefix:
            changes["actor"] = (None, "object_subject")
        for role, span in _assistance(event).items():
            changes[role] = span, "assistance"
        if self.focus is not None or event["source"] != "speaker":
            return
        definition = self._definition(event["predicate"], prefix, actor)
        if definition:
            origin, mention = definition
            changes["actor"] = origin, "definition", mention
            # Subsequent pronouns can cite this local mention independently
            # of the speaker who supplied the name equivalence.
            for frame in reversed(self.frames):
                if frame.predicate == tuple(event["predicate"]) and not frame.reason:
                    frame.current["actor"] = mention
                    break
        theme = slots.get("theme")
        if deictic and theme and theme[0] == turn and deictic[0].endswith(_surface(self.turns, theme)):
            previous = self._recent(turn, person=False)
            if previous:
                changes["theme"] = previous, "object_subject"
        if not actor and "experiencer" not in slots and (_PERSON.match(prefix) or prefix.startswith("对方")):
            # A reporting verb may also be selected as a separate event.
            # Leave its own roles intact. Resolve the speaker on the report.
            head = any(src["cue"] == event["predicate"] for f in self.frames if f.predicate[0] == turn
                       for src in f.event.get("support", {}).get("sources", ()))
            person = None if head else self._recent(turn, person=True)
            if person:
                role = "experiencer" if STATE.fullmatch(event["lemma"]) else "actor"
                changes[role] = person, "person_pronoun"
        directed = _directed(self.turns, event["predicate"])
        if directed and directed[1] in {"他", "她", "它"}:
            subject, pronoun = directed
            if actor and actor[0] < turn:
                changes["actor"] = subject, "local_subject"
            recipient = self._recent(turn, person=pronoun != "它")
            if recipient and "recipient" not in slots and recipient not in (set(slots.values()) - {actor}):
                changes["recipient"] = recipient, "beneficiary"

    def _placement_answer(self, event, prefix, tail, theme, changes):
        """A destination after 放进/放在 leaves the question's object implicit."""
        turn, _, end = event["predicate"]
        if (theme[1] < end or event.get("support", {}).get("stance") not in {"affirmed", "denied"}
                or self.turns[turn - 1]["speaker"] == self.turns[turn]["speaker"]):
            return
        prefix = DECORATION.sub("", prefix)
        destination = _surface(self.turns, theme)
        if ((prefix and not _PLACEMENT_REPLY.fullmatch(prefix)) or TIME.fullmatch(destination)
                or tail not in (destination, destination + "了", "了" + destination)):
            return
        questions = [f for f in self.frames if f.predicate[0] == turn - 1 and f.direct
                     and "theme" in f.current and f.event.get("support", {}).get("evidence", {}).get("relative")]
        reply = next((f for f in reversed(self.frames) if f.predicate == tuple(event["predicate"])), None)
        if len(questions) != 1 or not reply or reply.reason:
            return
        # Keep the original predicate as the link so a later correction
        # updates the referent without making a new copy of the object.
        question = questions[0]
        reply.current["location"] = reply.current.pop("theme")
        reply.reference = question.predicate
        reply.reason = "placement_answer"
        changes["theme"] = question.current["theme"], reply.reason
        changes["location"] = theme, reply.reason

    def _answer(self, event, suffix, slots, changes):
        """Ground a short answer in the immediately preceding question."""
        turn, start, _ = event["predicate"]
        if (not turn or turn - 1 in self.reported or self.boundary >= turn
                or self.focus is not None or event["source"] != "speaker"
                or event["kind"] != "action"):
            return
        previous = self.turns[turn - 1]
        prefix = _surface(self.turns, (turn, 0, start))
        theme = slots.get("theme")
        tail = _CLAUSE.split(suffix, maxsplit=1)[0]
        # A question can introduce both participants without B selecting 有.
        # Accept parallel answers only when each clause omits both objects.
        if pair := _placement_roles(self.turns, turn, event["lemma"], prefix, tail, slots):
            changes.update(pair)
            return
        if _CLAUSE.search(prefix):
            return
        if not theme or theme[0] < turn:
            noun = _POSSESSION.fullmatch(previous["text"])
            if noun and re.fullmatch(r"[了过着]+", tail):
                offsets = utf16_offsets(previous["text"])
                changes["theme"] = (turn - 1, offsets[noun.start(1)], offsets[noun.end(1)]), "question_topic"
            return

        if "location" not in slots and event["lemma"] in {"放进", "放在"}:
            self._placement_answer(event, prefix, tail, theme, changes)
            return

        # A count of repetitions is not the patient. Require the addressee,
        # predicate and question particle to delimit the entire fronted topic.
        if (previous["speaker"] == self.turns[turn]["speaker"] or not _COUNT.fullmatch(_surface(self.turns, theme))
                or tail != "了" + _surface(self.turns, theme)):
            return
        for frame in reversed(self.frames):
            if frame.predicate[0] < turn - 1:
                break
            actor = frame.current.get("actor")
            if frame.predicate[0] != turn - 1 or not actor or _surface(self.turns, actor) != "你":
                continue
            topic = _surface(self.turns, (turn - 1, 0, actor[1]))
            question = _surface(self.turns, frame.predicate)
            if (re.fullmatch(r"[\w·]{2,16}", topic) and not TIME.fullmatch(topic)
                    and re.fullmatch(re.escape(topic + "你" + question) + r"[过了]?吗[？?]?", previous["text"])):
                changes["theme"] = (turn - 1, 0, actor[1]), "fronted_topic"
                if "actor" not in slots:
                    changes["actor"] = actor, "question_addressee"
                return

    def _theme(self, event, following, prefix, suffix, slots, changes):
        turn = event["predicate"][0]
        old = slots.get("theme")
        if not turn or (old and old[0] == turn):
            return
        if old and not _OBJECT.search(prefix):
            overt = _overt_object(event, following, suffix)
            if overt:
                changes["theme"] = overt, "overt_object"
                return
        if "theme" in changes:
            return
        if old:
            if TIME.fullmatch(_surface(self.turns, old)) and self.turns[old[0]]["text"].endswith(("呢？", "呢?")):
                changes["theme"] = self._recent(turn, person=False), "temporal_prompt"
            else:
                changes["theme"] = _noun_span(self.turns, old, event["lemma"]), "noun_span"

    def changes(self, event, following):
        turn = event["predicate"][0]
        slots = {a["role"]: tuple(a["span"]) for a in event["arguments"]}
        changes = {}
        for role, span in slots.items():
            if span[0] < turn:
                replacement, reason = self._revision(turn, span, _voice(event), role)
                if span[0] < self.boundary:
                    changes[role] = (None, "topic_boundary")
                elif replacement != span:
                    changes[role] = (replacement if replacement and replacement[0] < turn else None, reason)

        if self.focus is None and event["source"] != "speaker":
            self._reported_participants(event, slots, changes)
        if event.get("ambiguous_source"):
            # Keep mandatory withdrawals and boundaries, but do not infer
            # extra bindings or rewrite the selected object on a conflict.
            return changes
        text, start, end = _context(self.turns, event["predicate"])
        prefix = _CLAUSE.split(text[:start])[-1]
        suffix = text[end:]
        self._participants(event, prefix, slots, changes)
        self._answer(event, suffix, slots, changes)
        self._theme(event, following, prefix, suffix, slots, changes)
        focus = self.focus
        object_cue = _OBJECT.search(prefix) or re.match(r"^[了过]?它", suffix)
        actor = slots.get("actor")
        if object_cue and actor and actor[0] == turn:
            name = _surface(self.turns, actor)
            if (PERSON.fullmatch(name) or self._owners(turn, name)) and name not in _INDEXICAL:
                matches = set(self._matching(turn, name, actor_only=True))
                if matches or self._owners(turn, name):
                    focus = matches
        if focus is not None:
            frames = [f for f in self.frames if f.predicate in focus and f.current]
            for role, cue in (("actor", _PERSON.match(prefix)), ("theme", object_cue)):
                if not cue or (role in slots and slots[role][0] == turn):
                    continue
                choices = {f.current.get(role) for f in frames}
                chosen = next(iter(choices)) if len(choices) == 1 else None
                if chosen and role == "actor" and _surface(self.turns, chosen) in {"我", "你", "我们", "你们"}:
                    chosen = None
                changes[role] = chosen, "topic" if chosen else "unresolved_topic"
        return changes


def _apply(event, changes, trace, pool, candidates, origin):
    predicate = event["predicate"]
    slots = {a["role"]: a for a in event["arguments"]}
    for role, (chosen, reason, *mention) in changes.items():
        old = slots.get(role)
        previous = old["span"] if old else None
        selected = list(chosen) if chosen else None
        if previous == selected:
            continue
        # Eligibility describes the original frame, including its bindings.
        if event.get("memory_eligible"):
            event["memory_eligible"] = False
        trace.append(dict(predicate=list(predicate), role=role, previous=list(previous) if old else None,
                          selected=selected, reason=reason))
        if chosen is None:
            del slots[role]
            continue
        arg = dict(role=role, status=event["status"], confidence=event["confidence"],
                   span=list(chosen), provenance=origin.copy(), history_reason=reason)
        if old:
            arg["upstream_provenance"] = old["provenance"]
            if mention:
                arg["mention_span"] = list(mention[0])
        slots[role] = arg
        key = (tuple(predicate), role, chosen)
        if key not in pool:
            pool.add(key)
            # A new offer also carries the mention and the original binding's provenance.
            candidates.append(dict(deepcopy(arg), predicate=list(predicate), status="candidate"))
    event["arguments"] = list(slots.values())


def _project_triple(event, arg):
    """Keep the public triple independent of the selected frame and its audit trail."""
    return dict(predicate=list(event["predicate"]), role=arg["role"], span=list(arg["span"]),
                confidence=arg["confidence"], provenance=arg["provenance"].copy())


def predict(turns):
    """Run B once and project the same decisions into events, triples and the candidate trace."""
    turns = validate_turns(turns)
    result = decode_dialogue(turns, route="external_b")
    origin = provenance(_ROUTE, commit="history-v1", artifact=__name__, mode="candidate")
    return _project(turns, result, origin)


def _project(turns, result, origin, *, reported=frozenset()):
    """Apply bounded revisions in place to a fresh decoder or factuality result."""
    history = _History(turns, reported)
    trace, triples = [], []
    pool = {(tuple(a["predicate"]), a["role"], tuple(a["span"])) for a in result["argument_candidates"]}
    # Some decoders order frames by confidence. Traverse chronologically but
    # keep the caller's event and triple order for paired comparisons.
    ordered = sorted(result["events"], key=lambda e: e["predicate"])
    cursor = 0
    for turn in range(len(turns)):
        start = cursor
        while cursor < len(ordered) and ordered[cursor]["predicate"][0] == turn:
            cursor += 1
        events = ordered[start:cursor]
        history.observe(turn, events)
        for i, event in enumerate(events):
            following = events[i + 1] if i + 1 < len(events) else None
            _apply(event, history.changes(event, following), trace, pool, result["argument_candidates"], origin)
    for event in result["events"]:
        for arg in event["arguments"]:
            triples.append(_project_triple(event, arg))
    result.update(provenance=origin, triples=triples)
    diagnostics = result["diagnostics"]
    upstream = diagnostics["upstream_route"] if diagnostics.get("route") == "proposition" else diagnostics.get("route")
    diagnostics.update(route=origin["route"], mode=origin["mode"], upstream_route=upstream,
                       history=trace, extra_generative_calls=0)
    return validate_result(result, turns)
