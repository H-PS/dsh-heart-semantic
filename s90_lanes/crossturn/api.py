"""Finite-memory cross-turn event and entity resolution.

The implementation is deliberately local and deterministic.  It keeps more
than one active event, preserves original UTF-16 spans, and exposes enough
state diagnostics for the lane's evaluation harness without requiring a model
or a network service.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Mapping

from s90_integrated.schema import (
    STATUS,
    confidence,
    provenance,
    validate_span,
    validate_turns,
)


from s90_lanes.joint.aspect import is_adverbial

from .controls import HORIZON, MAX_ANCHORS, cancellation, correction, named_targets
from .repairs import speech_edit


ROLES = {"actor", "theme", "experiencer", "time", "location", "instrument", "cause", "result", "recipient"}
ANIMATE_ROLES = {"actor", "experiencer", "recipient"}
INANIMATE_ROLES = {"theme", "instrument", "result", "location", "time", "cause"}
PERSON_PRONOUNS = {"我", "我们", "你", "你们", "他", "她", "他们", "她们", "本人", "对方"}
OBJECT_PRONOUNS = {"它", "它们", "这个", "那个", "这里", "那里", "这边", "那边", "这件事", "那件事", "这个问题", "那个问题", "这个东西", "那件东西"}
ALL_PRONOUNS = PERSON_PRONOUNS | OBJECT_PRONOUNS
NEGATIVE_CUES = ("不", "没", "没有", "未", "别", "从没", "从未", "不是", "无", "取消", "撤销")
QUESTION_CUES = ("吗", "么", "是不是", "是否", "难道", "？", "?")
HYPOTHETICAL_CUES = ("如果", "要是", "假如", "万一", "可能", "也许", "希望", "打算", "本来想", "假设")
QUOTE_CUES = ("他说", "她说", "他们说", "听说", "据说", "告诉我", "转述", "有人说", "据他")
SWITCH_CUES = ("换个话题", "另外", "对了", "说到", "顺便说", "先不说", "回到", "继续说", "说回")
CANCEL_CUES = ("算了", "不去了", "取消", "撤销", "别去了", "不用了", "不想去了", "作废")
CORRECTION_CUES = ("我说的是", "更正", "纠正", "不是今天", "不是昨天", "不是他", "是昨天", "是今天")
NAME_CUE_RE = re.compile(r"(?:我叫|叫我|他叫|她叫|名字是|昵称是|也叫|又叫)(?:我|他|她)?([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z·]{1,7})")
ALIAS_RE = re.compile(r"([\u4e00-\u9fffA-Za-z·]{2,7})(?:的)?[，,、 ]*(?:也叫|又叫|昵称是)(?:我|他|她)?([\u4e00-\u9fffA-Za-z·]{2,7})")


def _utf16_offsets(text: str) -> list[int]:
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    return offsets


def _char_span(turn: int, text: str, start: int, end: int) -> list[int]:
    offsets = _utf16_offsets(text)
    return [turn, offsets[start], offsets[end]]


def _span_text(turns: list[dict[str, str]], span: Iterable[int]) -> str:
    turn, start, end = (int(value) for value in span)
    text = turns[turn]["text"]
    offsets = _utf16_offsets(text)
    reverse = {value: index for index, value in enumerate(offsets)}
    return text[reverse[start]:reverse[end]]


def _normalise_key(text: str) -> str:
    return re.sub(r"[\s·]", "", text).lower()


def _is_pronoun(text: str) -> bool:
    return text.strip() in ALL_PRONOUNS


def _turn_has(text: str, cues: Iterable[str]) -> bool:
    return any(cue in text for cue in cues)


def _is_correction(text: str) -> bool:
    return _turn_has(text, CORRECTION_CUES) or bool(re.search(r"不是.{1,16}[，,；;。]?\s*是", text))


def _indirect(text: str) -> bool:
    return _turn_has(text, QUOTE_CUES + HYPOTHETICAL_CUES) or any(mark in text for mark in '“”‘’「」『』"＂')


@dataclass
class EntityRecord:
    entity_id: str
    kind: str
    canonical: str
    animacy: str
    speaker: str | None = None
    aliases: list[str] = field(default_factory=list)
    mentions: list[list[int]] = field(default_factory=list)
    last_turn: int = -1
    last_topic: str | None = None
    last_role: str | None = None
    canonical_span: list[int] | None = None
    salience: float = 0.0

    def as_dict(self, prov: dict[str, str]) -> dict[str, Any]:
        return {
            "id": self.entity_id,
            "kind": self.kind,
            "canonical": self.canonical,
            "animacy": self.animacy,
            "speaker": self.speaker,
            "aliases": list(dict.fromkeys(self.aliases)),
            "mentions": [list(span) for span in self.mentions],
            "confidence": round(min(0.99, 0.55 + 0.05 * len(self.mentions)), 4),
            "provenance": dict(prov),
        }


@dataclass
class EventRecord:
    event: dict[str, Any]
    topic: str
    turn: int
    active: bool = True
    last_seen: int = 0


class CrossTurnTracker:
    """Online finite-memory tracker for events, entities, and revisions.

    ``feed`` returns the normalized events observed in that turn.  The complete
    state is available through ``snapshot`` and is also used by ``resolve``.
    """

    def __init__(self, *, max_events: int = 8, max_entities: int = 16, max_mentions: int = 8,
                 route: str = "crossturn") -> None:
        self.max_events = max(2, int(max_events))
        self.max_entities = max(4, int(max_entities))
        self.max_mentions = max(2, int(max_mentions))
        self.route = route
        self._turns: list[dict[str, str]] = []
        self._speaker_by_turn: dict[int, str] = {}
        self._entities: dict[str, EntityRecord] = {}
        self._aliases: dict[str, str] = {}
        self._events: list[EventRecord] = []
        # Named controls can reach past the salience pool without letting
        # stale events participate in ordinary antecedent selection.
        self._anchors: deque[EventRecord] = deque(maxlen=MAX_ANCHORS)
        self._updates: deque[dict] = deque(maxlen=MAX_ANCHORS)
        self.updates: list[dict] = []
        self._topic_stack: list[tuple[str | None, int]] = []
        self._current_topic: str | None = None
        self.segment = 0
        self.revised: dict[str, Any] | None = None
        self._edit = None
        self._participants: set[str] = set()
        self._event_counter = 0
        self._entity_counter = 0
        self._diagnostics: dict[str, Any] = {
            "turns": 0,
            "events_seen": 0,
            "events_resolved": 0,
            "bindings": 0,
            "unresolved_bindings": 0,
            "revisions": 0,
            "cancellations": 0,
            "negations": 0,
            "quoted_or_hypothetical": 0,
            "topic_switches": 0,
            "topic_restores": 0,
            "entity_evictions": 0,
            "event_evictions": 0,
            "candidate_pool": {"events": self.max_events, "entities": self.max_entities},
        }

    @property
    def events(self) -> list[dict[str, Any]]:
        return [record.event for record in self._events]

    @property
    def entities(self) -> list[dict[str, Any]]:
        return [record.as_dict(self._provenance()) for record in self._entities.values()]

    def _provenance(self, mode: str = "primary") -> dict[str, str]:
        return provenance(self.route, commit="working-tree", artifact="s90_lanes/crossturn", mode=mode)

    def _ensure_turns(self, turn_idx: int, speaker: str, text: str) -> None:
        if turn_idx < 0:
            raise ValueError("turn_idx must be non-negative")
        while len(self._turns) <= turn_idx:
            self._turns.append({"speaker": "", "text": ""})
        self._turns[turn_idx] = {"speaker": str(speaker), "text": str(text)}
        self._speaker_by_turn[turn_idx] = str(speaker)
        if len(self._participants) < 3:
            self._participants.add(str(speaker))

    def _addressee(self, speaker: str | None) -> str | None:
        if len(self._participants) == 2 and speaker in self._participants:
            return next(other for other in self._participants if other != speaker)
        return None

    def feed(self, turn_idx: int, speaker: str, text: str, events: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Consume one turn and return its normalized events.

        Event dictionaries may use either ``arguments`` with ``span`` fields or
        the older ``roles`` mapping.  Missing event lists are valid and still
        update speaker/entity context and cancellation or topic state.
        """
        self._ensure_turns(int(turn_idx), speaker, text)
        turn_idx = int(turn_idx)
        self._diagnostics["turns"] = max(self._diagnostics["turns"], turn_idx + 1)
        self._register_speaker(turn_idx, str(speaker), str(text))
        self.revised = None
        self._edit = speech_edit(self._turns, turn_idx)
        self.updates = []
        while self._anchors and turn_idx - self._anchors[0].turn >= HORIZON:
            self._anchors.popleft()
        direct = not _indirect(text)
        inline = self._edit and self._edit.kind == 'inline'
        if direct:
            self._register_names(turn_idx, str(text))
            self._update_topic_context(turn_idx, str(text))
            if not inline:
                self._apply_turn_controls(turn_idx, str(text))
        elif self._edit and self._edit.pending:
            self._apply_turn_controls(turn_idx, str(text))
        normalized: list[dict[str, Any]] = []
        for raw in events or []:
            if not isinstance(raw, Mapping):
                continue
            if (raw.get("status") == "candidate" and raw.get("predicate") is not None
                    and is_adverbial(self._turns, raw["predicate"])):
                continue
            event = self._normalise_event(turn_idx, str(speaker), str(text), raw)
            normalized.append(event)
            event_topic = self._event_topic(event)
            control = self._edit and self._edit.covers(event['predicate'])
            self._events.append(EventRecord(event=event, topic=event_topic, turn=turn_idx,
                                            last_seen=turn_idx, active=not control))
            if not control and any(a["role"] in {"theme", "location"} for a in event["arguments"]):
                self._anchors.append(self._events[-1])
            for argument in event["arguments"]:
                entity = self._entities.get(argument.get("bound_entity"))
                if entity is not None:
                    entity.last_topic = event_topic
            self._current_topic = event_topic
            self._diagnostics["events_seen"] += 1
            self._diagnostics["events_resolved"] += sum(1 for arg in event["arguments"] if not arg.get("unresolved"))
            self._trim_events()
            self._apply_event_controls(event, str(text))
        if direct and inline:
            self._apply_turn_controls(turn_idx, str(text))
        self._decay_salience(turn_idx)
        self._trim_entities()
        return normalized

    def snapshot(self) -> dict[str, Any]:
        diagnostics = dict(self._diagnostics)
        diagnostics.update({
            "active_events": sum(1 for record in self._events if record.active),
            "topic_stack_depth": len(self._topic_stack),
            "current_topic": self._current_topic,
            "entity_count": len(self._entities),
            "status_counts": self._status_counts(),
            "revision_anchors": len(self._anchors),
        })
        return {"events": self.events, "entities": self.entities, "diagnostics": diagnostics,
                "revisions": list(self._updates)}

    def _register_speaker(self, turn_idx: int, speaker: str, text: str) -> None:
        self._get_or_create_entity(
            canonical=f"speaker:{speaker}", kind="person", animacy="animate", speaker=speaker,
            alias=f"speaker:{speaker}", turn_idx=turn_idx, mention=None, topic=self._current_topic,
        )
        if _indirect(text):
            return
        for match in re.finditer("我们?", text):
            self._get_or_create_entity(
                canonical=f"speaker:{speaker}", kind="person", animacy="animate", speaker=speaker,
                alias=match.group(), turn_idx=turn_idx, mention=_char_span(turn_idx, text, match.start(), match.end()),
                topic=self._current_topic,
            )

    def _register_names(self, turn_idx: int, text: str) -> None:
        known: list[tuple[EntityRecord, list[int]]] = []
        explicit_re = re.compile(r"(?:我叫|他叫|她叫|名字是)([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z·]{1,7})")
        for match in explicit_re.finditer(text):
            value = match.group(1)
            span = _char_span(turn_idx, text, match.start(1), match.end(1))
            entity = self._get_or_create_entity(canonical=value, kind="person", animacy="animate",
                                                alias=value, turn_idx=turn_idx, mention=span,
                                                topic=self._current_topic)
            if entity.canonical_span is None:
                entity.canonical_span = list(span)
            known.append((entity, span))
        alias_re = re.compile(r"(?:叫我|昵称是|也叫|又叫)(?:我|他|她)?([\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z·]{1,4}?)(?=也|的|[，,。；;]|$)")
        for match in alias_re.finditer(text):
            alias = match.group(1)
            prefix = text[:match.start()].rstrip("，,、 ")
            if prefix.endswith("的"):
                prefix = prefix[:-1].rstrip("，,、 ")
            subject_match = re.search(r"([\u4e00-\u9fffA-Za-z·]{2,7})$", prefix)
            subject = subject_match.group(1) if subject_match else ""
            if subject in {"大家", "有人", "别人"} or not subject:
                entity = known[-1][0] if known else next((item for item in reversed(self._entities.values())
                                                             if item.kind == "person" and item.speaker is None and item.mentions), None)
            else:
                entity = self._get_or_create_entity(canonical=subject, kind="person", animacy="animate",
                                                    alias=subject, turn_idx=turn_idx, mention=None,
                                                    topic=self._current_topic)
            if entity is None:
                continue
            alias_span = _char_span(turn_idx, text, match.start(1), match.end(1))
            self._aliases[_normalise_key(alias)] = entity.entity_id
            if alias not in entity.aliases:
                entity.aliases.append(alias)
            entity.mentions.append(alias_span)
            entity.mentions = entity.mentions[-self.max_mentions:]
            entity.last_turn = turn_idx
            entity.last_topic = self._current_topic
            entity.salience = min(1.0, entity.salience + 0.2)

    def _get_or_create_entity(self, *, canonical: str, kind: str, animacy: str, speaker: str | None = None,
                              alias: str | None = None, turn_idx: int, mention: list[int] | None,
                              topic: str | None) -> EntityRecord:
        key = _normalise_key(alias or canonical)
        entity_id = f"person:speaker:{speaker}" if speaker is not None else self._aliases.get(key)
        if entity_id is None:
            entity_id = f"{kind}:{self._entity_counter}"
            self._entity_counter += 1
        entity = self._entities.get(entity_id)
        if entity is None:
            entity = EntityRecord(entity_id=entity_id, kind=kind, canonical=canonical,
                                  animacy=animacy, speaker=speaker)
            self._entities[entity_id] = entity
        if alias:
            if speaker is None and not _is_pronoun(alias):
                self._aliases[key] = entity.entity_id
            if alias not in entity.aliases:
                entity.aliases.append(alias)
        if mention is not None:
            entity.mentions.append(list(mention))
            entity.mentions = entity.mentions[-self.max_mentions:]
        entity.last_turn = turn_idx
        entity.last_topic = topic
        entity.salience = min(1.0, entity.salience + 0.2)
        return entity

    def _entity_for_explicit_mention(self, turn_idx: int, text: str, span: list[int], role: str) -> EntityRecord:
        mention = _span_text(self._turns, span)
        speaker = self._speaker_by_turn.get(turn_idx)
        if mention in {"我", "我们"} and speaker:
            return self._get_or_create_entity(canonical=f"speaker:{speaker}", kind="person", animacy="animate",
                                              speaker=speaker, alias=mention, turn_idx=turn_idx, mention=span,
                                              topic=self._current_topic)
        if mention in {"你", "你们"}:
            other = self._addressee(speaker)
            canonical = f"speaker:{other}" if other else "person:addressee"
            return self._get_or_create_entity(canonical=canonical, kind="person", animacy="animate",
                                              speaker=other, alias=mention, turn_idx=turn_idx, mention=span,
                                              topic=self._current_topic)
        existing_id = self._aliases.get(_normalise_key(mention))
        if existing_id in self._entities:
            entity = self._entities[existing_id]
            entity.mentions.append(list(span))
            entity.mentions = entity.mentions[-self.max_mentions:]
            entity.last_turn = turn_idx
            entity.last_topic = self._current_topic
            entity.salience = min(1.0, entity.salience + 0.25)
            return entity
        name_like = bool(re.fullmatch(r"(?:小|老)[\u4e00-\u9fff]{1,3}(?:哥|姐)?", mention)) or mention.endswith(("哥", "姐"))
        animacy = "animate" if role in ANIMATE_ROLES or name_like or mention in {"他", "她", "他们", "她们", "本人", "对方"} else "unknown"
        kind = "person" if animacy == "animate" else "thing"
        entity = self._get_or_create_entity(canonical=mention, kind=kind, animacy=animacy, alias=mention,
                                            turn_idx=turn_idx, mention=span, topic=self._current_topic)
        if entity.canonical_span is None:
            entity.canonical_span = list(span)
        return entity

    def _resolve_mention(self, turn_idx: int, role: str, mention: str, mention_span: list[int],
                         topic: str | None) -> tuple[EntityRecord | None, float]:
        speaker = self._speaker_by_turn.get(turn_idx)
        if _is_pronoun(mention) and _indirect(self._turns[turn_idx]["text"]):
            return None, 0.0
        if mention in {"我", "我们"} and speaker:
            return self._entities.get(f"person:speaker:{speaker}"), 1.0
        if mention in {"你", "你们"}:
            other = self._addressee(speaker)
            if other:
                return self._entities.get(f"person:speaker:{other}"), 0.98
            return None, 0.0
        if not _is_pronoun(mention):
            entity_id = self._aliases.get(_normalise_key(mention))
            if entity_id in self._entities:
                return self._entities[entity_id], 0.99
            return self._entity_for_explicit_mention(turn_idx, self._turns[turn_idx]["text"], mention_span, role), 0.86
        candidates: list[tuple[float, EntityRecord]] = []
        for entity in self._entities.values():
            if mention in {"他", "她", "他们", "她们", "本人", "对方"} and entity.animacy != "animate":
                continue
            if entity.speaker is not None:
                continue
            if mention in OBJECT_PRONOUNS and entity.animacy == "animate":
                continue
            score = entity.salience
            distance = max(0, turn_idx - entity.last_turn)
            score += 0.65 / (1.0 + distance)
            if entity.last_topic and topic and entity.last_topic == topic:
                score += 0.55
            if role in ANIMATE_ROLES and entity.animacy == "animate":
                score += 0.45
            if role in INANIMATE_ROLES and entity.animacy == "inanimate":
                score += 0.45
            if entity.last_role == role:
                score += 0.5
            if mention in {"这个", "这件事", "这个问题"} and entity.last_turn == turn_idx:
                score += 0.25
            candidates.append((score, entity))
        if not candidates:
            return None, 0.0
        candidates.sort(key=lambda item: (item[0], item[1].last_turn, item[1].entity_id), reverse=True)
        score, entity = candidates[0]
        return entity, min(0.99, score / 2.4)

    def _resolve_implicit(self, turn_idx: int, role: str, topic: str | None) -> tuple[EntityRecord | None, float]:
        candidates: list[tuple[float, EntityRecord]] = []
        speaker = self._speaker_by_turn.get(turn_idx)
        for entity in self._entities.values():
            if not entity.mentions:
                continue
            if entity.speaker is not None and entity.speaker != speaker:
                continue
            if role in ANIMATE_ROLES and entity.animacy != "animate":
                continue
            if role in INANIMATE_ROLES and entity.animacy == "animate":
                continue
            score = entity.salience + 0.65 / (1.0 + max(0, turn_idx - entity.last_turn))
            if role == "actor" and entity.speaker == speaker:
                score += 0.55
            if topic and entity.last_topic == topic:
                score += 0.45
            if role in INANIMATE_ROLES and entity.kind == "thing":
                score += 0.25
            if entity.last_role == role:
                score += 0.5
            candidates.append((score, entity))
        if not candidates:
            return None, 0.0
        candidates.sort(key=lambda item: (item[0], item[1].last_turn, item[1].entity_id), reverse=True)
        score, entity = candidates[0]
        return entity, min(0.95, score / 2.4)

    def _normalise_event(self, turn_idx: int, speaker: str, text: str, raw: Mapping[str, Any]) -> dict[str, Any]:
        predicate = raw.get("predicate")
        if predicate is None:
            predicate = [turn_idx, 0, 1]
        predicate = validate_span(predicate, self._turns)
        event_id = str(raw.get("id") or f"ct:e{self._event_counter}")
        self._event_counter += 1
        args: list[dict[str, Any]] = []
        raw_args = raw.get("arguments")
        if not isinstance(raw_args, list):
            raw_args = [{"role": role, "span": span} for role, span in (raw.get("roles") or {}).items()]
        for raw_arg in raw_args:
            if not isinstance(raw_arg, Mapping) or raw_arg.get("role") not in ROLES:
                continue
            span = raw_arg.get("span")
            if span is None and raw_arg.get("zero"):
                entity, bind_score = self._resolve_implicit(turn_idx, str(raw_arg["role"]), self._current_topic)
                if entity is None or not entity.mentions:
                    self._diagnostics["unresolved_bindings"] += 1
                    continue
                mention_span = list(entity.mentions[-1])
                entity.last_role = str(raw_arg["role"])
                args.append({
                    "role": str(raw_arg["role"]),
                    "span": mention_span,
                    "confidence": round(confidence(raw_arg.get("confidence"), bind_score), 4),
                    "status": str(raw_arg.get("status") or raw.get("status") or "possible"),
                    "implicit": True,
                    "bound_entity": entity.entity_id,
                    "provenance": dict(self._provenance()),
                })
                self._diagnostics["bindings"] += 1
                continue
            if span is None:
                continue
            try:
                mention_span = validate_span(span, self._turns)
            except (TypeError, ValueError):
                continue
            role = str(raw_arg["role"])
            mention = _span_text(self._turns, mention_span)
            entity, bind_score = self._resolve_mention(mention_span[0], role, mention, mention_span, self._current_topic)
            resolved_span = list(mention_span)
            unresolved = False
            if entity is not None:
                entity.last_role = role
                prior_mentions = [item for item in entity.mentions if item[0] < turn_idx]
                canonical = entity.canonical_span if entity.canonical_span and entity.canonical_span[0] < turn_idx else None
                antecedent = canonical or (prior_mentions[-1] if prior_mentions else None)
                if (antecedent is not None and antecedent != mention_span and entity.speaker is None
                        and mention_span[0] == turn_idx):
                    resolved_span = list(antecedent)
                    self._diagnostics["bindings"] += 1
                if not entity.mentions or entity.mentions[-1] != mention_span:
                    entity.mentions.append(list(mention_span))
                    entity.mentions = entity.mentions[-self.max_mentions:]
                entity.last_turn = turn_idx
                entity.last_topic = self._current_topic
                entity.salience = min(1.0, entity.salience + 0.28)
            elif _is_pronoun(mention):
                unresolved = True
                self._diagnostics["unresolved_bindings"] += 1
            arg = {
                "role": role,
                "span": resolved_span,
                "confidence": round(confidence(raw_arg.get("confidence"), bind_score or 0.52), 4),
                "status": str(raw_arg.get("status") or raw.get("status") or "possible"),
                "provenance": dict(self._provenance()),
            }
            if entity is not None:
                arg["bound_entity"] = entity.entity_id
            if resolved_span != mention_span:
                arg["mention_span"] = list(mention_span)
            if unresolved:
                arg["unresolved"] = True
                arg["confidence"] = min(arg["confidence"], 0.35)
            args.append(arg)
        source, factuality = self._classify_turn(text, speaker, args)
        status = str(raw.get("status") or factuality)
        if status not in STATUS:
            status = factuality
        if _turn_has(text, CANCEL_CUES):
            status = "rejected"
            factuality = "not_asserted"
        elif factuality == "not_asserted":
            status = "not_asserted"
        event = {
            "id": event_id,
            "segment": self.segment,
            "predicate": predicate,
            "lemma": str(raw.get("lemma") or _span_text(self._turns, predicate)),
            "kind": str(raw.get("kind") or "open"),
            "status": status,
            "confidence": confidence(raw.get("confidence"), 0.62),
            "source": source,
            "speaker": speaker,
            "factuality": factuality,
            "memory_eligible": False,
            "arguments": args,
            "provenance": dict(self._provenance()),
        }
        if self.revised and not self._edit and self.revised["revisions"][-1]["type"] == "correction":
            event["revision_of"] = self.revised["id"]
            event["revision_provenance"] = {
                "type": "correction",
                "source_span": _char_span(turn_idx, text, 0, len(text)),
                "prior_status": self.revised["revisions"][-1]["prior_status"],
            }
            event["status"] = str(raw.get("status") or "asserted")
            event["factuality"] = "asserted"
        event["memory_eligible"] = self._memory_eligible(event, text, speaker)
        if self._edit and self._edit.covers(predicate):
            event["memory_eligible"] = False
        if source in {"reported", "hypothetical"}:
            self._diagnostics["quoted_or_hypothetical"] += 1
        return event

    def _classify_turn(self, text: str, speaker: str, args: list[dict[str, Any]]) -> tuple[str, str]:
        if _turn_has(text, CANCEL_CUES):
            return "speaker", "not_asserted"
        if _is_correction(text) and _turn_has(text, ("说的是", "更正", "纠正", "不是")):
            return "speaker", "asserted"
        quoted = _turn_has(text, QUOTE_CUES) or "“" in text or "‘" in text or '"' in text
        hypothetical = _turn_has(text, HYPOTHETICAL_CUES)
        negative = _turn_has(text, NEGATIVE_CUES)
        question = _turn_has(text, QUESTION_CUES)
        if hypothetical:
            return "hypothetical", "possible"
        if quoted:
            return "reported", "possible"
        if negative:
            return "speaker", "not_asserted"
        if question:
            return "speaker", "unknown"
        return "speaker", "asserted"

    def _memory_eligible(self, event: Mapping[str, Any], text: str, speaker: str) -> bool:
        if event.get("source") != "speaker" or event.get("factuality") != "asserted" or event.get("status") != "asserted":
            return False
        if _indirect(text):
            return False
        actor_args = [arg for arg in event.get("arguments", []) if arg.get("role") in {"actor", "experiencer"}]
        if not actor_args:
            return False
        speaker_id = f"person:speaker:{speaker}"
        return all(arg.get("bound_entity") == speaker_id and arg["span"][0] == event["predicate"][0]
                   and _span_text(self._turns, arg["span"]) == "我" for arg in actor_args)

    def _event_topic(self, event: Mapping[str, Any]) -> str:
        entity_keys = [str(arg.get("bound_entity")) for arg in event.get("arguments", [])
                       if arg.get("role") in {"actor", "theme", "experiencer"} and arg.get("bound_entity")]
        return "|".join([str(event.get("lemma", ""))] + sorted(entity_keys))

    def _update_topic_context(self, turn_idx: int, text: str) -> None:
        if _turn_has(text, ("回到", "继续说", "说回")) and self._topic_stack:
            self._current_topic, self.segment = self._topic_stack.pop()
            self._diagnostics["topic_restores"] += 1
            return
        if _turn_has(text, SWITCH_CUES):
            self._topic_stack.append((self._current_topic, self.segment))
            self._topic_stack = self._topic_stack[-self.max_events:]
            self.segment = turn_idx + 1
            self._current_topic = None
            self._diagnostics["topic_switches"] += 1

    def _apply_turn_controls(self, turn_idx: int, text: str) -> None:
        cancel = not self._edit and _turn_has(text, CANCEL_CUES)
        if _turn_has(text, NEGATIVE_CUES):
            self._diagnostics["negations"] += 1
        if not (self._edit or cancel or _is_correction(text)):
            return
        if self._edit:
            strategy = self._edit.kind
            matches = self._edit.targets(self._turns, turn_idx, self.segment, self._events, self._anchors)
        else:
            strategy, obj = cancellation(self._turns, turn_idx) if cancel else (correction(text), None)
            matches = self._control_targets(turn_idx, strategy, obj)
        explicit_scope = self._edit and strategy in {"sentence", "message"}
        for target, link in matches:
            span = (self._edit.evidence(turn_idx, text) if self._edit
                    else _char_span(turn_idx, text, 0, len(text)))
            revision = dict(type="cancel" if cancel else "correction", prior_status=target.event["status"],
                            turn=turn_idx, span=span)
            if link:
                revision["target"] = link
            if ((len(matches) != 1 and not explicit_scope) or strategy == "uncertain"
                    or (self._edit and self._edit.pending)):
                revision["pending"] = True
                target.event["memory_eligible"] = False
            else:
                target.event.update(status="rejected" if cancel else "not_asserted",
                                    factuality="not_asserted", memory_eligible=False)
                self.revised = target.event
                target.active = False
                self._diagnostics["cancellations" if cancel else "revisions"] += 1
            target.event.setdefault("revisions", []).append(revision)
            self.updates.append(dict(revision, predicate=target.event["predicate"]))
        self._updates.extend(self.updates)

    def _control_targets(self, turn_idx, strategy, obj):
        if strategy == "unbound":
            return []
        if strategy == "named":
            return named_targets(self._turns, turn_idx, obj, self._anchors)
        return [(record, None) for record in reversed(self._events)
                if record.active and 0 < turn_idx - record.turn < HORIZON
                and record.event["segment"] == self.segment
                and record.event["speaker"] == self._speaker_by_turn[turn_idx]
                and record.event["source"] in {"speaker", "hypothetical"}][:1]

    def _apply_event_controls(self, event: dict[str, Any], text: str) -> None:
        if event.get("status") == "rejected":
            for record in self._events:
                if record.event["id"] == event["id"]:
                    record.active = False
        if event.get("source") in {"reported", "hypothetical"}:
            event["memory_eligible"] = False

    def _decay_salience(self, turn_idx: int) -> None:
        for entity in self._entities.values():
            distance = max(0, turn_idx - entity.last_turn)
            entity.salience *= 0.92 ** distance

    def _trim_events(self) -> None:
        if len(self._events) <= self.max_events:
            return
        ranked = sorted(range(len(self._events)),
                        key=lambda index: (self._events[index].active, self._events[index].last_seen, self._events[index].turn),
                        reverse=True)
        keep = set(ranked[:self.max_events])
        removed = [record for index, record in enumerate(self._events) if index not in keep]
        self._events = [record for index, record in enumerate(self._events) if index in keep]
        self._diagnostics["event_evictions"] += len(removed)

    def _trim_entities(self) -> None:
        if len(self._entities) <= self.max_entities:
            return
        ranked = sorted(self._entities.values(), key=lambda entity: (entity.salience, entity.last_turn), reverse=True)
        keep = {entity.entity_id for entity in ranked[:self.max_entities]}
        for entity_id in list(self._entities):
            if entity_id not in keep:
                del self._entities[entity_id]
                self._diagnostics["entity_evictions"] += 1
        self._aliases = {key: value for key, value in self._aliases.items() if value in self._entities}

    def _status_counts(self) -> dict[str, int]:
        counts = {status: 0 for status in STATUS}
        for record in self._events:
            status = record.event.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
        return counts


def _group_events(events: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for event in events:
        predicate = event.get("predicate") if isinstance(event, Mapping) else None
        if isinstance(predicate, (list, tuple)) and predicate and isinstance(predicate[0], int):
            grouped.setdefault(int(predicate[0]), []).append(dict(event))
    return grouped


def resolve(turns: list[dict], events: list[dict], **kw: Any) -> dict[str, Any]:
    """Resolve cross-turn references while retaining all original turn spans."""
    clean_turns = validate_turns(turns)
    if not isinstance(events, list):
        raise TypeError("events must be a list")
    tracker = CrossTurnTracker(
        max_events=int(kw.get("max_events", 8)),
        max_entities=int(kw.get("max_entities", 16)),
        max_mentions=int(kw.get("max_mentions", 8)),
        route=str(kw.get("route", "crossturn")),
    )
    grouped = _group_events(events)
    segments = []
    revisions = []
    for turn_idx, turn in enumerate(clean_turns):
        tracker.feed(turn_idx, turn["speaker"], turn["text"], grouped.get(turn_idx))
        segments.append(tracker.segment)
        revisions.extend(tracker.updates)
    result = tracker.snapshot()
    result.update(segments=segments, revisions=revisions)
    result["diagnostics"] = dict(result["diagnostics"], input_events=len(events), route=tracker.route)
    return result


def resolve_single_focus(turns: list[dict], events: list[dict], **kw: Any) -> dict[str, Any]:
    """A deliberately conservative last-event baseline for lane ablations."""
    clean_turns = validate_turns(turns)
    grouped = _group_events(events)
    output: list[dict[str, Any]] = []
    latest: dict[str, Any] | None = None
    for turn_idx, turn in enumerate(clean_turns):
        for raw in grouped.get(turn_idx, []):
            if latest is not None:
                for argument in latest.get("arguments", []):
                    if argument.get("mention_span") and _span_text(clean_turns, argument["mention_span"]) in ALL_PRONOUNS:
                        argument["unresolved"] = True
            latest = dict(raw)
            latest["id"] = str(latest.get("id") or f"single:e{len(output)}")
            latest["predicate"] = validate_span(latest["predicate"], clean_turns)
            args = latest.get("arguments")
            if not isinstance(args, list):
                args = [{"role": role, "span": span} for role, span in (latest.get("roles") or {}).items()]
            normalized = []
            for arg in args:
                if not isinstance(arg, Mapping) or arg.get("role") not in ROLES or arg.get("span") is None:
                    continue
                span = validate_span(arg["span"], clean_turns)
                normalized.append({"role": arg["role"], "span": span, "confidence": confidence(arg.get("confidence"), 0.45),
                                  "status": "possible", "provenance": provenance("single-focus", commit="working-tree",
                                  artifact="s90_lanes/crossturn", mode="baseline")})
            latest["arguments"] = normalized
            latest["status"] = str(latest.get("status") or "possible")
            latest["provenance"] = provenance("single-focus", commit="working-tree", artifact="s90_lanes/crossturn",
                                               mode="baseline")
            output.append(latest)
    return {"events": output, "entities": [], "diagnostics": {"route": "single-focus", "events_seen": len(output)}}
