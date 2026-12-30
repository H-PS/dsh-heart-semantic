"""Causal M3-105 research graph. Only original, prefix-local decisions can seed edges."""
from collections import Counter, deque
from dataclasses import dataclass
from unittest.mock import patch

from s90_integrated.schema import validate_turns
from s90_lanes.argument import link, transfer57
from scripts.history61 import blocked, veto
from scripts.study_link84 import keys
from scripts.study_supply93 import digest, infer


FIELDS = ("events", "argument_candidates", "candidates", "triples")
Span = tuple[int, int, int]


@dataclass(frozen=True)
class Source:
    turn: int
    speaker: str
    version: int
    fingerprint: str
    scope: str
    visible: bool = True

    def verify(self, position, turn, scope):
        if (type(self.turn) is not int or self.turn != position or self.speaker != turn["speaker"]
                or type(self.version) is not int or self.version < 1 or self.visible is not True
                or type(scope) is not str or not scope.strip() or self.scope != scope
                or self.fingerprint != digest(turn)["sha256"]):
            raise ValueError("unbound or inaccessible turn")


@dataclass(frozen=True)
class Frame:
    predicate: Span
    source: str
    quoter: str | None
    subjects: tuple[Span, ...]
    local: tuple[tuple[str, Span], ...]
    factuality: str
    negated: bool
    invalid: bool

    @classmethod
    def bind(cls, source, event):
        predicate = tuple(event["predicate"])
        if predicate[0] != source.turn:
            raise ValueError("frame is not from its emitting prefix")
        local = tuple((item["role"], tuple(item["span"])) for item in event["arguments"]
                      if item["span"][0] == source.turn)
        subjects = tuple(span for role, span in local if role in link._SUBJECT)
        quoted = event["quoted"] or event["source"] == "reported"
        return cls(predicate, event["source"], source.speaker if quoted else None, subjects, local,
                   event["factuality"], event["negated"], bool(veto(event)))


@dataclass(frozen=True)
class Node:
    source: Source
    topic: int
    frames: tuple[Frame, ...]
    restricted: bool


@dataclass(frozen=True)
class Edge:
    origin: Node
    target: Node
    frame: Frame
    role: str
    span: Span
    confidence: float
    introduced: bool

    @property
    def key(self):
        return self.frame.predicate, self.role, self.span

    @property
    def slot(self):
        return self.frame.predicate, link._SLOTS[self.role]


def refusal(origin, target, frame, live, revoked):
    start, end = origin.source.turn, target.source.turn
    if not 0 <= start < end or end - start > link._WINDOW or end != len(live) - 1:
        return "clock"
    if (origin.source.visible is not True or target.source.visible is not True or origin.source.scope != target.source.scope
            or origin.source != live[start] or target.source != live[end]):
        return "access_or_version"
    if start in revoked or end in revoked:
        return "revision"
    if origin.topic != target.topic:
        return "topic"
    if (origin.restricted or target.restricted or frame.invalid or frame not in target.frames
            or any(previous.negated for previous in origin.frames)):
        return "attribution"
    return None


def _decode(turns):
    captured = []
    original = transfer57.refine

    def observe(clean, candidates, arguments, context, **options):
        captured.append((candidates, arguments, context))
        return original(clean, candidates, arguments, context, **options)

    with patch.object(transfer57, "refine", observe):
        output, _ = infer(turns, "modal")
    (inputs,) = captured
    position = len(turns) - 1
    tail = {key: [item for item in output[key] if item["predicate"][0] == position] for key in FIELDS}
    return tail, inputs


def _node(turns, source, tail, context):
    frames = tuple(Frame.bind(source, event) for event in tail["events"])
    restricted = blocked(turns[-1]["text"]) or any(frame.invalid for frame in frames)
    return Node(source, context["segments"][-1], frames, restricted)


def _gate(turns, nodes, live, inputs, tail, counts):
    candidates, arguments, context = inputs
    target = nodes[-1]
    now = target.source.turn
    frames = {frame.predicate: frame for frame in target.frames}
    origins = {node.source.turn: node for node in nodes if node is not target}
    _, deadlines = link._deadlines(turns, context, False)
    revoked = {revision["predicate"][0] for revision in context["revisions"]}
    pool = tail["argument_candidates"]
    occupied = Counter((tuple(item["predicate"]), item["role"]) for item in pool)
    pool_keys = keys(pool)
    if (max(occupied.values(), default=0) > link._LIMIT or len(pool_keys) != len(pool)
            or not keys(tail["triples"]) <= pool_keys):
        raise ValueError("parent pool contract")
    offers = {}
    for item in pool:
        pred, role, span = transfer57._key(item)
        if pred not in frames or span[0] == now:
            continue
        if span[0] not in origins:
            raise ValueError("noncausal or expired parent link")
        if transfer57._LOCATION in item["evidence"]:
            counts["protected_location"] += 1
            continue
        offers[pred, role, span] = item["confidence"]
    additions = {}
    for frame in frames.values():
        for origin in reversed(list(origins.values())):
            for previous in origin.frames:
                if previous.negated or previous.invalid:
                    continue
                for role, span in previous.local:
                    key = frame.predicate, role, span
                    if key not in pool_keys:
                        additions[key] = 0.
    proposed = {}
    for (pred, role, span), confidence in (offers | additions).items():
        frame = frames[pred]
        origin = origins[span[0]]
        reason = refusal(origin, target, frame, live, revoked)
        if not reason and (now >= deadlines.get(span[0], now + 1) or now in deadlines):
            reason = "source_deadline"
        if reason:
            counts[reason] += 1
            continue
        if any(link._SLOTS[local_role] == link._SLOTS[role] for local_role, _ in frame.local):
            counts["local_winner"] += 1
            continue
        proposed[pred, role, span] = Edge(origin, target, frame, role, span, confidence,
                                          (pred, role, span) in additions)
    if not proposed:
        return ()
    extra = [dict(predicate=list(pred), role=role, span=list(span), confidence=.4, evidence=["m3:root"])
             for pred, role, span in proposed]
    legal = {transfer57._key(item) for item, _ in link.examples(
        turns, candidates, arguments + extra, context, expand=False)}
    edges = []
    for key, edge in proposed.items():
        if key not in legal:
            counts["parent_veto"] += 1
            continue
        if edge.introduced:
            if occupied[key[:2]] >= link._LIMIT:
                counts["full"] += 1
                continue
            occupied[key[:2]] += 1
        counts["root" if edge.introduced else "existing"] += 1
        edges.append(edge)
    return tuple(edges)


@dataclass
class Replay:
    parent: dict
    edges: tuple[Edge, ...]
    counts: Counter
    transcript: str

    def verify(self, turns):
        if digest(validate_turns(turns))["sha256"] != self.transcript:
            raise ValueError("stale graph or wrong transcript")


def replay(turns, *, sources=None, scope="fixture"):
    clean = validate_turns(turns)
    if sources is None:
        if scope != "fixture":
            raise ValueError("only the isolated fixture has implicit visibility")
        sources = tuple(Source(index, turn["speaker"], 1, digest(turn)["sha256"], scope)
                        for index, turn in enumerate(clean))
    sources = tuple(sources)
    for index, (source, turn) in enumerate(zip(sources, clean, strict=True)):
        if type(source) is not Source:
            raise ValueError("missing source binding")
        source.verify(index, turn, scope)
    parent = {field: [] for field in FIELDS}
    nodes = deque(maxlen=link._WINDOW + 1)
    edges, counts = [], Counter()
    for end in range(1, len(clean) + 1):
        prefix = clean[:end]
        tail, inputs = _decode(prefix)
        nodes.append(_node(prefix, sources[end - 1], tail, inputs[2]))
        edges.extend(_gate(prefix, nodes, sources[:end], inputs, tail, counts))
        for field in FIELDS:
            parent[field].extend(tail[field])
    return Replay(parent, tuple(edges), counts, digest(clean)["sha256"])
