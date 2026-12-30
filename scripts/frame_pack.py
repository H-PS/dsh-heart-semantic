"""Offline cross-frame competition on the active modal lattice, one process per arm."""
from collections import defaultdict
from contextlib import contextmanager
from unittest.mock import patch
from dataclasses import dataclass
from itertools import combinations
from math import isfinite

Span = tuple[int, int, int]
ARMS = ("local_mass", "prior")


@dataclass(frozen=True)
class Frame:
    span: Span
    confidence: float
    links: tuple[tuple[Span, float], ...]


@dataclass(frozen=True)
class Selection:
    edges: tuple[tuple[Span, Span], ...]
    lost: tuple[Span, ...]


def solve(frames, arm):
    """Find the maximum supported compatible frame set per turn, breaking ties by span."""
    if arm not in ARMS:
        raise ValueError("unknown objective")
    turns = defaultdict(dict)
    for frame in frames:
        t = frame.span[0]
        if frame.span in turns[t] or len(turns[t]) >= 8:
            raise ValueError("duplicate or overfull predicate set")
        if any(s[0] > t for s, _ in frame.links):
            raise ValueError("future argument")
        scores = [frame.confidence, *(score for _, score in frame.links)]
        if any(not isfinite(v) or not .5 <= v <= 1 for v in scores):
            raise ValueError("inactive or invalid frame")
        turns[t][frame.span] = frame

    edges, lost = [], []
    for t, group in sorted(turns.items()):
        spans = sorted(group)
        masks = []
        for i, j in combinations(range(len(spans)), 2):
            a, b = spans[i], spans[j]
            if any(s[0] == t and s[1] < q[2] and q[1] < s[2]
                   for p, q in ((a, b), (b, a)) for s, _ in group[p].links):
                edges.append((a, b))
                masks.append((1 << i) | (1 << j))
        if not masks:
            continue

        weights = []
        for p in spans:
            gain = round(group[p].confidence * 1_000_000) - 500_000
            if arm == "local_mass":
                gain += sum(round(score * 1_000_000) - 500_000
                            for s, score in group[p].links if s[0] == t)
            weights.append(gain)
        # At most 256 subsets. An isolated frame is always retained, even at zero gain.
        choices = (tuple(i for i in range(len(spans)) if mask & (1 << i))
                   for mask in range(1 << len(spans)) if all(mask & edge != edge for edge in masks))
        best = min(choices, key=lambda x: (-sum(weights[i] for i in x), -len(x), x))
        lost.extend(p for i, p in enumerate(spans) if i not in best)
    return Selection(tuple(edges), tuple(lost))


@contextmanager
def intervene(arm):
    """Restrict the joint gate only. Do not replace link selection or the assertion guard."""
    from s90_lanes.argument.link import select_links
    from s90_lanes.joint import api as joint
    from s90_lanes.joint.aspect import is_adverbial

    if arm not in ARMS:
        raise ValueError("unknown objective")
    normalize, confidence = joint._normalise_arguments, joint._frame_confidence
    records = []
    blocked = set()

    def prepare(turns, raw, predicates, *, infer):
        if infer:
            raise ValueError("expected ranked modal links")
        pool = normalize(turns, raw, predicates, infer=infer)
        by_predicate = defaultdict(list)
        for a in pool:
            by_predicate[tuple(a["predicate"])].append(a)
        edits = joint._speech_edits(turns)
        frames = []
        for p in predicates:
            span = tuple(p["predicate"])
            t, left, _ = span
            if p["confidence"] < joint.PREDICATE_THRESHOLD or is_adverbial(turns, span):
                continue
            options = by_predicate[span]
            # The original decoder disallows pre-repair arguments after the edit cue.
            edit = edits.get(t)
            if edit and left >= edit.cue_end:
                options = [a for a in options if a["span"][0] != t or a["span"][1] >= edit.cue_end]
            chosen, rejected, _ = select_links(p, options)
            if confidence(p, chosen, rejected) >= joint.PREDICATE_THRESHOLD:
                links = tuple((tuple(a["span"]), a["joint_score"]) for a in chosen)
                frames.append(Frame(span, p["confidence"], links))
        result = solve(frames, arm)
        records.append(result)
        blocked.clear()
        blocked.update(result.lost)
        return pool

    def gate(predicate, chosen, rejected):
        if tuple(predicate["predicate"]) in blocked:
            return 0.
        # Includes the guard's separate call with transferred options removed.
        return confidence(predicate, chosen, rejected)

    with patch.object(joint, "_normalise_arguments", prepare), patch.object(joint, "_frame_confidence", gate):
        yield records
