"""Opt-in dev predictor. Change the proposal stage, keep B's scoring and beam."""
from functools import partial
import re

from baselines.s89_b import engine, lattice
from baselines.s89_b.memory import State, Utterance
from baselines.s89_b.ranker import Ranker
from baselines.s89_b.scope import CORRECT, SWITCH
from pred89.features import sigmoid
from s90_integrated.decoder import _normalise_b
from s90_integrated.schema import provenance, validate_result, validate_turns

from .boundary import _asked_modal, _unselected_anchor, propose
from .features import suppress_local_non_event
from .model import _kind_for_surface


# These objects complete the activity, unlike independently referential
# objects such as 书 in 看了书 or 衣服 in 洗了衣服.
_BOUND_OBJECTS = frozenset("洗澡 见面 帮忙 跑步 散步 睡觉 吵架 排队 叹气".split())
_SENTENCE_END = re.compile(r"[。！？!?；;.\n]")


def _expire_bound_objects(utterance, cues, selected, state):
    """Keep local roles, but don't offer an activity suffix as a later noun."""
    if not selected or not state.things:
        return
    themes = {event["predicate"]: event["roles"].get("theme") for event in selected}
    turn, offsets = utterance.turn, utterance.offsets
    bound = set()
    for cue in cues:
        if "separable" not in cue.signals or cue.word[0] + cue.word[-1] not in _BOUND_OBJECTS:
            continue
        head = turn, offsets[cue.start], offsets[cue.start + 1]
        # The frame consumes an aspect marker but retains any measure (个澡).
        start = cue.start + (2 if cue.word[1] in lattice.ASPECT else 1)
        complement = turn, offsets[start], offsets[cue.end]
        if themes.get(head) == complement:
            bound.add(complement)
    if bound:
        state.things = tuple(ref for ref in state.things if ref.span not in bound)


class _CueScores:
    """Retain the actual search margins for one turn, including rejected cues."""

    def __init__(self, ranker):
        self.ranker = ranker
        self.margins = {}

    def predicate(self, text, cue):
        margin = self.ranker.predicate(text, cue)
        self.margins[cue] = margin
        return margin


def _candidate_kind(cue):
    if "echo" in cue.signals or "modal_reply" in cue.signals or "reply_only" in cue.signals:
        return "ellipsis"
    if cue.kind in ("feeling", "mental", "condition", "weather"):
        return "state"
    kind = _kind_for_surface(cue.word)
    return "explicit" if kind == "ellipsis" else kind


def _scored_candidates(utterance, cues, margins, selected, previous):
    # Only winning events may create argument boundaries. Alternatives keep
    # their relative span scores, capped as in the other predicate routes.
    active = {event["predicate"]: event["confidence"] for event in selected}
    for cue in cues:
        if suppress_local_non_event(utterance.text, cue.start, cue.end):
            continue
        span = cue.span(utterance.turn, utterance.offsets)
        evidence = list(cue.signals)
        kind = _candidate_kind(cue)
        bare_modal = "modal_reply" in evidence and not cue.word.startswith("也")
        if kind == "ellipsis" and previous and (not bare_modal or previous.get("modal_source")):
            # Keep position-dependent evidence out of the frozen ranker.
            turn, start, end = previous["predicate"]
            evidence.append(f"antecedent:{turn}:{start}:{end}")
        if span in active:
            score = active[span]
        else:
            evidence.append("fusion:alternative")
            score = min(.45, sigmoid(margins[cue]))
        yield dict(predicate=span, confidence=score, kind=kind, evidence=evidence)


def _next_anchor(utterance, cues, selected):
    """Retain at most one adjacent referent independently of B's memory."""
    text = utterance.text
    end = len(text.rstrip("。！？!?；;.\n\t "))
    start = max((m.end() for m in _SENTENCE_END.finditer(text, 0, end)), default=0)
    if selected:
        # A switch or correction can fall outside every winning frame.
        # Compare the start of the last sentence and frame in UTF-16.
        last = selected[-1]
        position = last["predicate"][1]
        if position >= utterance.offsets[start]:
            if any(utterance.offsets[m.end()] > position
                   for pattern in (SWITCH, CORRECT) for m in pattern.finditer(text, start)):
                return None
            if last["factuality"] == "unknown":
                # In 我会修车，你能吗？ the preceding clause is not the
                # predicate of the question. Never borrow it for bare 能.
                asked = _asked_modal(text.rstrip())
                if asked and position >= utterance.offsets[asked.end()]:
                    return dict(last, modal_source=True)
            return last
    return _unselected_anchor(utterance, cues, start)


def _search_cues(cues):
    # A proposal cannot supply a lemma to B. An echo on that path would
    # copy state.last instead, which can belong to a much older turn.
    return [cue for cue in cues if "reply_only" not in cue.signals]


def predict(turns, *, compact=True):
    """Run the alternative lattice without patching the shared B engine."""
    route = "boundary" if compact else "boundary-wide"
    return _decode(turns, partial(propose, compact=compact), route)


predict_wide = partial(predict, compact=False)


def predict_interior(turns):
    """Test internal complement edges with the same frozen search as predict."""
    return _decode(turns, partial(propose, interior=True), "boundary-interior")


def _decode(turns, proposer, route, *, trace=None, integrated=False):
    clean = validate_turns(turns)
    ranker = Ranker.load()
    state = State()
    candidates, events, pools = [], [], {}
    previous = None
    for index, turn in enumerate(clean):
        utterance = Utterance(index, turn)
        if SWITCH.match(utterance.text):
            state.reset()
            previous = None
        if integrated:
            question = None
            if index and clean[index - 1]["speaker"] != turn["speaker"]:
                question = clean[index - 1]["text"].rstrip()
            cues = proposer(utterance.text, previous, question=question)
        else:
            cues = proposer(utterance.text, state.last)
        if trace is not None:
            trace.append(cues)
        # Each path forks the same pre-turn state. Only the winning branch
        # contributes roles and argument candidates, as in external_b.
        branches = []
        scorer = _CueScores(ranker) if integrated else ranker
        searchable = _search_cues(cues) if integrated else cues
        if integrated:
            searchable = [cue for cue in searchable
                          if not suppress_local_non_event(utterance.text, cue.start, cue.end)]
        for score, path in lattice.paths(utterance.text, searchable, scorer):
            support, memory, selected, pool = engine.decode_path(state, utterance, path, ranker)
            branches.append((score + support, memory, selected, pool))
        _, state, selected, pool = max(branches, key=lambda branch: branch[0])
        if integrated:
            for cue in cues:
                if "reply_only" in cue.signals:
                    scorer.predicate(utterance.text, cue)
            _expire_bound_objects(utterance, cues, selected, state)
            candidates.extend(_scored_candidates(utterance, cues, scorer.margins, selected, previous))
            previous = _next_anchor(utterance, cues, selected)
        else:
            candidates.extend(dict(predicate=cue.span(index, utterance.offsets), evidence=cue.signals)
                              for cue in cues)
        events.extend(selected)
        pools.update(pool)

    raw = dict(candidates=candidates, events=events, entities=list(state.entities.values()))
    result = _normalise_b(raw, pools, clean, mode="experimental")
    if integrated:
        for candidate, original in zip(result["candidates"], candidates, strict=True):
            candidate["kind"] = original["kind"]
    # The shared projection hard-codes B's origin. Make the experimental
    # lineage explicit on every exported object, including nested arguments.
    version = "boundary-v5" if integrated else "boundary-v1"
    origin = provenance(route, commit=version, artifact="s90_lanes/predicate/boundary",
                        mode="experimental")
    for name in ("candidates", "events", "argument_candidates", "triples", "entities"):
        for item in result[name]:
            for record in (item, *item.get("arguments", ())):
                record["provenance"] = dict(origin)
    for index, event in enumerate(result["events"]):
        event["id"] = f"{route}:e{index}"
    result["provenance"] = origin
    result["diagnostics"] = dict(route=route, mode="experimental", decoder="external_b",
                                 decoder_commit=result["diagnostics"]["source_commit"])
    return validate_result(result, clean)
