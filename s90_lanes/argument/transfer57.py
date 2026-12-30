"""Read-only one-hop role transfer. No training, dialogue state or global overrides.

`propose` stops at the diagnostic pool. A joint caller can instead inject
`refine`, then use `requires_support` on the exact post-edit options and
`guard_claim` before applying the normal dialogue and revision policies.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from heapq import nlargest
import json
from math import exp
from pathlib import Path
import re

from s90_integrated.schema import ContractError, validate_turns
from . import link
from .spans import BODY, EXIST, PUNCT, THIRD, TIME, animate, predicate_kind

MODEL = Path(__file__).with_suffix(".json")
MODEL_SHA256 = "748d39c62ca19077d4ea9ebb20126629d3ee8fe7bd06ae92eda267015604ae9d"
_SOURCE_ROLES = frozenset(("actor", "experiencer", "theme", "recipient", "location"))
_SOURCE_CAP = 8
_LOCAL = "history48:local"
_SLOT = "history49:slot"
_LOCATION = "origin55:localizer"
_SHARED = "origin55:shared-theme"


def _model():
    # Check the artifact on every call, including warm workers. No mutable cache.
    data = MODEL.read_bytes()
    if sha256(data).hexdigest() != MODEL_SHA256:
        raise ContractError("unexpected transfer model")
    return json.loads(data)


def _key(item):
    return tuple(item["predicate"]), item["role"], tuple(item["span"])


def _text(raw, span):
    turn, left, right = span
    return raw[turn][2 * left:2 * right].decode("utf-16-le")


def _pairs(raw, index, base):
    """At most one distinct (place, object) per existential source turn."""
    places = defaultdict(set)
    objects = defaultdict(dict)
    existentials = {p for p in index if EXIST.fullmatch(_text(raw, p))}
    for item in base:
        p, role, s = _key(item)
        if p not in existentials or s[0] != p[0]:
            continue
        if role == "theme" and s[1] >= p[2] and item["confidence"] > .5:
            if not PUNCT.search(_text(raw, (p[0], p[2], s[2]))):
                objects[p][s] = item["confidence"]
        if role not in ("theme", "actor", "location") or s[2] > p[1]:
            continue
        word = _text(raw, s)
        if word[-1] not in "里内外上下" or PUNCT.search(_text(raw, (s[0], s[1], p[1]))):
            continue
        head = word[:-1]
        if (not head.strip() or TIME.search(head) or head in THIRD or animate(head)
                or BODY.search(head) or re.search(r"[我你他她它]|自己|本人", head)):
            continue
        # Each accepted suffix occupies one UTF-16 unit.
        places[p].add((s[0], s[1], s[2] - 1))
    grouped = defaultdict(dict)
    for p, heads in places.items():
        if len(heads) == len(objects[p]) == 1:
            place, = heads
            obj, = objects[p]
            grouped[p[0]][place, obj] = p, objects[p][obj]
    return {turn: next(iter(group.items())) for turn, group in grouped.items() if len(group) == 1}


def _active(candidate):
    return int("fusion:alternative" not in candidate["evidence"])


def _sources(index, base, pairs):
    # Only first-pass local evidence may seed another turn. Reserve a place
    # inside the existing top eight, including when the bank is already full.
    pool = defaultdict(dict)
    for item in base:
        p, role, s = _key(item)
        if s[0] == p[0] and role in _SOURCE_ROLES:
            value = item["confidence"], _active(index[p]), index[p]["score"]
            pool[s[0]][role, s] = max(value, pool[s[0]].get((role, s), ()))
    bank = {i: nlargest(_SOURCE_CAP, ((v, r, s) for (r, s), v in group.items()))
            for i, group in pool.items()}
    for i, ((place, _), (p, strength)) in pairs.items():
        entries = bank.setdefault(i, [])
        if not any((r, s) == ("location", place) for _, r, s in entries):
            score = strength, _active(index[p]), index[p]["score"]
            entries[_SOURCE_CAP - 1:] = [(score, "location", place)]
    return bank


def _groups(turns, candidates, arguments, context, base, index, bank, raw, *, as_of=False):
    present = {_key(a) for a in base}
    counts = Counter((p, role) for p, role, _ in present)
    local, history = Counter(), Counter()
    for item in base:
        p, role, s = _key(item)
        slot = p, link._SLOTS[role]
        rivals = local if p[0] == s[0] else history
        rivals[slot] = max(rivals[slot], item["confidence"])
    extras, features = [], {}
    for p, target in index.items():
        for origin in range(max(0, p[0] - link._WINDOW), p[0]):
            for (strength, active, prior), role, span in bank.get(origin, ()):
                occupied = counts[p, role]
                if occupied >= link._LIMIT or (p, role, span) in present:
                    continue
                extras.append(dict(predicate=list(p), span=list(span), role=role, confidence=.4,
                                   evidence=[_LOCAL, link._MARKER]))
                features[p, role, span] = dict(local=strength, active=active, source_predicate=prior,
                                               target_predicate=target["score"], occupied=occupied)
    groups = defaultdict(list)
    if not extras:
        return groups
    # Reuse the engine's speaker, topic and revision vetoes before competition.
    for item, vector in link.examples(turns, candidates, arguments + extras, context, expand=False, as_of=as_of):
        if not item["evidence"] or item["evidence"][0] != _LOCAL:
            continue
        p, role, span = _key(item)
        slot = p, link._SLOTS[role]
        vector.update(features[p, role, span])
        vector.update(target_active=_active(index[p]), local_rival=local[slot], history_rival=history[slot],
                      occupied_local=int(local[slot] > .5), occupied_history=int(history[slot] > .5))
        vector["type:" + predicate_kind(_text(raw, p))] = 1
        groups[slot].append((item, vector))
    return groups


def _best(group, weights):
    """Keep one diagnostic winner per slot. NULL has logit zero in every group."""
    logits = [weights["bias"] + sum(weights.get(k, 0.) * v for k, v in vec.items()) for _, vec in group]
    offset = max(0., max(logits))
    mass = [exp(z - offset) for z in logits]
    total = exp(-offset) + sum(mass)
    scores = [m / total for m in mass]
    winner = max(range(len(group)), key=lambda i: (scores[i], _key(group[i][0])))
    item = group[winner][0]
    return dict(item, confidence=round(scores[winner], 6), evidence=[*item["evidence"], _SLOT])


def _place_scores(turns, raw, base, additions, pairs, stems):
    """Condition a reserved location on the independently selected shared object."""
    by_predicate = defaultdict(list)
    for item in base:
        by_predicate[tuple(item["predicate"])].append(item)
    derived = []
    for item in additions:
        p, role, s = _key(item)
        pair = pairs.get(s[0])
        if role == "location" and pair and pair[0][0] == s:
            item["confidence"] = 0.
            item["evidence"].append(_LOCATION)
            derived.append(item)
        else:
            by_predicate[p].append(item)
    for item in derived:
        p, _, s = _key(item)
        if (p[0] != s[0] + 1 or link._REPORTED.search(turns[p[0]]["text"])
                or any(a["role"] == "location" for a in by_predicate[p])):
            continue
        (_, obj), (_, strength) = pairs[s[0]]
        chosen, _, _ = link.select_links(dict(predicate=list(p)), by_predicate[p])
        for other in chosen:
            if other["role"] == "theme" and tuple(other["span"]) == obj:
                item["evidence"].append(_SHARED)
                if _text(raw, p) in stems:
                    item["confidence"] = min(strength, other["confidence"])
                    item["evidence"].append("origin56:locative-complement")
                else:
                    item["evidence"].append("origin56:unsupported")


def refine(turns, candidates, arguments, context, *, arm="postposition", state_model=None, extra_states=(),
           as_of=False):
    """A call-scoped refinement strategy on the validated four-stage inputs."""
    if arm not in ("guard", "postposition"):
        raise ContractError("unknown transfer strategy")
    model = _model()
    base = link.refine(turns, candidates, arguments, context, state_model=state_model, extra_states=extra_states,
                       as_of=as_of)
    raw = [row["text"].encode("utf-16-le") for row in turns]
    index = {tuple(c["span"]): c for c in candidates}
    pairs = _pairs(raw, index, base) if arm == "postposition" else {}
    bank = _sources(index, base, pairs)
    groups = _groups(turns, candidates, arguments, context, base, index, bank, raw, as_of=as_of)
    additions = [_best(group, model["weights"]) for group in groups.values()]
    if pairs:
        _place_scores(turns, raw, base, additions, pairs, model["stems"])
    return base + additions


def requires_support(predicate, options, selected):
    """Recheck one frame without transferred options, after filtering speech edits."""
    if not any(_SLOT in a["evidence"] for a in selected):
        return False
    from s90_lanes.joint import api as joint

    original = [a for a in options if _SLOT not in a["evidence"]]
    accepted, rejected, _ = link.select_links(predicate, original)
    return joint._frame_confidence(predicate, accepted, rejected) < joint.PREDICATE_THRESHOLD


def guard_claim(claim, weak):
    """Only a new, unsupported default assertion is downgraded."""
    if weak and claim["reason"] == "speaker_assertion":
        return dict(claim, factuality="unknown", reason="history_without_independent_assertion",
                    unresolved=True, memory_eligible=False)
    return dict(claim)


def propose(turns, *, arm="postposition"):
    """Compute the pre-joint argument pool. No output of this function grants a write."""
    from s90_lanes.crossturn.api import resolve
    from s90_lanes.integration import api as engine
    from s90_lanes.predicate.api import predict_consensus_candidates
    from . import subject, subject_type
    from .api import predict_arguments

    clean = validate_turns(turns)
    for turn in clean:
        turn["speaker"].encode("utf-8")
    candidates = engine._predicates(predict_consensus_candidates(clean), clean)
    arguments = engine._arguments(predict_arguments(clean, candidates, bind_slots=False), clean, with_predicate=True,
                                  predicates={tuple(c["span"]) for c in candidates})
    context = engine._context(resolve(clean, engine._seed_events(candidates, arguments)), clean)
    states = subject_type.extra_states(clean, candidates, subject_type.load_model())
    pool = refine(clean, candidates, arguments, context, arm=arm,
                  state_model=subject.state_model(), extra_states=states)
    return dict(arm=arm, model_sha256=MODEL_SHA256, stage="argument-pool", candidates=candidates,
                argument_candidates=engine._arguments(pool, clean, with_predicate=True))
