"""Bounded role proposals and exact non-overlapping slot assignment for the engine."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict
import json
import re

from s90_integrated.schema import ContractError, ROLES, STATUS, utf16_offsets, validate_span
from s90_lanes.ranking import coefficients, fit, probability
from .spans import (
    CLASSIFIER, NUMBER, PLACE, PUNCT, THIRD, TIME, _coordinates, _predicate_span, _proposal_score, animate,
)

_SUBJECT = {"actor", "experiencer"}
_PERSONAL = {"我", "你", "我们", "你们", "自己", "本人"}
_SLOTS = {role: 1 << i for i, role in enumerate(sorted(ROLES))}
_SLOTS["experiencer"] = _SLOTS["actor"]
_MARKER = "rank:role-v3"
# Bound work per predicate independently of transcript length.
_WINDOW = 4
_LIMIT = 4
_QUANTITY = re.compile(rf"(?:{CLASSIFIER.pattern}|{NUMBER}(?:公斤|[箱组批盘套串盒筐罐盆桶篮斤]))")
_HEAD_PREFIX = re.compile(rf"{_QUANTITY.pattern}$")
_REPORTED = re.compile(r'''[“”‘’「」『』"＂]|据说|听说|转述|假如|如果|要是|说[：:]''')
_DECORATION = re.compile(r"^(?:一下|一点|点|的|个|了|过|着|再|也|还|那|正好|刚才|刚|后来|已经)+")
_TRAILING = re.compile(r"(?:了没|一下|怎么|一直|可能|本来|肯定|正在|已经|特别|先|又|再|才|都|也|还|能|会|来|去|想|不|没|的|吧|呗|点)+$")


def select_links(predicate, arguments):
    """Weighted interval scheduling with a role mask. Leaving a slot empty costs zero."""
    target = _predicate_span(predicate)
    options = []
    for argument in arguments:
        p = _coordinates(argument["predicate"])
        if p != target:
            continue
        span = _coordinates(argument["span"])
        if span[0] > p[0]:
            continue
        score = _proposal_score(argument)
        if score is None or not 0 <= score <= 1:
            raise ContractError("invalid link confidence")
        options.append(dict(argument, predicate=p, span=span, confidence=score, joint_score=score))
    ranked = sorted((a for a in options if a["joint_score"] > .5),
                    key=lambda a: (a["span"][0], a["span"][2], a["span"][1], a["role"]))
    ends = [(a["span"][0], a["span"][2]) for a in ranked]
    paths = [{0: (0., ())}]
    for i, a in enumerate(ranked):
        bit = _SLOTS[a["role"]]
        t, start, _ = a["span"]
        previous = bisect_right(ends, (t, start), hi=i)
        current = paths[-1].copy()
        for mask, (gain, indices) in paths[previous].items():
            if bit & mask:
                continue
            score = gain + a["joint_score"] - .5
            if mask | bit not in current or current[mask | bit][0] < score:
                current[mask | bit] = score, indices + (i,)
        paths.append(current)
    _, best = max(paths[-1].values(), key=lambda pair: pair[0])
    chosen = [ranked[i] for i in best]
    rejected = [a for a in options if a not in chosen]
    conflicts = set()
    for a in chosen:
        for other in rejected:
            if other["joint_score"] <= .5:
                continue
            t, start, end = a["span"]
            u, left, right = other["span"]
            if (_SLOTS[a["role"]] == _SLOTS[other["role"]] or
                    (t == u and left < end and start < right)):
                conflicts.add(a["role"])
    return sorted(chosen, key=lambda a: a["role"]), rejected, sorted(conflicts)


def _variants(surface):
    """Return subspans in code points, never offsets into a normalised sentence."""
    for pattern in (_DECORATION, _QUANTITY, TIME):
        match = pattern.match(surface)
        if match and match.end() < len(surface):
            yield match.end(), len(surface)
    tail = _TRAILING.search(surface)
    if tail and tail.start():
        yield 0, tail.start()
    if "的" in surface:
        split = surface.rindex("的")
        if split and split + 1 < len(surface):
            yield 0, split
            yield split + 1, len(surface)


def _deadlines(turns, context, as_of):
    """Earliest unavailable turn for anchors and for unlabelled source spans."""
    if type(as_of) is not bool:
        raise ContractError("invalid history clock")
    by_predicate = {}
    by_origin = {}
    for revision in context["revisions"]:
        predicate = tuple(validate_span(revision.get("predicate"), turns))
        origin = predicate[0]
        cutoff = revision.get("turn")
        if not (as_of and type(cutoff) is int and 0 <= origin < cutoff < len(turns)
                and turns[cutoff]["speaker"] == turns[origin]["speaker"]
                and revision.get("type") in ("cancel", "correction")
                and isinstance(revision.get("prior_status"), str)
                and revision.get("prior_status") in STATUS - {"rejected"}):
            cutoff = origin
        else:
            try:
                if validate_span(revision.get("span"), turns)[0] != cutoff:
                    cutoff = origin
            except ContractError:
                cutoff = origin
        by_predicate[predicate] = min(by_predicate.get(predicate, cutoff), cutoff)
        by_origin[origin] = min(by_origin.get(origin, cutoff), cutoff)
    for event in context["events"]:
        predicate = tuple(event["predicate"])
        origin = predicate[0]
        if event.get("source") in {"reported", "hypothetical"}:
            by_origin[origin] = origin
        if event.get("status") == "rejected":
            cutoff = by_predicate.get(predicate, origin)
            by_origin[origin] = min(by_origin.get(origin, cutoff), cutoff)
    for index, turn in enumerate(turns):
        if _REPORTED.search(turn["text"]):
            by_origin[index] = index
    return by_predicate, by_origin


def examples(turns, candidates, arguments, context, *, expand=True, as_of=False):
    """Yield candidates and features without labels, future mentions or recursive propagation."""
    raw = [turn["text"].encode("utf-16-le") for turn in turns]
    # Do not infer a unique addressee from adjacency in group conversations.
    participants = set()
    dyadic = []
    for turn in turns:
        participants.add(turn["speaker"])
        dyadic.append(len(participants) == 2)
    segments = context["segments"]
    if len(segments) != len(turns) or any(type(segment) is not int for segment in segments):
        raise ContractError("invalid topic segments")
    revised, deadlines = _deadlines(turns, context, as_of)
    by_pred = defaultdict(list)
    for a in arguments:
        by_pred[tuple(a["predicate"])].append(a)
    active = defaultdict(list)
    for c in candidates:
        p = tuple(c["span"])
        if "fusion:alternative" not in c["evidence"] and p[0] < revised.get(p, len(turns)):
            active[p[0]].append(p)

    def text(span):
        t, lo, hi = span
        return raw[t][lo * 2:hi * 2].decode("utf-16-le")

    def allowed(origin, target, span):
        if origin == target:
            return True
        if not (0 < target - origin <= _WINDOW and segments[origin] == segments[target]):
            return False
        if target >= deadlines.get(origin, len(turns)):
            return False
        word = text(span)
        if word in THIRD or word in {"你们", "自己"}:
            return False
        if word == "你":
            return dyadic[target] and origin + 1 == target and turns[origin]["speaker"] != turns[target]["speaker"]
        if turns[origin]["speaker"] != turns[target]["speaker"] and re.search(r"[我你]|本人|自己", word):
            return False
        return True

    # Only explicit local arguments of an active event can introduce an anchor.
    anchors = defaultdict(list)
    for t, bounds in active.items():
        for p in bounds:
            for a in by_pred[p]:
                if a["span"][0] != t or a["confidence"] < .5:
                    continue
                if a["role"] in _SUBJECT | {"theme", "recipient", "location", "time"}:
                    anchors[t].append((p, a["role"], tuple(a["span"])))

    for c in candidates:
        p = tuple(c["span"])
        t, start, end = p
        options = {}
        support = defaultdict(set)
        local = set()

        # Actor and experiencer compete for the same slot in select_links.
        # A locally expressed subject blocks *both* kinds of implicit subject.
        explicit_subject = any(
            a["role"] in _SUBJECT and a["span"][0] == t and a["confidence"] >= .5
            and a["span"][2] <= start and animate(text(a["span"])) and text(a["span"]) not in THIRD
            for a in by_pred[p]
        )

        def add(role, span, value, cues):
            if span[0] < t and role in _SUBJECT and explicit_subject:
                return
            if span[0] == t and span[1] < end and span[2] > start:
                return
            if not allowed(span[0], t, span):
                return
            if span[0] < t and text(span) == "你" and role not in _SUBJECT:
                return
            key = role, span
            if key not in options or value > options[key]["confidence"]:
                options[key] = dict(predicate=list(p), role=role, span=list(span),
                                    confidence=value, evidence=cues)

        for a in by_pred[p]:
            s = tuple(a["span"])
            add(a["role"], s, a["confidence"], a["evidence"])
            if s[0] == t and a["confidence"] >= .5 and text(s) not in THIRD:
                local.add(a["role"])
        if expand:
            for origin in range(max(0, t - _WINDOW), t + 1):
                for q, role, span in anchors[origin][-16:]:
                    if origin == t and (q[2] > start or span[2] > start):
                        continue
                    if not allowed(origin, t, span):
                        continue
                    support[span].add(role)
                    if origin < t and role == "time":
                        continue
                    if origin == t and re.search(r"[。！？!?；;“”]", text((t, q[2], start))):
                        continue
                    candidates_for_role = {role}
                    if role in _SUBJECT:
                        candidates_for_role.update(("actor", "experiencer", "theme"))
                    if role in _SUBJECT | {"theme"} and any(
                            x in turns[t]["text"] for x in ("给", "向", "对", "帮", "替")):
                        candidates_for_role.add("recipient")
                    for r in sorted(candidates_for_role - local):
                        add(r, span, .62 if role == r else .42, ["link:anchor", "prior:" + role])
            for (role, span), item in list(options.items()):
                word = text(span)
                if len(word) < 2:
                    continue
                offsets = utf16_offsets(word)
                for l, r in _variants(word):
                    sub = span[0], span[1] + offsets[l], span[1] + offsets[r]
                    if word[l:r].strip():
                        add(role, sub, item["confidence"] * .8, ["link:boundary"])
                if span[0] == t:
                    for q in active[t]:
                        if span[1] < q[1] < span[2] and q[1] >= end:
                            add(role, (t, span[1], q[1]), item["confidence"] * .9, ["link:serial"])

        for (role, span), item in options.items():
            i, left, right = span
            word = text(span)
            current = turns[t]["text"]
            before = turns[i]["text"]
            history = i < t
            human = animate(word)
            speaker = turns[t]["speaker"] == turns[i]["speaker"]
            prefix = raw[i][max(0, 2 * left - 16):2 * left].decode("utf-16-le", "ignore")
            features = {
                "prior": item["confidence"], "role:" + role: 1,
                "distance": t - i, "same_speaker": int(speaker),
                "width": min(8, len(word)), "history": int(history),
                "first": int(left == 0), "last": int(right * 2 == len(raw[i])),
                "initial": int(start == 0), "local_slot": int(role in local),
                "human": int(human), "time": int(bool(TIME.fullmatch(word))),
                "place": int(bool(PLACE.search(word))), "number": int(bool(_QUANTITY.search(word))),
                "bare_quantity": int(bool(_QUANTITY.fullmatch(word))),
                "nominal_head": int(bool(_HEAD_PREFIX.search(prefix))),
                "addressee": int(word == "你"), "self": int(word == "我"),
                "subject": int(role in _SUBJECT), "person_subject": int(human and role in _SUBJECT),
                "personal": int(word in _PERSONAL), "pronoun": int(word in THIRD),
                "mixed_person": int(len(word) > 1 and bool(set(word) & set("我他你她"))),
                "source_question": int(before.endswith(("?", "？"))),
                "question": int(current.endswith(("?", "？"))),
                "support": int(bool(support[span])), "match": int(role in support[span]),
                "before": int(not history and right <= start),
                "punct": int(bool(PUNCT.search(word))),
                "has_time": int(role != "time" and bool(TIME.search(word))),
                "modifier": int(bool(_TRAILING.search(word) or _DECORATION.match(word))),
                "particle": int(bool(set(word) & set("了吗呢啊吧也没又都很"))),
                "verb_inside": int(any(left <= q[1] and q[2] <= right for q in active[i])),
            }
            features.update((cue, 1) for cue in item["evidence"] if cue.startswith(
                ("frame:", "cue:", "predicate:", "link:", "prior:")))
            yield item, features


def scored_links(turns, candidates, arguments, context, *, expand=True, as_of=False):
    models = coefficients("role_rank")
    for item, vector in examples(turns, candidates, arguments, context, expand=expand, as_of=as_of):
        model = models["history" if vector["history"] else "local"]
        score = probability(model, vector)
        yield dict(item, confidence=round(score, 6), evidence=[*item["evidence"], _MARKER])


def refine(turns, candidates, arguments, context, *, expand=True, state_model=None, expand_subjects=True,
           subject_margin=False, extra_states=(), as_of=False):
    ranked = scored_links(turns, candidates, arguments, context, expand=expand, as_of=as_of)
    if state_model is not None:
        from .subject import rerank
        ranked = rerank(turns, candidates, ranked, state_model, expand=expand_subjects, states_only=True,
                        margin=subject_margin, extra_states=extra_states)
    counts = Counter()
    output = []
    for item in sorted(ranked, key=lambda a: (a["predicate"], a["role"], -a["confidence"], a["span"])):
        key = tuple(item["predicate"]), item["role"]
        counts[key] += 1
        if counts[key] <= _LIMIT:
            output.append(item)
    return output


def _fit_scope(rows, predictor, *, history):
    from s90_lanes.crossturn.api import resolve
    from s90_lanes.integration.api import _seed_events
    from .api import predict_arguments

    samples, labels = [], []
    for row in rows:
        turns = row["turns"]
        candidates = predictor(turns)
        arguments = predict_arguments(turns, candidates)
        context = resolve(turns, _seed_events(candidates, arguments))
        gold = {}
        for event in row["gold"]["events"]:
            roles = event.get("roles")
            if roles is None:
                roles = {item["role"]: item["span"] for item in event["arguments"]}
            gold[tuple(event["predicate"])] = roles
        for item, vector in examples(turns, candidates, arguments, context):
            predicate = tuple(item["predicate"])
            if predicate not in gold or bool(vector['history']) != history:
                continue
            samples.append(vector)
            labels.append(int(gold[predicate].get(item["role"]) == item["span"]))
    positives = sum(labels)
    if not 0 < positives < len(labels):
        raise ValueError('both positive and negative training links required')
    return fit(samples, labels, (len(labels) - positives) / positives)


def train(*, legacy=False):
    """Keep the local head fixed; only unified train has comparable history supervision."""
    from s90_lanes.eval.dataset import read_rows
    from s90_lanes.predicate.api import predict_candidates, predict_engine_candidates
    from .corpus import load

    training = read_rows('train')
    augmented = training + load('train')
    return dict(local=_fit_scope(augmented, predict_candidates, history=False),
                history=_fit_scope(augmented if legacy else training,
                                   predict_candidates if legacy else predict_engine_candidates, history=True))


if __name__ == "__main__":
    print(json.dumps(train(), ensure_ascii=False, sort_keys=True, indent=2))
