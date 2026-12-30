"""Explicit CPU predictor. Infer a clause head by marginalising its role readings.

The boundary lattice and the frozen competition head supply the prior. Each
head gets its own analysis of the uncut clause. Compare the expected support
under its readings with the null hypothesis, then bind the best *whole*
reading of the selected head. No other decoder's events enter this chart.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import groupby
from math import exp
from operator import itemgetter
import re
from typing import NamedTuple

from baselines.s89_b.lattice import KINDS
from s90_integrated.schema import (
    SCHEMA, ContractError, provenance, validate_result, validate_turns,
)
from s90_lanes.argument.readings import Reading, _OUTAGE, _located_subject, assignments, local_readings
from s90_lanes.argument.spans import (
    CLASSIFIER, Dialogue, EXIST, Frame, INTRANSITIVE, MARK, PLACE, PLACE_HEAD, PUNCT, THIRD,
    _predicate_span, _proposal_score, animate,
)
from s90_lanes.crossturn.api import CANCEL_CUES, _is_correction, resolve
from s90_lanes.predicate import competition, fusion
from s90_lanes.ranking import coefficients, probability

from .alignment import AlignedSources, _ATTENDABLE
from .antecedents import ComposedSources, Inherited, Sources
from .api import _dialogue_policy, _entity_kind, _factuality, _revision_index, _speech_edits
from .aspect import _DEFER
from .scope import _REPORT


class Head(NamedTuple):
    frame: Frame
    candidate: dict
    reading: Reading
    ambiguous: bool


def _factor(item):
    """Likelihood ratio for a licensed dependent versus an incidental span."""
    if isinstance(item, Inherited):
        if item.cue == "condition-question":
            return 4 * (1 + item.prior)
        marked = item.cue == "property" or item.cue == "measured-answer" and item.role == "theme"
        return (1 + item.prior) * (2 if marked else 1)
    if item.surface in THIRD:
        return 1.
    if item.frame == "prohibition":
        return 8.
    if item.frame == "object" and MARK.search(item.surface):
        return .5
    if item.frame == "complement":
        return 1.
    if item.frame in ("preposition", "postposition", "method", "dative", "passive", "nominal-head",
                      "deferred", "affected"):
        return 4.
    if item.role in ("actor", "experiencer", "theme") and animate(item.surface):
        return 4.
    return 2. if item.prior > .5 else 1.


def _marginal(frame, readings, prior, feedback, alignment=None):
    # Normalising by the partition *without* support prevents a head with
    # many weak readings from winning just because its pool is larger.
    # Score only surviving edges. Readings hold the proposals for this
    # whole call, so an identity lookup also handles replaced source links
    # without repeatedly hashing the full antecedent and surface.
    factors = {}
    existential = feedback and EXIST.fullmatch(frame.word)
    descriptive = feedback and len(frame.word) == 3 and frame.word[1] == frame.word[2]
    weighted = []
    total = 0.
    for reading in readings:
        weight = exp(reading.score)
        total += weight
        if feedback:
            if alignment and reading is alignment.reading:
                weight *= alignment.support()
            # Collect co-occurrences on the same pass as edge support.
            # Only arguments in this reading can license one another.
            actor = affected = theme = endpoint = False
            for item in reading.arguments:
                key = id(item)
                factor = factors.get(key)
                if factor is None:
                    factors[key] = factor = _factor(item)
                weight *= factor
                role = item.role
                if role == "theme":
                    theme = True
                    affected = item.frame == "affected"
                elif role == "actor":
                    actor = True
                elif (role == "location" and existential or role == "result" and item.cue
                      or role == "time" and item.frame == "postposition" and item.cue in ("在", "到")):
                    endpoint = True
            if affected and actor:
                weight *= 4
            # A rescheduled object licenses a temporal endpoint in the
            # same way as a changed object licenses its result. A free
            # time adjunct supplies no such evidence.
            if theme and endpoint:
                weight *= 4
            if descriptive and theme and len(reading.arguments) == 1:
                weight *= 4
        weighted.append((weight, reading))
    weight_of = itemgetter(0)
    weighted.sort(key=weight_of, reverse=True)
    mass = sum(map(weight_of, weighted))
    likelihood = mass / total
    if feedback and frame.word not in KINDS and not fusion._POSSIBLE.fullmatch(frame.word):
        # Encoding an open head between two case markers consumes possible
        # argument material. Lexical and productive compounds have a known cut.
        if (any(a.frame == "preposition" for a in frame.options.values())
                and not any(a.frame == "affected" for a in frame.options.values())):
            likelihood /= 2 ** (len(frame.word) - 1)
    odds = prior * likelihood
    confidence = odds / (odds + 1 - prior)
    return confidence, [(w / mass, r) for w, r in weighted]


def _analyse(frame, seed, boundary, origin, feedback, bounds, sources, compose):
    readings = local_readings(frame, bounds, compose=compose)
    alignment = sources.align(frame, readings[0]) if isinstance(sources, AlignedSources) else None
    if alignment:
        conflict = alignment.ambiguous
        readings = alignment.alternatives(readings)
    else:
        local_count = len(readings)
        conflict = sources is not None and sources.expand(frame, readings)
        if conflict and isinstance(sources, AlignedSources) and len(readings) == local_count + 2:
            alignment = sources._placement(frame, readings)
            conflict = alignment is None
    prior = (seed["score"] + boundary) / 2
    support = alignment if alignment and sources.feedback else None
    confidence, ranked = _marginal(frame, readings, prior, feedback, support)
    predicate = list(frame.predicate)
    candidate = dict(predicate=predicate, confidence=seed["score"], kind=seed["kind"],
                     evidence=seed["evidence"], boundary_confidence=boundary,
                     joint_confidence=confidence, status="candidate", provenance=origin,
                     readings=[dict(confidence=p, roles={a.role: list(a.span) for a in r.arguments})
                               for p, r in ranked[:3]], ambiguous_source=conflict)
    best, reading = ranked[0]
    if alignment:
        candidate["alignment"] = dict(relation=alignment.relation,
                                      anchors=[{"provenance": origin, **a} for a in alignment.anchors],
                                      roles={a.role: list(a.span) for a in alignment.reading.arguments},
                                      feedback=sources.feedback, selected=False)
    if conflict:
        reading = next(r for _, r in ranked if not any(isinstance(a, Inherited) for a in r.arguments))
    return Head(frame, candidate, reading, conflict or best <= .5)


def _argument(a, origin):
    cues = ["frame:" + a.frame]
    if a.cue:
        cues.append("cue:" + a.cue)
    item = dict(span=list(a.span), role=a.role, confidence=a.prior, evidence=cues,
                provenance=origin)
    if isinstance(a, Inherited):
        source = dict(predicate=list(a.source), span=list(a.source_span),
                      confidence=a.source_confidence, provenance=origin)
        if a.source_role is None:
            source["kind"] = "event"
        else:
            source.update(role=a.source_role, argument_prior=a.source_prior)
        item["antecedent"] = source
    return item


def _event(turns, head, index, origin, governor=None):
    predicate = head.candidate["predicate"]
    fact = _factuality(turns, predicate, {"events": []})
    if fact["reason"] == "adverbial_context":
        return None
    arguments = [_argument(a, origin) for a in head.reading.arguments]
    aligned = head.candidate.get("alignment")
    if aligned and not head.candidate["ambiguous_source"]:
        aligned["selected"] = aligned["roles"] == {a["role"]: a["span"] for a in arguments}
    _dialogue_policy(turns, predicate, arguments, fact, None)
    if fact["factuality"] == "asserted" and any(a.frame == "vocative" for a in head.reading.arguments):
        fact.update(factuality="not_asserted", memory_eligible=False, reason="directive")
    if fact["factuality"] == "asserted" and any(a.cue == "reschedule" for a in head.reading.arguments):
        fact.update(factuality="possible", memory_eligible=False, unresolved=True, reason="prospective")
    if fact["scope"]["quoted"] and fact["scope"]["negated"] and fact["source_span"] is not None:
        reporter = next((a for a in head.reading.arguments if a.cue == "reporter"), None)
        if reporter:
            fact["scope"]["evidence"]["reporter_mention"] = [fact["source_span"]]
            fact["source_span"] = list(reporter.span)
    if governor and governor["negated"] and fact["factuality"] == "asserted":
        # Denying a path does not establish that its purpose took place.
        # Keep the dependent's own polarity and cite the scope governor.
        fact.update(memory_eligible=False, unresolved=True, factuality="not_asserted",
                    reason="negated_path")
        fact["scope"]["evidence"]["governor"] = [governor["predicate"]]
    unresolved = (head.ambiguous or fact["unresolved"] or not arguments
                  or any(a.frame in ("affected", "history-topic") for a in head.reading.arguments)
                  or any(a.surface in THIRD or isinstance(a, Inherited) for a in head.reading.arguments))
    status = "unknown" if unresolved else fact["factuality"]
    for argument in arguments:
        argument["status"] = status
    scope = fact["scope"]
    event = dict(id=f"evidence:e{index}", predicate=predicate, lemma=head.frame.word,
                 kind=head.candidate["kind"], status=status, arguments=arguments,
                 confidence=head.candidate["joint_confidence"], provenance=origin,
                 memory_eligible=fact["memory_eligible"] and not unresolved,
                 unresolved=unresolved, source=fact["source"], factuality=fact["factuality"],
                 negated=scope["negated"], quoted=scope["quoted"], hypothetical=scope["hypothetical"],
                 attribution=dict(cues=fact["cues"], evidence=scope["evidence"], reason=fact["reason"]))
    if fact["source_span"] is not None:
        event["source_span"] = fact["source_span"]
    return event


def _revisions(turns, events):
    """Use verified speaker-owned edits, never the tracker's role predictions."""
    edits = _speech_edits(turns)
    if not edits and not any(_is_correction(t["text"]) or any(c in t["text"] for c in CANCEL_CUES)
                             for t in turns):
        return
    revisions = _revision_index(turns, resolve(turns, events), edits)
    for event in events:
        predicate = event["predicate"]
        edit = edits.get(predicate[0])
        if edit and edit.covers(predicate):
            event["memory_eligible"] = False
        revision = revisions.get(tuple(predicate))
        if not revision:
            continue
        target = revision.get("target")
        if target and not any(a["role"] in ("theme", "location") and a["span"] == target["original"]
                              for a in event["arguments"]):
            continue
        event.update(memory_eligible=False, revision_provenance=revision)
        if revision["confirmed"]:
            event["retracted" if revision["type"] == "correction" else "cancelled"] = True
            event.update(status="not_asserted", factuality="not_asserted")
            for argument in event["arguments"]:
                argument["status"] = event["status"]


_COORD = re.compile("然后|接着|并且|而且|随后|又|再")


def _clauses(dialogue, pool, compose=False):
    weights = coefficients("competition")
    scored = zip(pool, competition.vectors(dialogue.turns, pool), strict=True)
    for turn, group in groupby(scored, lambda pair: pair[0]["span"][0]):
        text = dialogue.texts[turn]
        active = dialogue.by_turn[turn]
        cuts = [m.span() for m in PUNCT.finditer(text)]
        modifiers = [m.span() for m in _DEFER.finditer(text)]
        # With a proposed complement, a partial speech cue cannot open a
        # separate reading, e.g. 回 + 答没有 instead of 回答 + 没有.
        reports = []
        if compose:
            group = list(group)
            starts = {dialogue.predicates[tuple(c["span"])][0] for c, _ in group}
            reports = [m.span() for m in _REPORT.finditer(text) if m.end() in starts]
        if len(active) > 1:
            for match in _COORD.finditer(text):
                if any(end == match.start() for _, end in modifiers):
                    continue
                if (compose and match[0] == "又" and any(
                        start == match.end() and KINDS.get(text[start:end]) == "condition"
                        for start, end in active)):
                    # A proposal inside the subject NP is not a conjunct.
                    left = max((end for _, end in cuts if end <= match.start()), default=0)
                    if _located_subject(text, left, match.start()):
                        continue
                if (any(end <= match.start() for _, end in active)
                        and any(start == match.end() for start, _ in active)):
                    cuts.append(match.span())
        clauses = {}
        for seed, features in group:
            frame = Frame(dialogue, tuple(seed["span"]))
            left = max((end for _, end in cuts if end <= frame.start), default=0)
            right = min((start for start, _ in cuts if start >= frame.end), default=len(text))
            # Keep proposals inside modifiers or across conjunctions visible,
            # but never use them as boundaries for the surrounding frame.
            modifier = any(lo <= frame.start < frame.end <= hi < right for lo, hi in modifiers)
            crossing = any(left <= start < right for start, _ in cuts)
            split_cue = any(lo < frame.start < hi or lo < frame.end < hi for lo, hi in reports)
            key = (left, right), not (modifier or crossing or split_cue)
            clauses.setdefault(key, []).append((frame, seed, probability(weights, features)))
        for (bounds, eligible), members in clauses.items():
            yield bounds, members, eligible


def _support(head, part, field):
    candidate = head.candidate
    candidate[field] = part.candidate["predicate"]
    unsupported = (1 - candidate["joint_confidence"]) * (1 - part.candidate["joint_confidence"])
    candidate["joint_confidence"] = 1 - unsupported


def _activity(word):
    return len(word) > 1 and (
        KINDS.get(word) == "motion" or word == "打车"
        or bool(INTRANSITIVE.fullmatch(word) or _ATTENDABLE.fullmatch(word))
        or len(word) == 2 and word[0] == word[1] and KINDS.get(word[0]) == "action")


def _purpose(motion, action, stems):
    """A bare 来/去 can introduce a VP occupying the entire destination cut."""
    if (motion.frame.word not in ("来", "去") or action.frame.kind != "action"
            or motion.candidate["joint_confidence"] <= .5
            or motion.candidate["ambiguous_source"] or action.candidate["ambiguous_source"]):
        return False
    before = {a.role: a for a in motion.reading.arguments}
    after = {a.role: a for a in action.reading.arguments}
    target = before.pop("location", None)
    if (not target or target.frame != "destination" or target.span[1] != action.frame.predicate[1]
            or "actor" not in before or before.keys() - {"actor", "time"}
            or any(isinstance(a, Inherited) for a in (*before.values(), *after.values()))):
        return False
    patient = after.pop("theme", None)
    if {k: a.span for k, a in before.items()} != {k: a.span for k, a in after.items()}:
        return False
    word = target.surface
    if target.span == action.frame.predicate:
        return patient is None and _activity(word)
    # For a transitive reading require both a known verb and an adjacent
    # object, without splitting a known activity or a relative clause.
    if (not patient or patient.frame != "object" or "的" in word or _activity(word)
            or word in KINDS or KINDS.get(action.frame.word) != "action"
            or patient.span[1:] != (action.frame.predicate[2], target.span[2])):
        return False
    # A singleton patient cannot confirm a boundary when its own onset
    # has stronger evidence for being the verb (e.g. 开封).
    rival = stems.get(action.frame.end) if len(patient.surface) == 1 else None
    return rival is None or rival.candidate["boundary_confidence"] < action.candidate["boundary_confidence"]


def _instrument_cut(head, stems):
    """A verbal measure can disambiguate a verb inside a tool name."""
    frame = head.frame
    if (len(frame.word) != 1 or not frame.text.startswith("一下", frame.end)
            or head.candidate["ambiguous_source"]):
        return None
    tool = next((a for a in head.reading.arguments
                 if a.role == "instrument" and a.frame == "preposition" and a.cue in ("用", "拿")
                 and a.span[2] == frame.predicate[1] and len(a.surface) >= 2), None)
    if tool is None:
        return None
    # Either the marker or the tool's last character was read as the
    # verb. Only reuse that analysis if its object swallowed V + 一下.
    rivals = (stems.get(frame.start - len(tool.surface) - 1), stems.get(frame.start - 1))
    cuts = (r for r in rivals if r and not r.candidate["ambiguous_source"]
            and any(a.frame == "object" and a.span[1] <= frame.predicate[1]
                    and a.span[2] >= frame.predicate[2] + 2 for a in r.reading.arguments))
    return max(cuts, key=lambda h: h.candidate["joint_confidence"], default=None)


def _compose_modifiers(heads):
    """Combine nested heads only when their argument boundaries explain the split."""
    stems = {h.frame.start: h for h in heads if len(h.frame.word) == 1}
    for head in heads:
        frame = head.frame
        motion = stems.get(frame.start - 1)
        if motion and _purpose(motion, head, stems):
            _support(head, motion, "purpose_marker")
            continue
        nested = _instrument_cut(head, stems)
        if nested:
            _support(head, nested, "instrument_cut")
            continue
        if any(a.cue == "condition-question" for a in head.reading.arguments):
            marker = stems.get(frame.end)
            if marker and marker.frame.word == "点" and not marker.reading.arguments:
                # An aspect boundary following a degree marker belongs to
                # the whole predicate phrase in this reading.
                _support(head, marker, "degree_marker")
            continue
        stem = stems.get(frame.start)
        if not stem:
            continue
        if (len(frame.word) == 3 and frame.word[1] == frame.word[2]
                and frame.text.startswith("的", frame.end)):
            # In XYY的 the split reading can mistake YY的 for an object or result.
            themes = {a.span for a in head.reading.arguments if a.role == "theme"}
            if (not any(a.span in themes for a in stem.reading.arguments)
                    or not any(a.span[1] == stem.frame.predicate[2] and a.surface == frame.word[1:] + "的"
                               for a in stem.reading.arguments)):
                continue
        elif _OUTAGE.fullmatch(frame.word):
            # A time or place can frame a service interruption. The split
            # must consume exactly the final character as its entire object.
            args = head.reading.arguments
            suffix = (frame.turn, stem.frame.predicate[2], frame.predicate[2])
            split = stem.reading.arguments
            if (not args or any(a.role not in ("time", "location") or isinstance(a, Inherited) for a in args)
                    or not any(a.frame == "object" and a.span == suffix for a in split)
                    or {a.span for a in args} != {a.span for a in split if a.span != suffix}):
                continue
        elif len(frame.word) == 2 and any(a.cue == "state-change" for a in head.reading.arguments):
            # In V+result the two singletons consume each other as arguments.
            # A focused prior patient licenses the compound without either NP.
            result = stems.get(frame.start + 1)
            if (not result or not any(a.span == result.frame.predicate for a in stem.reading.arguments)
                    or not any(a.span == stem.frame.predicate for a in result.reading.arguments)):
                continue
            stem = result
        else:
            continue
        _support(head, stem, "stem_predicate")


def _serial(heads, best):
    """Test both cuts before committing to any singleton, including a nested head."""
    winner = None
    score = best.candidate["joint_confidence"]
    active = [h for h in heads if h.candidate["joint_confidence"] > .5
              and not h.candidate["ambiguous_source"]
              and not any(a.frame == "history-topic" or isinstance(a, Inherited) and a.role != "recipient"
                          for a in h.reading.arguments)]
    for right in active:
        args = right.reading.arguments
        start = right.frame.predicate[1]
        # A second case phrase can open the action before its lexical head.
        # Use its surface marker even if the recipient has been resolved.
        if any(a.role == "recipient" for a in args):
            start = next((a.span[1] - 1 for a in right.frame.options.values()
                          if a.role == "recipient" and a.cue == "给" and a.frame == "preposition"
                          and a.span[2] == start), start)
        link = next((a for a in args if a.frame == "preposition" and a.role in ("location", "instrument")
                     and a.span[2] == start), None)
        if not link or not (any(a.role == "theme" for a in args) or right.frame.word in KINDS):
            continue
        actors = {a.span for a in args if a.role == "actor"}
        for left in active:
            first = left.frame
            if (first.word != link.cue or first.end > right.frame.start
                    or actors != {a.span for a in left.reading.arguments if a.role == "actor"}):
                continue
            if link.role == "location":
                if first.kind != "motion" or first.predicate[2] != link.span[1]:
                    continue
                if not PLACE.search(link.surface) and (len(link.surface) == 1 or PLACE_HEAD.search(link.surface)
                                                       or EXIST.fullmatch(right.frame.word)):
                    continue
            elif link.span != first.predicate or not actors:
                continue
            # Compare the two endpoints conditioned on agreement. A position
            # inside a location cannot be used as a second independent witness.
            p, q = (h.candidate["joint_confidence"] for h in (left, right))
            paired = p * q / (p * q + (1 - p) * (1 - q))
            if paired > score:
                score, winner = paired, (left, right, link)
    if not winner:
        return [best]
    left, right, link = winner
    first = left.frame
    prefix = [a for a in first.options.values() if a.span[0] == first.turn and a.span[2] <= first.predicate[1]]
    if link.role == "location":
        # Bind the whole place, even when the destination parser only knew
        # a subspan. Preserve the original alternative in the candidate pool.
        place = first.options.setdefault((link.role, link.span),
                                         replace(link, predicate=first.predicate, frame="shared-place"))
        prefix = [a for a in prefix if a.role != "location"] + [place]
    if link.role == "instrument" or link.span[2] != right.frame.predicate[1]:
        # A predicate used as a means, or a destination followed by a new
        # case phrase, belongs to the left frame only. Keep the right source.
        remaining = (a for a in right.reading.arguments if a != link)
        right = right._replace(reading=assignments(remaining)[0])
    left = left._replace(reading=assignments(prefix)[0])
    for head, other in ((left, right), (right, left)):
        head.candidate["serial"] = dict(predicate=list(other.frame.predicate), confidence=score,
                                        bridge=list(link.span), role=link.role,
                                        roles={a.role: list(a.span) for a in head.reading.arguments})
    return [left, right]


def _affected_boundary(heads):
    """Enforce an established 给 + patient + compound cut before selection."""
    cuts = []
    for head in heads:
        if head.ambiguous or head.candidate["joint_confidence"] <= .5:
            continue
        patient = next((a for a in head.reading.arguments if a.frame == "affected"), None)
        if not patient or len(patient.surface) < 2 or CLASSIFIER.search(patient.surface):
            continue
        # The affected reading already requires a non-person and a final
        # aspect marker. Require a known action or a productive treatment
        # stem too: two arbitrary characters could be the gift itself.
        word = head.frame.word
        if KINDS.get(word) == "action" or word[0] in "加补充除换清洗擦喷涂刷贴浇打":
            cuts.append((head, patient))
    if len(cuts) != 1:
        return heads

    action, patient = cuts[0]
    turn, edge, end = action.frame.predicate
    valid = []
    for head in heads:
        # A competing NP can swallow the stem (车胎打 + 气), or a
        # dative reading of the same patient can detach the object
        # (车胎 + 打 + 气). Keep both probes and their original scores.
        args = head.reading.arguments
        crossing = next((a for a in args if a.role in ("recipient", "theme")
                         and a.span[0] == turn and patient.span[1] <= a.span[1] < edge < a.span[2]), None)
        if (head.frame.start == action.frame.start and head.frame.end < action.frame.end
                and any(a.role == "recipient" and a.span == patient.span for a in args)):
            suffix = (turn, head.frame.predicate[2], end)
            crossing = next((a for a in args if a.role == "theme" and a.span == suffix), None)
        if crossing:
            head.candidate["argument_boundary"] = dict(
                predicate=list(action.frame.predicate), role=crossing.role, span=list(crossing.span))
        else:
            valid.append(head)
    return valid


def _complement_boundary(heads):
    """Keep proposals inside a confirmed constituent available only as probes."""
    cuts = {}
    methods = {}
    for head in heads:
        if head.ambiguous:
            continue
        args = head.reading.arguments
        method = next((a for a in args if a.frame == "method"), None)
        if (method and head.candidate["joint_confidence"] > .5
                and any(a.role == "theme" and not isinstance(a, Inherited) for a in args)):
            # Include the case marker: 通过 itself can be a verb in other
            # frames. The closed set of method cues contains only BMP text.
            turn, start, end = method.span
            methods.setdefault((turn, start - len(method.cue), end), head)
        patient = next((a for a in args if a.role == "theme" and a.cue in ("把", "将")
                        and a.span[2] == head.frame.predicate[1]), None)
        value = next((a for a in args if a.frame == "postposition"
                      and a.role in ("result", "location", "time")), None)
        if not patient or not value:
            continue
        key = patient.span, value.span, value.role, value.cue
        cuts.setdefault(key, {})[head.frame.word] = head

    confirmed = []
    for (patient, value, _, cue), group in cuts.items():
        for word, stem in group.items():
            compound = group.get(word + cue)
            if compound and max(h.candidate["joint_confidence"] for h in (stem, compound)) > .5:
                confirmed.append((patient, value, stem))
    protected = methods.copy() if len(methods) == 1 else {}
    if len(confirmed) == 1:
        # V + marker and V-marker agree on the two endpoints of 把/将.
        patient, value, stem = confirmed[0]
        protected[patient] = protected[value] = stem
    if not protected:
        return heads

    valid, conflicts = [], []
    for head in heads:
        _, left, right = head.frame.predicate
        conflict = next((span for span in protected if left < span[2] and span[1] < right), None)
        if conflict:
            conflicts.append((head, conflict))
        else:
            valid.append(head)
    if not any(h.candidate["joint_confidence"] > .5 for h in valid):
        return heads
    for head, span in conflicts:
        head.candidate["complement_boundary"] = dict(
            predicate=list(protected[span].frame.predicate), span=list(span))
    return valid


def _select(heads, feedback, compose=False):
    if compose and len(heads) > 1:
        heads = _affected_boundary(heads)
        heads = _complement_boundary(heads)
    best = max(heads, key=lambda h: h.candidate["joint_confidence"])
    if best.candidate["joint_confidence"] <= .5:
        return []
    if compose and len(heads) > 1:
        return _serial(heads, best)
    if feedback:
        # A destination can simultaneously close a motion frame and license
        # the location of the following action. Both must cite the same span.
        for other in heads:
            if other is best or other.candidate["joint_confidence"] <= .5:
                continue
            first, second = sorted((best, other), key=lambda h: h.frame.start)
            if first.frame.kind != "motion" or first.frame.end > second.frame.start:
                continue
            destinations = {a.span for a in first.reading.arguments if a.role == "location"}
            if any(a.role == "location" and a.cue == first.frame.word and a.span in destinations
                   for a in second.reading.arguments):
                return [first, second]
    return [best]


def _predicate_pool(turns, proposals):
    if proposals is None:
        # Budget per turn. A future turn cannot evict an earlier proposal.
        pool = []
        for turn, item in enumerate(turns):
            for seed in fusion.fuse([item], []):
                seed["span"][0] = turn
                pool.append(seed)
        return pool

    if not isinstance(proposals, list):
        raise ContractError("predicate candidates must be a list")
    by_span = {}
    for item in proposals:
        span = _predicate_span(item, turns)
        key = tuple(span)
        if key in by_span:
            raise ContractError(f"duplicate predicate candidate at {span}")
        score = _proposal_score(item)
        kind = item.get("kind", "explicit")
        evidence = item.get("evidence", [])
        if type(score) not in (int, float) or not 0 <= score <= 1:
            raise ContractError(f"invalid predicate score at {span}")
        if not isinstance(kind, str) or not kind.strip():
            raise ContractError(f"invalid predicate kind at {span}")
        if not isinstance(evidence, list) or not all(isinstance(cue, str) for cue in evidence):
            raise ContractError(f"invalid predicate evidence at {span}")
        try:
            kind.encode("utf-8")
            for cue in evidence:
                cue.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ContractError(f"invalid predicate metadata Unicode at {span}") from exc
        by_span[key] = dict(span=span, score=float(score), kind=kind, evidence=list(evidence))
    # Upstream may return score order. Advance history only in source order.
    return [by_span[key] for key in sorted(by_span)]


def _decode(turns, *, feedback, context=False, compose=False, alignment_feedback=None, proposals=None):
    turns = validate_turns(turns)
    route = "joint-evidence" if context else "joint-evidence-local" if feedback else "joint-evidence-prior"
    if compose:
        route = "joint-evidence-composed" if context else "joint-evidence-composed-local"
    if alignment_feedback is not None:
        route = "joint-evidence-aligned" if alignment_feedback else "joint-evidence-alignment-pool"
        sources = AlignedSources(turns, feedback=alignment_feedback)
        version = "v5"
    else:
        sources = (ComposedSources(turns) if compose else Sources(turns)) if context else None
        version = "v5" if compose else "v1"
    origin = provenance(route, commit="joint-evidence-" + version,
                        artifact="s90_lanes/joint/evidence.py")
    pool = _predicate_pool(turns, proposals)
    dialogue = Dialogue(turns, pool)
    events, triples, candidates, arguments, entities = [], [], [], [], {}
    for bounds, members, eligible in _clauses(dialogue, pool, compose):
        if sources is not None:
            sources.advance(members[0][0].turn)
        heads = []
        for frame, seed, boundary in members:
            head = _analyse(frame, seed, boundary, origin, feedback, bounds,
                            sources if eligible else None, compose)
            heads.append(head)
            candidates.append(head.candidate)
        if compose and eligible and len(heads) > 1:
            _compose_modifiers(heads)
        selected = _select(heads, feedback, compose) if eligible else []
        for frame, seed, _ in members:
            arguments.extend(dict(_argument(a, origin), predicate=seed["span"], status="candidate")
                             for a in frame.options.values())
        governor = None
        for head in selected:
            event = _event(turns, head, len(events), origin, governor)
            if event is None:
                continue
            if "serial" in head.candidate:
                governor = event
            events.append(event)
            if sources is not None:
                sources.remember(head, event)
    _revisions(turns, events)
    raw = [t["text"].encode("utf-16-le") for t in turns]
    for event in events:
        for argument in event["arguments"]:
            triples.append(dict(argument, predicate=event["predicate"]))
            span = tuple(argument["span"])
            if span not in entities:
                t, lo, hi = span
                entities[span] = dict(argument, id=f"evidence:m{len(entities)}",
                                      text=raw[t][2*lo:2*hi].decode("utf-16-le"),
                                      kind=_entity_kind(argument["role"]))
    result = dict(schema=SCHEMA, events=events, candidates=candidates,
                  argument_candidates=arguments, triples=triples, entities=list(entities.values()),
                  diagnostics=dict(route=route, feedback=feedback), provenance=origin)
    if proposals is not None:
        result["diagnostics"]["predicate_source"] = "supplied"
    return validate_result(result, turns)


def decode_prior(turns):
    """Ablation retaining the same proposals and removing role feedback."""
    return _decode(turns, feedback=False)


def decode_local(turns):
    return _decode(turns, feedback=True)


def decode(turns):
    """Allow an earlier explicit frame to jointly explain missing roles."""
    return _decode(turns, feedback=True, context=True)


def decode_composed_local(turns):
    """Matched ablation using only the current clause and its neighbours."""
    return _decode(turns, feedback=True, compose=True)


def decode_composed(turns):
    """Opt-in predictor with role-conditioned constituent boundaries."""
    return _decode(turns, feedback=True, context=True, compose=True)


def decode_aligned(turns, *, candidates=None):
    """Jointly bind replies to a frame, a nominal topic or an earlier activity.

    Each candidate's alignment records the source spans and competing roles.
    A mention anchor has no predicate. An event anchor cites the original
    activity and the intervening question, without a source role. Use
    decode_alignment_pool to remove feedback and decode_composed to remove
    the response alignments while retaining local constituent analysis.
    The optional predicate pool follows the joint.bind_roles contract.
    """
    return _decode(turns, feedback=True, context=True, compose=True,
                   alignment_feedback=True, proposals=candidates)


def decode_alignment_pool(turns):
    """Offer the same readings without using the source odds in the decision."""
    return _decode(turns, feedback=True, context=True, compose=True, alignment_feedback=False)
