"""Opt-in factuality projection over one unchanged decoded event lattice.

The stance belongs to the speaker of the target turn. Polarity belongs to the
embedded action. A source chain records whose words were introduced, without
granting any authority to store a claim or changing the decoder's role choices.
"""
from collections import defaultdict
import re

from s90_integrated.decoder import RouteUnavailable, decode_dialogue
from s90_integrated.schema import ContractError, provenance, utf16_length, utf16_offsets, validate_result, validate_turns
from s90_lanes.argument import voice
from s90_lanes.argument.spans import DECORATION, MODAL, PERSON, TIME
from s90_lanes.crossturn import credits
from s90_lanes.crossturn.controls import HORIZON
from s90_lanes.joint import aspect, modality, scope
from s90_lanes.joint.api import _factuality
from . import attribution38, discourse90, report_scope

_ORIGIN = provenance("proposition", commit="proposition-v1", artifact="external_b", mode="shadow")
_CREDIT = re.compile(rf"\s*[，,]?\s*(?P<name>{PERSON.pattern})(?P<verb>说道?|写道|回答)"
                     r"(?=$|[。！!，,；;\s])")
_PLANS = {"prospective", "intention", "offer", "proposal"}
_HELP = re.compile(r"(?P<agent>[\u3400-\u9fff·]{1,6})(?:帮|替)(?P<recipient>[我你])$")
_DAY_REPORT = re.compile(rf"(?:{PERSON.pattern})(?:没有|没|可能|也许|打算|刚才|刚)?说$")


def _reported_turns(turns):
    """Scope whole-message controls, including deliveries with no B predicate.

    Partial quotes leave live clauses in the delivery. Those are handled by
    the individual predicate and speech-edit scopes.
    """
    reported = set()
    forward = report_scope.Forward()
    for t, row in enumerate(turns):
        adjacent = t > 0 and turns[t - 1]["speaker"] == row["speaker"]
        if not adjacent or (forward.closing and t - forward.quote_origin[0] >= HORIZON):
            forward = report_scope.Forward()
        text = row["text"]
        offsets = utf16_offsets(text)
        edge = forward.advance(t, text, offsets, adjacent=adjacent)
        if edge:
            if edge["content"][2] == offsets[-1] and credits._forward(turns, edge):
                reported.add(t)
            continue
        caption = credits._credit(t, text, offsets)
        if caption and not caption[1] and adjacent:
            previous = turns[t - 1]["text"]
            cues = attribution38._cues(previous, True, True, True)
            start, _, _ = report_scope._tail(previous, cues)
            if start is not None and not previous[:start].strip():
                reported.add(t - 1)
        if not forward.closing and text.rstrip().endswith(("：", ":")):
            cues = discourse90.refine(text, list(attribution38._cues(text, True, True, True)))
            last = next((c for c in reversed(cues) if c.kind != "blank"), None)
            if last and last.kind == "head":
                forward.heading = [t, offsets[last.start], offsets[last.end]]
    return reported


def _source(turns, kind, cue, span):
    report = scope.proposition_scope(turns, cue)
    _, uncertainty = modality.trace(turns, cue, "local")
    plan = []
    if scope._REPORT.fullmatch(voice.surface(turns, cue)):
        probe = dict(scope=report, cues={"question": False, "imperative": False}, factuality="unknown")
        aspect.apply_aspect(turns, cue, probe)
        if probe["cues"].get("aspect") in _PLANS:
            plan = report["evidence"]["aspect"]
            if span and span[1] < plan[0][1] < span[2]:
                span = [span[0], span[1], plan[0][1]]
    return dict(kind=kind, cue=cue, span=span,
                polarity="negative" if report["negated"] else "positive",
                negation=report["evidence"]["negated"], condition=report["evidence"]["hypothetical"],
                uncertainty=uncertainty, plan=plan)


def _enclosure(turns, predicate):
    """Recover an opening beyond the joint operator window or across a pause."""
    t, start, end = predicate
    text = turns[t]["text"]
    if not scope._MARK.search(text):
        return []
    offsets = utf16_offsets(text)
    spans, _ = scope._quote_scope(text, offsets.index(start), offsets.index(end))
    if spans:
        return [[t, offsets[a], offsets[b]] for a, b in sorted(set(spans))]
    for c in attribution38._cues(text, True, True, True):
        if (c.kind != "quote" or text[c.start] not in scope._PAIRS
                or not offsets[c.start + 1] <= start < end <= offsets[c.end]):
            continue
        head = scope._report_before(text, c.start)
        spans = [head.span()] if head else []
        spans.append((c.start, c.start + 1))
        return [[t, offsets[a], offsets[b]] for a, b in spans]
    return []


def _day_report(turns, predicate, local):
    """Split 说 + 明天 only when the prospective cue begins a complement."""
    if local["cues"].get("aspect") != "prospective":
        return []
    day = local["scope"]["evidence"]["aspect"][0]
    if not voice.surface(turns, day).startswith("明"):
        return []
    t, start, _ = predicate
    prefix = voice.surface(turns, (t, 0, day[1]))
    head = aspect._BOUNDARY.split(prefix)[-1]
    if not _DAY_REPORT.fullmatch(DECORATION.sub("", head)):
        return []
    # A lexical continuation of 说明 or a separate clause is insufficient.
    rest = voice.surface(turns, (t, day[2], start))
    person = PERSON.match(rest)
    if person:
        rest = rest[person.end():]
    if rest and not MODAL.fullmatch(rest):
        return []
    return [[t, day[1] - 1, day[1]]]


def _local_sources(turns, predicate, evidence):
    """Bind each enclosing quote to its own head, or a closed trailing credit."""
    t, start, end = predicate
    frames = []
    closings = [s for s in evidence if s[1] >= end]
    for cue in evidence:
        if cue[2] > start:
            continue
        word = voice.surface(turns, cue)
        if word not in scope._PAIRS:
            kind = "record" if scope._RECORD.fullmatch(word) else "indirect"
            frames.append(_source(turns, kind, cue, voice.reporter(turns, cue)))
            continue
        tail = {"record": scope._RECORD_TAIL, "indirect": scope._REPORT_TAIL}
        if (frames and frames[-1]["kind"] in tail and tail[frames[-1]["kind"]].fullmatch(
                voice.surface(turns, (t, frames[-1]["cue"][2], cue[1])))):
            frame = frames[-1]
            frame["kind"] = "direct"
        else:
            frame = _source(turns, "direct", cue, None)
            frames.append(frame)
        frame["opening"] = cue
        if closings and voice.surface(turns, closings[-1]) == scope._PAIRS[word]:
            closing = closings.pop()
            if frame["span"] is None and frame["cue"] == cue:
                text, _, right = scope._context(turns, closing)
                credit = _CREDIT.match(text, right)
                if credit:
                    def span(group):
                        a, b = credit.span(group)
                        return [t, closing[2] + utf16_length(text[right:a]),
                                closing[2] + utf16_length(text[right:b])]
                    frame = frames[-1] = _source(turns, "direct", span("verb"), span("name"))
                    frame["opening"] = cue
            frame["closing"] = closing
    return frames


def _sources(turns, predicate, evidence, links):
    """A prior delivery can fill an anonymous opening or enclose a new report."""
    outer = []
    alternatives = []
    for link in links:
        frame = _source(turns, link["kind"], link["cue"], link["span"])
        frame.update(link)
        (alternatives if link.get("pending") else outer).append(frame)
    if len(outer) > 1:
        alternatives.extend(outer)
        outer = []
    local = _local_sources(turns, predicate, evidence)
    if (outer and outer[0]["kind"] == "pending_report" and local
            and local[0].get("opening") == local[0]["cue"]
            and not voice.surface(turns, (predicate[0], 0, local[0]["cue"][1])).strip()):
        outer[0].update({k: local[0][k] for k in ("opening", "closing") if k in local[0]})
        local.pop(0)
    for frame in alternatives:
        frame["relation"] = voice.relation(turns, frame["span"])
    sources = outer + local
    parent = "unknown" if alternatives else "self"
    for frame in sources:
        frame["relation"] = voice.relation(turns, frame["span"], parent)
        if frame["kind"] != "indirect":
            parent = frame["relation"]
    return sources, alternatives


def _resumption(turns, event, local, subject):
    """Resolve a stale report flag only with an independent completed clause."""
    if (event["source"] != "reported" or local["factuality"] != "asserted"
            or subject["basis"] != "role" or subject["relation"] != "self"
            or local["cues"].get("aspect") != "perfective"):
        return False
    t, start, _ = subject["span"]
    prefix = voice.surface(turns, (t, 0, start))
    boundary = scope._last(scope._STOP, prefix, 0, len(prefix))
    left = boundary.end() if boundary else 0
    if (scope.inside_open_quote(prefix) or scope._REPORT.search(prefix, left)
            or scope._RECORD.search(prefix, left)
            or attribution38.report_ranges(turns[t]["text"])):
        return False
    if not boundary:
        boundary = scope._last(scope._PAUSE, prefix, 0, len(prefix))
    if not boundary or prefix[boundary.end():].strip():
        return False
    evidence = local["scope"]["evidence"]
    evidence["resumption"] = [[t, utf16_length(prefix[:boundary.start()]), start], subject["span"]]
    return True


def _clause_force(turns, event, local, subject, planned):
    """Disambiguate requests and questions from embedded completed actions."""
    cues = local["cues"]
    evidence = local["scope"]["evidence"]
    t, start, end = predicate = event["predicate"]
    text, a, b = scope._context(turns, predicate)
    boundary = scope._last(aspect._BOUNDARY, text, 0, a)
    prefix = DECORATION.sub("", text[boundary.end() if boundary else 0:a])
    tail = text[b:aspect._right_edge(text, b)]
    left = start - utf16_length(prefix)
    if planned:
        request = aspect._REQUEST.match(prefix)
        soft = aspect._SOFTENER.search(tail)
        if request and soft and not cues["question"]:
            evidence["directive"] = [[t, left, left + utf16_length(request[0])],
                                     [t, end + utf16_length(tail[:soft.start()]), end + utf16_length(tail)]]
            return "directive"
        return
    slots = {arg["role"]: arg["span"] for arg in event["arguments"] if arg["span"][0] == t}
    actor = slots.get("actor")
    if not actor or event["factuality"] != "unknown":
        return
    if cues["question"]:
        # In a bare "X V 的 Y 呢?" the question targets Y's whereabouts.
        # Require both selected constituents and the entire nominal boundary.
        theme = slots.get("theme")
        if (theme and actor == [t, left, start] and theme[1] == end + 1
                and tail == "的" + voice.surface(turns, theme) + "呢"):
            evidence["relative"] = [[t, end, end + 1], theme]
            return "completed"
        return
    if cues.get("aspect") != "perfective" or not tail.startswith("了"):
        return
    if actor == [t, left, start] and not TIME.fullmatch(prefix):
        # A selected nominal such as 快递 before an arrival is not the
        # imperative adverb 快. Do not override ordinary imperative clauses.
        if ((subject["span"] == actor and not cues["imperative"]) or
                (event["kind"] == "motion" and tail == "了" and len(prefix) >= 2
                 and (not cues["imperative"] or prefix == "快递"))):
            evidence["completed_subject"] = [actor]
            return "completed"
    helper = _HELP.fullmatch(prefix)
    if (helper and actor == [t, start - 1, start] and not cues["imperative"]
            and not re.search("请|让|谁|要|没|不|能|会|得|应该|可以|刚|又|也|在|想", helper["agent"])
            and not TIME.search(helper["agent"])):
        agent = [t, left, start - 2]
        subject.update(span=agent, relation=voice.relation(turns, agent), basis="clause")
        evidence.update(completed_subject=[agent], beneficiary=[actor])
        return "completed"


def _interpret(turns, event, local, readings, sources, alternatives):
    """Compose operator scope before projecting the coarser contract flags."""
    region, cues = local["scope"], local["cues"]
    evidence = region["evidence"]
    planned = cues.get("aspect") in _PLANS or bool(cues["plan"])
    negative = region["negated"]
    subject = voice.subject(turns, event, sources, ambiguous=bool(alternatives))
    if any(s["plan"] and s["plan"] == evidence.get("aspect") for s in sources):
        planned = False
        del evidence["aspect"]
    if (sources and event["kind"] in {"action", "motion"} and not planned
            and not (negative or readings or cues["question"] or region["hypothetical"] or cues.get("aspect"))):
        t, start, _ = event["predicate"]
        for arg in event["arguments"]:
            day = arg["span"]
            if (arg["role"] == "time" and day[0] == t and day[2] + 1 == start
                    and TIME.fullmatch(voice.surface(turns, day))
                    and voice.surface(turns, (t, day[2], start)) == "要"):
                evidence["schedule"] = [day, [t, day[2], start]]
                planned = True
                break
    # A denial of intent does not deny the action. Preserve both operators.
    if planned and evidence.get("aspect") and cues.get("aspect") == "intention":
        intent = evidence["aspect"][0]
        outer = scope.proposition_scope(turns, intent)["evidence"]["negated"]
        if outer:
            evidence["operator_negation"] = outer
            evidence["negated"] = [s for s in evidence["negated"] if s not in outer]
            negative = bool(len(evidence["negated"]) % 2)
    ambiguous = region.get("contrast") in ("qualified", "nested")
    force = None
    if not (sources or alternatives or ambiguous or region["hypothetical"] or negative or readings):
        force = _clause_force(turns, event, local, subject, planned)
    if region["hypothetical"]:
        mode, status, stance = "hypothetical", "not_asserted", "hypothetical"
    elif force == "completed":
        mode, status, stance = "actual", "asserted", "affirmed"
    elif ambiguous or cues["question"] or cues.get("aspect") == "adverbial":
        mode, status, stance = "unknown", "unknown", "unknown"
    elif force == "directive" or cues["imperative"] or cues.get("aspect") == "directive":
        mode, status, stance = "unknown", "not_asserted", "unknown"
    elif readings:
        kind = readings[0][0]
        mode = "hypothetical" if kind == "imagined" else "unknown"
        status, stance = modality._STATUS.get(kind, "possible"), "unknown"
    elif planned:
        cancelled = len(evidence.get("operator_negation", [])) % 2
        mode = "planned"
        status = "not_asserted" if cancelled or negative else "possible"
        stance = "unknown" if cancelled else "planned"
    elif negative:
        mode, status, stance = "actual", "not_asserted", "denied"
    elif (event["factuality"] == "asserted" or sources
          or (not alternatives and _resumption(turns, event, local, subject))):
        mode, status, stance = "actual", "asserted", "affirmed"
    else:
        mode, status, stance = "unknown", event["factuality"], "unknown"
    reported = bool(sources) or any(not a.get("pending") for a in alternatives)
    if sources:
        licensed = all(s["polarity"] == "positive" and not s["condition"] and not s["uncertainty"] and not s["plan"]
                       for s in sources)
        status, stance = "not_asserted", "attributed" if licensed else "unknown"
        if licensed and sources[-1]["span"]:
            event["source_span"] = sources[-1]["span"]
    elif alternatives:
        status, stance = "not_asserted" if reported else "unknown", "unknown"
    revision = event.get("revision_provenance")
    if revision and revision.get("confirmed") and revision.get("span"):
        # Re-reading the original time or aspect cannot reinstate a later
        # confirmed edit. The action's own polarity remains independent.
        status = "not_asserted"
        stance = "cancelled" if revision["type"] == "cancel" else "withdrawn"
        evidence["revision"] = [revision["span"]]
    event.update(status=status, factuality=status, memory_eligible=False,
                 source="reported" if reported else "speaker", quoted=reported,
                 negated=negative, hypothetical=mode == "hypothetical")
    # Native decoders can share a role object across events or with the
    # candidate pool. Its assertion status belongs to this proposition only.
    event["arguments"] = [dict(arg, status=status) for arg in event["arguments"]]
    return dict(target=list(event["predicate"]), sources=sources, alternatives=alternatives, evidence=evidence,
                polarity="unknown" if ambiguous else "negative" if negative else "positive",
                modality=mode, stance=stance, subject=subject)


def _decode_b(clean):
    """An explicit evaluation route must never silently substitute a different decoder."""
    rows = [turn.copy() for turn in clean]
    try:
        result = decode_dialogue(rows, route="external_b")
    except ContractError:
        raise
    except (Exception, SystemExit) as exc:
        raise RouteUnavailable(f"external_b unavailable ({type(exc).__name__})") from None
    if rows != clean:
        raise ContractError("decoder changed input turns")
    return result


def decode(turns, *, cross_turn=True):
    """Explicit predictor for evaluation. No changes to routing or input turns."""
    clean = validate_turns(turns)
    return _project(clean, _decode_b(clean), cross_turn=cross_turn)


def _project(clean, result, *, cross_turn=True):
    """Interpret one owned result. Do not select or regenerate predicates."""
    origin = dict(_ORIGIN, artifact=result["diagnostics"]["route"])
    links = credits.collect(clean, result["events"]) if cross_turn else {}
    targets = defaultdict(list)
    for e in result["events"]:
        t, left, _ = e["predicate"]
        targets[t].append(left)
    for starts in targets.values():
        starts.sort()
    for event in result["events"]:
        p = event["predicate"]
        local = _factuality(clean, p, None, contrast_targets=targets)
        aspect.apply_aspect(clean, p, local)
        evidence = local["scope"]["evidence"]
        if not evidence["quoted"]:
            evidence["quoted"] = _enclosure(clean, p) or _day_report(clean, p, local)
        readings, evidence["modality"] = modality.trace(clean, p, "scoped")
        sources, alternatives = _sources(clean, p, evidence["quoted"], links.get(tuple(p), ()))
        event.pop("source_span", None)
        support = _interpret(clean, event, local, readings, sources, alternatives)
        event.update(support=support, provenance=origin.copy())
    result["diagnostics"].update(route="proposition", mode="shadow", cross_turn=cross_turn,
                                 upstream_route=origin["artifact"])
    result["provenance"] = origin
    return validate_result(result, clean)
