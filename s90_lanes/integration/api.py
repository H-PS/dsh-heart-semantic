"""Local, fault-isolated S90 dialogue facade."""
from __future__ import annotations

import importlib
import json
from collections import defaultdict
from copy import deepcopy
from time import perf_counter_ns

from s90_integrated import decoder
from s90_integrated.schema import (
    ROLES, SCHEMA, ContractError, confidence, provenance, validate_result, validate_span, validate_turns,
)

from .views import consumer_views

ENGINE_VERSION = "s90-engine/1.12.0"
CONSENSUS_VERSION = "s90-engine/1.13.0"
TRANSFER_VERSION = "s90-engine/1.14.0"
CONTRAST_VERSION = "s90-engine/1.15.0"
MODAL_VERSION = "s90-engine/1.16.0"
_DEFAULT_MODE = "baseline"
_MODES = frozenset(("baseline", "candidate", "joint", "shadow"))
_STAGES = {
    "predicate": "predict_candidates", "argument": "predict_arguments",
    "crossturn": "resolve", "joint": "decode",
}


def _clean_turns(turns):
    clean = validate_turns(turns)
    try:
        for turn in clean:
            turn["speaker"].encode("utf-8")
    except UnicodeEncodeError:
        raise ContractError("speaker contains invalid Unicode") from None
    return clean


def predict(turns: list[dict]) -> dict:
    """Evaluate source-aware history on one B decode, without enabling memory writes."""
    from . import proposition

    clean = _clean_turns(turns)
    result, _ = _projection_input(clean, proposition._decode_b(clean), supplied=False)
    info = result["diagnostics"]
    if info.get("route") != "external_b" or info.get("errors"):
        raise ContractError("expected an undegraded external_b result")
    return _project_dialogue(clean, result)


def project_decoded(turns: list[dict], decoded: dict) -> dict:
    """Apply source, factuality and history to a complete upstream result.

    Only the semantic rows are copied. An explicit upstream eligibility
    decision requires independent confirmation on the projected frame.
    Consumer views are discarded. No decoder or memory store is invoked.
    Missing aspect labels can be recovered on the copy when the supplied
    evidence exactly matches the reading in the original text.
    """
    clean = _clean_turns(turns)
    result, recovered_aspects = _projection_input(clean, decoded, supplied=True)
    upstream = result["diagnostics"]
    route = upstream.get("route")
    if not route and isinstance(decoded.get("provenance"), dict):
        route = decoded["provenance"].get("route")
    if not isinstance(route, str) or not route.strip():
        raise ContractError("missing upstream route")
    result["diagnostics"] = dict(route=route, upstream=upstream)
    if recovered_aspects:
        result["diagnostics"]["recovered_aspects"] = recovered_aspects
    return _project_dialogue(clean, result, upstream_events=decoded["events"])


def _project_dialogue(clean, result, *, upstream_events=None):
    """Both public paths interpret the same checked frames in the same order."""
    from . import history, proposition

    # Keep both ends of an explicit source link before proposition replaces
    # its local reading. Bare B frames have no such evidence to preserve.
    prior = ("attribution", "source_span", "unresolved", "upstream_provenance")
    for event in result["events"]:
        linked = event.get("source_span") is not None or event.get("reporter_mention") is not None
        if upstream_events is not None or linked:
            event["upstream"] = {k: event.pop(k) for k in prior if k in event}
            if linked:
                event["upstream"].update(source=event["source"], quoted=event.get("quoted"))
        if upstream_events is not None:
            event["upstream_provenance"] = event["provenance"]
    result = proposition._project(clean, result)
    reported = proposition._reported_turns(clean)
    if upstream_events is not None:
        from .eligibility import _review_claims

        _review_claims(clean, result, upstream_events, reported)
    origin = provenance("proposition_history", commit="proposition-history-v1",
                        artifact=__name__, mode="candidate")
    result = history._project(clean, result, origin, reported=reported)
    if upstream_events is not None:
        result["diagnostics"]["memory_eligible_events"] = sum(e["memory_eligible"] for e in result["events"])
    return result


def _projection_input(clean, decoded, *, supplied):
    """Validate the selected roles and fields consumed by proposition and history."""
    from s90_lanes.argument.voice import surface

    fields = _empty().keys()
    if not isinstance(decoded, dict) or not fields <= decoded.keys():
        raise ContractError("expected a complete decoder result")
    recovered_aspects = [] if supplied else None
    try:
        # Only a supplied result needs copying and permits aspect recovery.
        data = {key: decoded[key] for key in fields}
        if supplied:
            data = deepcopy(data)
        result = _semantic_result(data, clean, recovered_aspects=recovered_aspects)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ContractError("incomplete decoder fields") from exc

    predicates, slots = set(), set()
    for event in result["events"]:
        predicate = tuple(event["predicate"])
        roles = {arg["role"] for arg in event["arguments"]}
        if predicate in predicates or "roles" in event or len(roles) != len(event["arguments"]):
            raise ContractError("ambiguous upstream frame or role")
        predicates.add(predicate)
        slots.update((predicate, a["role"], tuple(a["span"])) for a in event["arguments"])
        if not all(isinstance(item.get("provenance"), dict) for item in (event, *event["arguments"])):
            raise ContractError("missing event or argument provenance")
        if any("confidence" not in arg for arg in event["arguments"]):
            raise ContractError("missing argument confidence")
        if "lemma" not in event:
            event["lemma"] = surface(clean, predicate)
        event.setdefault("kind", "open")
        if not all(isinstance(event[key], str) for key in ("lemma", "kind", "factuality", "source")):
            raise ContractError("invalid event description")
        if event.get("revision_provenance") is not None and not isinstance(event["revision_provenance"], dict):
            raise ContractError("invalid revision provenance")
        if event.get("reporter_mention") is not None:
            event["reporter_mention"] = validate_span(event["reporter_mention"], clean)
    triples = result["triples"]
    selected = {(tuple(a["predicate"]), a["role"], tuple(a["span"])) for a in triples}
    if len(slots) != len(triples) or slots != selected:
        raise ContractError("upstream triples disagree with selected roles")
    return result, recovered_aspects


def _empty():
    return dict(schema=SCHEMA, events=[], candidates=[], argument_candidates=[], entities=[],
                triples=[], diagnostics={})


def _rows(items):
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise ContractError("expected an array of objects")
    return items


def _span_checker(turns):
    """Accept dialogue turns or reuse the current pipeline's span validator."""
    if callable(turns):
        return turns
    checked = set()

    def check(span):
        # bool and float coordinates can compare equal to a checked integer.
        # Leave noncanonical inputs and their errors to the schema.
        if type(span) in (list, tuple) and len(span) == 3:
            t, start, end = span
            if type(t) is int and type(start) is int and type(end) is int:
                key = (t, start, end)
                if key in checked:
                    return list(key)
                normalized = validate_span(span, turns)
                checked.add(key)
                return normalized
        return validate_span(span, turns)

    return check


def _stage_score(item):
    """Clamp a single stage score, but check aliases before any clamping."""
    values = [item[k] for k in ("score", "confidence", "prob") if k in item]
    if not values:
        raise ContractError("missing proposal score")
    if len(values) == 1:
        return confidence(values[0])
    from s90_lanes.argument.spans import _proposal_score

    return confidence(_proposal_score(item))


def _stage_evidence(item):
    tags = item.get("evidence", [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ContractError("expected a list of proposal evidence tags")
    return list(tags)


def _stage_argument(item):
    # The span checker supplies fresh coordinates. Preserve independent
    # copies of link metadata such as mention_span and provenance.
    row = {k: deepcopy(v) for k, v in item.items()
           if k not in {"predicate", "span", "score", "confidence", "prob", "evidence"}}
    row.update(predicate=item["predicate"], span=item["span"],
               confidence=_stage_score(item), evidence=_stage_evidence(item))
    return row


def _arguments(items, check_span, *, with_predicate=False, predicates=None, parent_predicate=None):
    check_span = _span_checker(check_span)
    items = _rows(items)
    # Only incoming role proposals refer to a supplied predicate pool.
    proposals = with_predicate and predicates is not None
    if proposals:
        items = [_stage_argument(item) for item in items]
    for item in items:
        predicate = parent_predicate
        if with_predicate or "predicate" in item:
            predicate = check_span(item["predicate"])
            if ((predicates is not None and tuple(predicate) not in predicates)
                    or (parent_predicate is not None and predicate != parent_predicate)):
                raise ContractError("unknown predicate")
            item["predicate"] = predicate
        if item["role"] not in ROLES:
            raise ContractError("unexpected role")
        item["span"] = check_span(item["span"])
        # The mention belongs to the predicate turn even when the selected
        # filler comes from history. Nested arguments inherit the frame head.
        if "mention_span" in item:
            item["mention_span"] = check_span(item["mention_span"])
            if predicate is not None and item["mention_span"][0] != predicate[0]:
                raise ContractError("mention is outside the predicate turn")
        if "is_history" in item and predicate is not None:
            if item["is_history"] is not (item["span"][0] < predicate[0]):
                raise ContractError("inconsistent argument history flag")
        if not proposals and "confidence" in item:
            item["confidence"] = confidence(item["confidence"])
    return items


def _predicates(items, check_span):
    """Project stage or semantic proposals onto independently owned stage rows."""
    from s90_lanes.argument.spans import _predicate_span

    check_span = _span_checker(check_span)
    return [dict(span=check_span(_predicate_span(c)), score=_stage_score(c),
                 kind=c.get("kind", "explicit"), evidence=_stage_evidence(c))
            for c in _rows(items)]


def _guard_diagnostics(info, candidates, turns):
    """Only canonical metadata and verified counts may cross the shadow boundary."""
    from s90_lanes.predicate.bio_guard import ALTERNATIVE, MODEL_SHA256, POLICY

    counts = ("decoded_turns", "skipped_turns", "demoted")
    if (type(info) is not dict or set(info) != {"policy", "model_sha256", *counts}
            or info["policy"] != POLICY or info["model_sha256"] != MODEL_SHA256
            or any(type(info[k]) is not int or info[k] < 0 for k in counts)
            or info["decoded_turns"] + info["skipped_turns"] > len(turns)):
        raise ContractError("invalid BIO diagnostics")
    demoted = []
    for item in candidates:
        labels = [e for e in item["evidence"] if isinstance(e, str) and e.startswith(POLICY + ":")]
        if labels:
            if (len(labels) != 1 or labels[0][len(POLICY) + 1:] not in ROLES
                    or ALTERNATIVE not in item["evidence"] or item["score"] > .45):
                raise ContractError("inconsistent BIO alternative")
            demoted.append(item["span"][0])
    if len(demoted) != info["demoted"] or len(set(demoted)) > info["decoded_turns"]:
        raise ContractError("inconsistent BIO counts")
    return dict(policy=POLICY, model_sha256=MODEL_SHA256, **{k: info[k] for k in counts})


def _context(data, check_span):
    check_span = _span_checker(check_span)
    if not isinstance(data, dict) or not isinstance(data["diagnostics"], dict):
        raise ContractError("expected a context object")
    for e in _rows(data["events"]):
        e["predicate"] = check_span(e["predicate"])
        if e.get("source_span") is not None:
            e["source_span"] = check_span(e["source_span"])
        _arguments(e.setdefault("arguments", []), check_span, parent_predicate=e["predicate"])
    for ent in _rows(data["entities"]):
        if ent.get("span") is not None:
            ent["span"] = check_span(ent["span"])
        for span in ent.get("spans", []):
            check_span(span)
    return data


_SCOPE_FIELDS = ("negated", "quoted", "hypothetical", "aspect", "qualification", "modality")


def _validate_trace(event, turns, check_span, *, recovered_aspects=None):
    """Check v1 evidence in decoder coordinates, before any consumer can use it."""
    origin = event["predicate"][0]
    claim = event.get("attribution")
    evidence = claim.get("evidence") if isinstance(claim, dict) else None
    if isinstance(evidence, dict):
        for field in _SCOPE_FIELDS:
            if field not in evidence:
                continue
            spans = evidence[field]
            if not isinstance(spans, list):
                raise ContractError("expected a list of scope spans")
            for span in spans:
                if check_span(span)[0] != origin:
                    raise ContractError("scope evidence belongs to another proposition turn")
        if "aspect" in evidence:
            from s90_lanes.joint.aspect import apply_aspect

            cues = claim.get("cues", {})
            probe = dict(scope=dict(evidence={}, quoted=True), cues={})
            apply_aspect(turns, event["predicate"], probe)
            reading = probe["cues"].get("aspect")
            if (not reading or not isinstance(cues, dict)
                    or probe["scope"]["evidence"].get("aspect") != evidence["aspect"]):
                raise ContractError("aspect differs from source evidence")
            if recovered_aspects is not None and "aspect" not in cues:
                # Only project_decoded opts in. Do not modify a cues object
                # shared by multiple events in the upstream result.
                event["attribution"] = dict(claim, cues=dict(cues, aspect=reading))
                recovered_aspects.append(list(event["predicate"]))
            elif cues.get("aspect") != reading:
                raise ContractError("aspect differs from source evidence")
        if claim.get("reason") == "double_negation_resolved" and "negated" in evidence:
            from s90_lanes.joint.scope import proposition_scope

            scope = proposition_scope(turns, event["predicate"])
            if not scope["double_negation"] or evidence["negated"] != scope["evidence"]["negated"]:
                raise ContractError("unverified double negation")
    revision = event.get("revision_provenance")
    if not isinstance(revision, dict) or not ("span" in revision or "target" in revision):
        return
    later, lo, hi = check_span(revision.get("span"))
    if (later < origin or turns[origin]["speaker"] != turns[later]["speaker"]
            or type(revision.get("confirmed")) is not bool
            or revision.get("type") not in ("cancel", "correction")):
        raise ContractError("invalid revision chronology or owner")
    if later == origin:
        from s90_lanes.crossturn.repairs import speech_edit

        edit = speech_edit(turns, origin)
        if (not edit or edit.kind != 'inline' or revision['type'] != 'correction' or 'target' in revision
                or [later, lo, hi] != edit.evidence(origin, turns[origin]['text'])
                or not edit.accepts(turns, event['predicate'])):
            raise ContractError('invalid inline correction')
    if "target" in revision:
        target = revision["target"]
        if not isinstance(target, dict):
            raise ContractError("invalid revision target")
        source, start, end = check_span(target.get("original"))
        dest, left, right = check_span(target.get("mention"))
        if (source != origin or dest != later or not lo <= left < right <= hi
                or turns[source]["text"].encode("utf-16-le")[2 * start:2 * end]
                != turns[dest]["text"].encode("utf-16-le")[2 * left:2 * right]):
            raise ContractError("revision target mismatch")
        if revision["confirmed"] and not any(
                argument["role"] in ("theme", "location") and argument["span"] == [source, start, end]
                for argument in event["arguments"]):
            raise ContractError("confirmed target is not bound to the event")


def _semantic_result(data, turns, *, recovered_aspects=None):
    check_span = _span_checker(turns)
    _context(data, check_span)
    _arguments(data["triples"], check_span, with_predicate=True)
    _arguments(data["argument_candidates"], check_span, with_predicate=True)
    for c in _rows(data["candidates"]):
        if "evidence" in c and not isinstance(c["evidence"], list):
            raise ContractError("expected a list of predicate evidence")
        if "span" in c:
            c["span"] = check_span(c["span"])
            if c["span"] != list(c["predicate"]):
                raise ContractError("inconsistent candidate spans")
        c["confidence"] = confidence(c.get("confidence"))
    for e in data["events"]:
        _validate_trace(e, turns, check_span, recovered_aspects=recovered_aspects)
        if isinstance(e.get("roles"), list):
            if e["roles"] != e["arguments"]:
                raise ContractError("conflicting role representations")
            del e["roles"]
        e["confidence"] = confidence(e.get("confidence"))
        e.setdefault("source", "unknown")
        e.setdefault("factuality", "unknown")
    return validate_result(data, turns)


def _view_defaults(result):
    """Supply view defaults only on the live route, outside the source evidence."""
    for e in result["events"]:
        e.setdefault("unresolved", e["status"] == "unknown")
        # The stage-0 adapter drops the eligibility bit. Never infer a grant.
        e.setdefault("memory_eligible", False)
    return result


def _result(data, turns):
    return _view_defaults(_semantic_result(data, turns))


def _deny_memory(result):
    for event in result["events"]:
        event["memory_eligible"] = False
    if "memory_eligible_events" in result["diagnostics"]:
        result["diagnostics"]["memory_eligible_events"] = 0


def _seed_events(candidates, arguments):
    """Pass one tentative filler per slot to resolve, all alternatives to decode."""
    slots = defaultdict(dict)
    for a in arguments:
        if a["predicate"][0] != a["span"][0]:
            continue
        roles = slots[tuple(a["predicate"])]
        current = roles.get(a["role"])
        if current is None or a["confidence"] > current["confidence"]:
            roles[a["role"]] = dict(a, status="candidate")
    return [dict(id=f"proposal:{i}", predicate=list(c["span"]), kind=c["kind"],
                 confidence=c["score"], status="candidate", factuality="unknown",
                 memory_eligible=False, unresolved=True, evidence=list(c["evidence"]),
                 arguments=deepcopy(list(slots[tuple(c["span"])].values())))
            for i, c in enumerate(candidates) if "fusion:alternative" not in c["evidence"]]


def _subject_diagnostics(result, turns, *, typed=False):
    """Verify the intervention against the published pool before shadow export."""
    from s90_lanes.argument.subject import STATE_MARKER, state_diagnostics
    from s90_lanes.argument.spans import predicate_kind

    info = result["diagnostics"].get("state_subjects")
    pool = result["argument_candidates"]
    if (type(info) is not dict or type(info.get("rescored")) is not int
            or info != state_diagnostics(pool) or result["diagnostics"].get("role_decoder") != "rank:role-v3"):
        raise ContractError("invalid subject diagnostics")
    from s90_lanes.argument import subject_type
    extra = set()
    if typed:
        details = result["diagnostics"].get("subject_types")
        if (type(details) is not dict or type(details.get("rescored")) is not int
                or details != subject_type.diagnostics(pool)):
            raise ContractError("invalid subject type diagnostics")
        candidates = [dict(span=c["predicate"], evidence=c["evidence"]) for c in result["candidates"]]
        extra = subject_type.extra_states(turns, candidates, subject_type.load_model())
    encoded = {}
    for item in pool:
        changed = tuple(item["predicate"]) in extra
        t, left, right = item["predicate"]
        local = (item["role"] in ("actor", "experiencer")
                 and item["span"][0] == t and item["span"][2] <= left)
        # Reconstruct eligibility independently of both markers. A decoder
        # dropping both and recounting the pool must not report a valid run.
        if (item["evidence"].count(subject_type.MARKER) != int(changed and local)
                or (changed and local and STATE_MARKER not in item["evidence"])):
            raise ContractError("invalid subject type binding")
        if STATE_MARKER not in item["evidence"]:
            continue
        if t not in encoded:
            encoded[t] = turns[t]["text"].encode("utf-16-le")
        word = encoded[t][2 * left:2 * right].decode("utf-16-le")
        if (item["evidence"].count(STATE_MARKER) != 1 or not local
                or (not changed and predicate_kind(word) != "state")):
            raise ContractError("invalid state subject binding")


def _pipeline(turns, *, baseline=None, selected_label="joint", bio_guard=False, state_subjects=False,
              subject_types=False, segment_consensus=False, history_transfer=None, contrastive_negation=False,
              modality=None, refine_frames=True, bind_slots=True):
    """Run the experimental four-stage route without mutating its caller or fallback."""
    failures = {}
    missing = []
    mutations = []
    stages = {}
    predicate_decoder = 'fusion'
    segment_decoder = None
    guard_info = None
    vote_info = None
    check_span = _span_checker(turns)
    refine_frames = refine_frames and not (bio_guard or state_subjects or segment_consensus)
    bind_slots = bind_slots and refine_frames

    def invoke(name, *args, **kwargs):
        nonlocal predicate_decoder, segment_decoder, guard_info, vote_info
        original = deepcopy(turns)
        function = None
        try:
            module = importlib.import_module(f"s90_lanes.{name}.api")
            entry = _STAGES[name]
            if name == "predicate":
                if segment_consensus:
                    entry = "predict_consensus_candidates"
                elif bio_guard:
                    entry = "predict_guarded_candidates"
                elif hasattr(module, "predict_engine_candidates"):
                    entry = "predict_engine_candidates"
                    if not refine_frames:
                        kwargs["refine_frames"] = False
                if entry != _STAGES[name]:
                    predicate_decoder = "rank:competition"
                    segment_decoder = getattr(module, "SEGMENT_DECODER", None)
            function = getattr(module, entry)
            value = function(original, *deepcopy(args), **deepcopy(kwargs))
            if original != turns:
                raise ContractError("input mutated")
            if name == "predicate":
                if bio_guard:
                    value, info = value
                value = _predicates(value, check_span)
                if bio_guard:
                    guard_info = _guard_diagnostics(info, value, turns)
                if segment_consensus:
                    from s90_lanes.predicate.consensus import diagnostics
                    vote_info = diagnostics(value)
            elif name == "argument":
                value = _arguments(value, check_span, with_predicate=True,
                                   predicates={tuple(c["span"]) for c in args[0]})
            elif name == "crossturn":
                value = _context(value, check_span)
            else:
                value = _result(value, turns)
                if "segment_consensus" in value["diagnostics"]:
                    raise ContractError("unexpected decoder vote metadata")
                if segment_consensus and vote_info is not None:
                    # The joint stage may boost scores but must preserve each proposal,
                    # including alternative status and the evidence of each vote.
                    before = sorted((c["span"], c["kind"], c["evidence"]) for c in args[0])
                    after = [(c["predicate"], c["kind"], c["evidence"]) for c in value["candidates"]]
                    if before != after:
                        raise ContractError("segment votes changed during decoding")
                if not kwargs.get("subject_types") and "subject_types" in value["diagnostics"]:
                    raise ContractError("unexpected subject type intervention")
                if kwargs.get("state_subjects"):
                    _subject_diagnostics(value, turns, typed=bool(kwargs.get("subject_types")))
                elif "state_subjects" in value["diagnostics"]:
                    raise ContractError("unexpected subject intervention")
                if "history_transfer" in kwargs:
                    from s90_lanes.argument.transfer_audit import verify
                    verify(value, turns, args[0], history_transfer)
                elif "history_transfer" in value["diagnostics"]:
                    raise ContractError("unexpected history intervention")
                if kwargs.get("contrastive_negation"):
                    from s90_lanes.joint.contrast import verify as verify_contrast

                    verify_contrast(value, turns, args[0])
                elif "contrastive_negation" in value["diagnostics"]:
                    raise ContractError("unexpected contrastive negation")
                if "modality" in kwargs:
                    from s90_lanes.joint.modality import verify as verify_modality

                    verify_modality(value, turns, modality)
                elif "modality" in value["diagnostics"]:
                    raise ContractError("unexpected modality policy")
            json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            stages[name] = "RUN"
            return value
        except (Exception, SystemExit) as exc:
            if function is None and isinstance(exc, (AttributeError, ImportError)):
                missing.append(name)
            if original != turns:
                mutations.append(name)
            # Keep exception strings (which may contain user text or paths) private.
            failures[name] = type(exc).__name__
            stages[name] = "NOT_RUN"
            return None

    def fallback():
        """Share the checked baseline across failed stages and the primary shadow route."""
        nonlocal baseline
        if baseline is None:
            baseline = _baseline(turns)
            info = baseline["diagnostics"]
            stages["s90_integrated"] = info["stages"]["s90_integrated"]
            failures.update(info["errors"])
            missing.extend(info["missing_modules"])
            mutations.extend(info["input_mutations"])
        return baseline

    candidates = invoke("predicate")
    if candidates is None:
        candidates = [dict(span=c["predicate"], score=c["confidence"], kind="explicit",
                           evidence=c.get("evidence", [])) for c in fallback()["candidates"]]
    slot_options = {"bind_slots": False} if not bind_slots and segment_decoder is not None else {}
    arguments = invoke("argument", candidates, **slot_options)
    if arguments is None:
        offered = {tuple(c["span"]) for c in candidates}
        arguments = [dict(a, evidence=a.get("evidence", []),
                          confidence=confidence(a.get("confidence")))
                     for a in fallback()["argument_candidates"]
                     if tuple(a["predicate"]) in offered]
    context = invoke("crossturn", _seed_events(candidates, arguments))
    requested = {key: value for key, value in (
        ("state_subjects", state_subjects), ("subject_types", subject_types),
        ("history_transfer", history_transfer), ("contrastive_negation", contrastive_negation),
        ("modality", modality)) if value}
    options = {}
    if not failures and context is not None and "segments" in context:
        options = dict(requested, rank_links=True, **slot_options)
    joint = invoke("joint", candidates, arguments, context_info=context, **options)
    # Only the final result is mutated. Never revoke a grant on the shadow's primary.
    result = joint if joint is not None else deepcopy(fallback())
    selected = selected_label if joint is not None else result["diagnostics"]["selected"]
    result["diagnostics"] = dict(result.get("diagnostics", {}), stages=stages,
                                 predicate_decoder=predicate_decoder if 'predicate' not in failures else 'fallback',
                                 segment_decoder=segment_decoder if 'predicate' not in failures else None,
                                 missing_modules=missing, errors=failures,
                                 selected=selected, input_mutations=mutations)
    if refine_frames and segment_decoder is not None and "predicate" not in failures:
        result["diagnostics"]["boundary_frames"] = sum(
            any(isinstance(tag, str) and tag.startswith("syntax:") for tag in c["evidence"])
            for c in candidates)
    if bio_guard:
        result["diagnostics"]["bio_guard"] = (
            {"status": "NOT_RUN"} if "predicate" in failures else dict(guard_info, status="RUN"))
    if joint is None or not options:
        for key in requested:
            result["diagnostics"][key] = {"status": "NOT_RUN"}
            failures[key] = "unavailable"
    if segment_consensus:
        result["diagnostics"]["segment_consensus"] = (
            {"status": "NOT_RUN"} if failures else dict(vote_info, status="RUN"))
    if failures:
        _deny_memory(result)
    return result


def _baseline(turns):
    """Run the stable decoder once and normalize its diagnostics."""
    # _clean_turns retained only speaker and text strings. Keep the decoder's
    # list and rows private so mutation detection still compares to the input.
    original = [turn.copy() for turn in turns]
    try:
        result = decoder.decode_dialogue(original)
        if original != turns:
            raise ContractError("input mutated")
        result = _semantic_result(result, turns)
        json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (Exception, SystemExit) as exc:
        result = _empty()
        result["diagnostics"] = {
            "stages": {**{name: "NOT_RUN" for name in _STAGES}, "s90_integrated": "NOT_RUN"},
            "missing_modules": ["s90_integrated"],
            "errors": {"s90_integrated": type(exc).__name__},
            "selected": "empty",
            "input_mutations": ["s90_integrated"] if original != turns else [],
            "route_mode": "baseline",
        }
        return result
    errors = {}
    # The stable adapter omits eligibility. A richer backend must supply its
    # own resolution decision before defaults can make it look settled.
    if ("memory_eligible_events" in result["diagnostics"]
            or any("memory_eligible" in e for e in result["events"])):
        try:
            from .eligibility import _review_baseline

            _review_baseline(turns, result)
        except (Exception, SystemExit) as exc:
            errors["eligibility"] = type(exc).__name__
            _deny_memory(result)
    _view_defaults(result)
    result["diagnostics"] = dict(result.get("diagnostics", {}),
                                 stages={**{name: "NOT_RUN" for name in _STAGES},
                                         "s90_integrated": "RUN"},
                                 missing_modules=[], errors=errors, selected="s90_integrated",
                                 input_mutations=[], route_mode="baseline")
    return result


def _event_key(event):
    arguments = tuple(sorted((argument.get("role"), tuple(argument.get("span", ())))
                          for argument in event.get("arguments", [])))
    return tuple(event.get("predicate", ())), arguments


def _shadow_report(primary, shadow):
    primary_events = {_event_key(event) for event in primary["events"]}
    shadow_events = {_event_key(event) for event in shadow["events"]}
    primary_by_predicate = {tuple(event["predicate"]): event for event in primary["events"]}
    shadow_by_predicate = {tuple(event["predicate"]): event for event in shadow["events"]}
    shared_predicates = set(primary_by_predicate) & set(shadow_by_predicate)
    return {
        "status": ("RUN" if shadow["diagnostics"].get("selected") == "candidate"
                   and not shadow["diagnostics"].get("errors") else "FALLBACK"),
        "primary_selected": primary["diagnostics"].get("selected", "unknown"),
        "shadow_selected": shadow["diagnostics"].get("selected", "unknown"),
        "primary_event_count": len(primary_events),
        "shadow_event_count": len(shadow_events),
        "shared_events": len(primary_events & shadow_events),
        "primary_only_events": len(primary_events - shadow_events),
        "shadow_only_events": len(shadow_events - primary_events),
        "predicate_disagreements": len(set(primary_by_predicate) ^ set(shadow_by_predicate)),
        "status_disagreements": sum(
            primary_by_predicate[key].get("status") != shadow_by_predicate[key].get("status")
            for key in shared_predicates
        ),
        "factuality_disagreements": sum(
            primary_by_predicate[key].get("factuality") != shadow_by_predicate[key].get("factuality")
            for key in shared_predicates
        ),
        "no_original_text": True,
    }


def _route_config(config):
    if config is None:
        return _DEFAULT_MODE, None, "user", None, {}
    config_error = None
    if not isinstance(config, dict):
        config = {}
        config_error = "invalid_config"
    mode = config.get("mode", _DEFAULT_MODE)
    if not isinstance(mode, str) or mode not in _MODES:
        mode = _DEFAULT_MODE
        config_error = "invalid_mode"
    threshold = config.get("attention_threshold")
    if type(threshold) is int:
        threshold = max(0, min(threshold, 1))
    guard = config.get("bio_guard", False)
    if type(guard) is not bool:
        mode, guard, config_error = _DEFAULT_MODE, False, "invalid_bio_guard"
    subjects = config.get("state_subjects", False)
    if type(subjects) is not bool:
        mode, subjects, config_error = _DEFAULT_MODE, False, "invalid_state_subjects"
    typed = config.get("subject_types", False)
    if type(typed) is not bool or (typed and not subjects):
        mode, typed, config_error = _DEFAULT_MODE, False, config_error or "invalid_subject_types"
    consensus = config.get("segment_consensus", False)
    if type(consensus) is not bool or (consensus and guard):
        mode, consensus, config_error = _DEFAULT_MODE, False, config_error or "invalid_segment_consensus"
    transfer = config.get("history_transfer")
    if "history_transfer" in config and (type(transfer) is not str or transfer not in ("guard", "postposition")
                                         or not typed or not consensus):
        mode, transfer, config_error = _DEFAULT_MODE, None, config_error or "invalid_history_transfer"
    contrast = config.get("contrastive_negation", False)
    if type(contrast) is not bool or (contrast and transfer != "postposition"):
        mode, contrast, config_error = _DEFAULT_MODE, False, config_error or "invalid_contrastive_negation"
    modality = config.get("modality")
    if "modality" in config and (not contrast or type(modality) is not str
                                 or modality not in ("local", "bridge", "scoped")):
        mode, modality, config_error = _DEFAULT_MODE, None, config_error or "invalid_modality"
    options = dict(bio_guard=guard, state_subjects=subjects, subject_types=typed,
                   segment_consensus=consensus, history_transfer=transfer,
                   contrastive_negation=contrast, modality=modality)
    enabled = {key: value for key, value in options.items() if value and mode != "baseline"}
    return mode, threshold, config.get("self_speaker", "user"), config_error, enabled


def analyze_dialogue(turns: list[dict], config: dict | None = None) -> dict:
    """Decode unchanged turns with a safe baseline, candidate, or isolated shadow route."""
    start = perf_counter_ns()
    mode, threshold, self_speaker, config_error, options = _route_config(config)
    try:
        clean = _clean_turns(turns)
    except ContractError:
        clean = []
        result = _empty()
        result["diagnostics"].update(selected="empty", missing_modules=[], stages={},
                                     input_mutations=[], errors={"input": "invalid_turns"})
    else:
        if mode == "baseline":
            result = _baseline(clean)
        elif mode == "shadow":
            result = _baseline(clean)
            if result["diagnostics"]["selected"] == "empty":
                report = {"status": "NOT_RUN", "reason": "baseline_unavailable",
                          "no_original_text": True}
            else:
                shadow = _pipeline(clean, baseline=result, selected_label="candidate", **options)
                report = _shadow_report(result, shadow)
                for key in options:
                    report[key] = shadow["diagnostics"][key]
            result["diagnostics"].update(route_mode="shadow", shadow=report)
        else:
            result = _pipeline(clean, selected_label=mode, **options)
            result["diagnostics"]["route_mode"] = mode
    if config_error:
        errors = dict(result["diagnostics"].get("errors", {}))
        errors["config"] = config_error
        result["diagnostics"]["errors"] = errors
        result["diagnostics"]["config_fallback"] = _DEFAULT_MODE
    result["consumer_views"] = consumer_views(
        result, clean, self_speaker=self_speaker,
        threshold=confidence(threshold, 0.6),
    )
    versions = (("modality", MODAL_VERSION), ("contrastive_negation", CONTRAST_VERSION),
                ("history_transfer", TRANSFER_VERSION), ("segment_consensus", CONSENSUS_VERSION))
    result["engine_version"] = next((version for key, version in versions if key in options), ENGINE_VERSION)
    result["elapsed_ms"] = round((perf_counter_ns() - start) / 1e6, 4)
    return result
