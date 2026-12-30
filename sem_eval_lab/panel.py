"""Fixed dev-only S90 arms. Run from the root of a clean trial checkout."""
from copy import deepcopy
import json
import sys


PREDICTORS = {
    "A-source": "s90_lanes.integration.proposition:decode",
    "A-history": "s90_lanes.integration.history:predict",
    "A-joint": "s90_lanes.integration:predict",
    "B-composed": "s90_lanes.joint.evidence:decode_composed",
    "B-pool": "s90_lanes.joint.evidence:decode_alignment_pool",
    "B-aligned": "s90_lanes.joint.evidence:decode_aligned",
    "C-boundary": "s90_lanes.predicate:decode_boundary",
    "B-aligned+A-history": "sem_eval_lab.panel:aligned_history",
    "C-boundary+A-history": "sem_eval_lab.panel:boundary_history",
}

# Round 4 public APIs are kept in a separate card so the earlier acceptance
# matrix remains reproducible byte-for-byte.
R4_PREDICTORS = {
    "B-bind": "s90_lanes.joint:bind_roles",
    "C-candidates": "sem_eval_lab.panel:boundary_candidates",
    "D-joint88": "sem_eval_lab.panel:joint88_decode",
}

# These two arms share both C's proposal ranker and B's competition weights.
CHAIN = {
    "CB-bind": "sem_eval_lab.panel:boundary_bind",
    "CB-bind+A-joint": "sem_eval_lab.panel:boundary_bind_joint",
}
ENGINE_PROJECTION = "s90-engine+A-joint"
FACADE = "analyze-default"
RANKED = "s90-engine+ranked"
BOUNDARIES = "s90-engine+boundaries"

# Older A pins predate project_decoded. Enable these arms explicitly.
PROJECTED = {
    "B-aligned+A-joint": "sem_eval_lab.panel:aligned_joint",
    "C-boundary+A-joint": "sem_eval_lab.panel:boundary_joint",
}


def _with_history(turns, upstream):
    """Use A's history-only projection on a single fresh B-lane or C-lane result."""
    from s90_integrated.schema import provenance, validate_turns
    from s90_lanes.integration import history

    clean = validate_turns(turns)
    output = upstream(clean)
    route = output["diagnostics"]["route"]
    origin = provenance(route + "+history", commit="lab-history-v1", artifact=__name__, mode="candidate")
    result = history._project(clean, output, origin)
    # _project normally consumes external_b. Preserve the actual experimental lineage.
    result["diagnostics"]["upstream_route"] = route
    return result


def aligned_history(turns):
    from s90_lanes.joint.evidence import decode_aligned
    return _with_history(turns, decode_aligned)


def boundary_history(turns):
    from s90_lanes.predicate import decode_boundary
    return _with_history(turns, decode_boundary)


def boundary_candidates(turns):
    """Expose C's completed boundary pool as a scoreable candidate-only arm.

    The proposal API returns spans rather than a full semantic result.  This
    adapter preserves one boundary search and makes the pool explicit while
    leaving event and argument selections empty.  Candidate recall and its
    ``no_candidate`` bucket can therefore be paired with full decoders under
    the same worker budget.
    """
    from s90_integrated.schema import SCHEMA, provenance, validate_result, validate_turns
    from s90_lanes.predicate import predict_candidates

    clean = validate_turns(turns)
    rows = predict_candidates(clean, route="boundary-integrated")
    origin = provenance("boundary-integrated-candidates", commit="lab-candidate-v1",
                        artifact=__name__, mode="candidate")
    candidates = []
    for row in rows:
        candidates.append(dict(
            predicate=list(row["span"]), confidence=row["score"], status="candidate",
            kind=row["kind"], evidence=list(row["evidence"]), provenance=origin.copy()))
    return validate_result(dict(
        schema=SCHEMA, events=[], candidates=candidates, argument_candidates=[],
        entities=[], triples=[], diagnostics=dict(
            route="boundary-integrated", mode="candidate", candidate_only=True)), clean)


def boundary_bind(turns):
    """Bind the entire C proposal pool with B, including rejected alternatives."""
    from s90_integrated.schema import validate_turns
    from s90_lanes.joint import bind_roles
    from s90_lanes.predicate import predict_candidates

    clean = validate_turns(turns)
    proposals = predict_candidates(clean, route="boundary-integrated")
    if not isinstance(proposals, list):
        raise ValueError("missing boundary proposal list")

    def supplied():
        return [(tuple(p["span"]), p["score"], p["kind"], tuple(p["evidence"])) for p in proposals]

    original = supplied()
    result = bind_roles(clean, candidates=proposals)
    diag = result["diagnostics"]
    retained = [(tuple(c["predicate"]), c["confidence"], c["kind"], tuple(c["evidence"]))
                for c in result["candidates"]]
    spans = {row[0] for row in original}
    if (diag.get("route") != "joint-evidence-aligned" or diag.get("predicate_source") != "supplied"
            or supplied() != original or clean != validate_turns(turns) or len(spans) != len(original)
            or sorted(retained) != sorted(original)
            or any(tuple(item["predicate"]) not in spans
                   for field in ("events", "argument_candidates", "triples") for item in result[field])):
        raise ValueError("changed boundary inputs or binding lineage")
    return result


def boundary_bind_joint(turns):
    """Apply A to the C-to-B chain with no additional proposal pass."""
    return _project_once(turns, boundary_bind, "joint-evidence-aligned")


def _joint88_model_path():
    from pathlib import Path

    candidates = (Path.cwd() / "joint88/model.json", Path.cwd() / "link87/model.json",
                  Path.cwd() / "artifacts/baselines_s90/link87.json")
    for path in candidates:
        if path.is_file():
            return path
    raise ValueError("joint88 model is unavailable")


def joint88_decode(turns):
    """Run D's one-pass decoder with the reviewed local model inventory."""
    from joint88 import decode
    from joint88.run import JointModel

    model = JointModel.load(_joint88_model_path())
    return decode(turns, model=model)


def _with_aspect_cues(turns, decoded):
    """B exports aspect spans without their cue. Recover only verifiable metadata."""
    from s90_integrated.schema import ContractError
    from s90_lanes.joint.aspect import apply_aspect

    events = []
    for event in decoded["events"]:
        claim = event.get("attribution", {})
        evidence = claim.get("evidence", {})
        cues = claim.get("cues", {})
        if "aspect" in evidence and "aspect" not in cues:
            # Compute the reading on a fresh probe. Keep all upstream decisions.
            probe = dict(scope=dict(evidence={}, quoted=True), cues={})
            apply_aspect(turns, event["predicate"], probe)
            if ("aspect" not in probe["cues"]
                    or probe["scope"]["evidence"]["aspect"] != evidence["aspect"]):
                raise ContractError("unverified upstream aspect spans")
            claim = dict(claim, cues=dict(cues, aspect=probe["cues"]["aspect"]))
            event = dict(event, attribution=claim)
        events.append(event)
    return dict(decoded, events=events)


def _grants_preserved(decoded, result):
    """A may retain an explicit supported grant, never add one or move it."""
    def roles(event):
        return sorted((arg["role"], tuple(arg["span"])) for arg in event["arguments"])

    count = 0
    for prior, event in zip(decoded["events"], result["events"], strict=True):
        if event.get("memory_eligible") is False:
            continue
        count += 1
        for frame in (prior, event):
            if (frame.get("memory_eligible") is not True or frame.get("unresolved") is not False
                    or frame.get("source") != "speaker" or frame.get("status") != "asserted"
                    or frame.get("factuality") != "asserted"
                    or any(frame.get(k) is not False for k in ("quoted", "hypothetical", "negated"))
                    or any(frame.get(k) for k in ("cancelled", "retracted", "ambiguous_source"))):
                return False
        support = event.get("support", {})
        subject = support.get("subject", {})
        aspect = support.get("evidence", {}).get("aspect")
        if (not aspect or aspect != prior.get("attribution", {}).get("evidence", {}).get("aspect")
                or support.get("stance") != "affirmed" or support.get("polarity") != "positive"
                or support.get("modality") != "actual" or support.get("sources") or support.get("alternatives")
                or subject.get("relation") != "self" or subject.get("basis") != "role"
                or not any(arg["span"] == subject.get("span") for arg in event["arguments"])
                or roles(prior) != roles(event)
                or any(span[0] != event["predicate"][0] for _, span in roles(event))):
            return False
    # Legacy projections had no counter and had to revoke every grant.
    reported = result["diagnostics"].get("memory_eligible_events", 0)
    return type(reported) is int and reported == count


def _project_once(turns, upstream, expected_route):
    """Pass a full result to A before the worker discards provenance and evidence."""
    from s90_integrated.schema import validate_turns
    from s90_lanes.integration import project_decoded

    clean = validate_turns(turns)
    decoded = upstream(clean)
    route = decoded["diagnostics"]["route"]
    if route != expected_route:
        raise ValueError("unexpected upstream route for projection")
    if route == "joint-evidence-aligned":
        decoded = _with_aspect_cues(clean, decoded)
    # The engine's immutable consumer views reject deepcopy. A projects only
    # semantic fields, so retain the read-only views by identity in the snapshot.
    original = {key: value if key == "consumer_views" else deepcopy(value)
                for key, value in decoded.items()}
    result = project_decoded(clean, decoded)
    diagnostics = result["diagnostics"]
    if (decoded != original or decoded.get("consumer_views") is not original.get("consumer_views")
            or clean != validate_turns(turns)
            or diagnostics.get("upstream_route") != route or diagnostics.get("mode") != "candidate"
            or type(diagnostics.get("extra_generative_calls")) is not int
            or diagnostics["extra_generative_calls"] != 0
            or diagnostics.get("upstream") != decoded["diagnostics"]
            or result["candidates"] != decoded["candidates"]
            or [e["predicate"] for e in result["events"]] != [e["predicate"] for e in decoded["events"]]
            or not _grants_preserved(original, result)):
        raise ValueError("invalid projection lineage, predicates, budget or memory eligibility")
    return result


def aligned_joint(turns):
    from s90_lanes.joint.evidence import decode_aligned
    return _project_once(turns, decode_aligned, "joint-evidence-aligned")


def boundary_joint(turns):
    from s90_lanes.predicate import decode_boundary
    return _project_once(turns, decode_boundary, "boundary-integrated")


def engine_joint(turns):
    from s90_integrated.decoder import decode_dialogue
    from s90_lanes.eval.worker import _check_history, _check_scope

    def upstream(clean):
        result = decode_dialogue(clean, route="s90-engine")
        diag = result["diagnostics"]
        if (diag.get("selected") != "candidate" or diag.get("errors") or diag.get("missing_modules")
                or diag.get("input_mutations") or diag.get("stages") != dict.fromkeys(
                    ("predicate", "argument", "crossturn", "joint"), "RUN")):
            raise ValueError("degraded engine projection")
        _check_history("s90-engine", result)
        _check_scope("s90-engine", result, clean)
        return result

    return _project_once(turns, upstream, "s90-engine")


def facade_default(turns):
    """Exercise the public no-config API, with its own baseline diagnostics."""
    from s90_lanes.integration import analyze_dialogue

    original = deepcopy(turns)
    result = analyze_dialogue(turns)
    diag = result["diagnostics"]
    stages = dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "NOT_RUN")
    stages["s90_integrated"] = "RUN"
    if (turns != original or diag.get("route_mode") != "baseline"
            or diag.get("selected") != "s90_integrated" or diag.get("stages") != stages
            or diag.get("errors") or diag.get("missing_modules") or diag.get("input_mutations")
            or diag.get("integration", {}).get("primary_route") != "external_b"
            or diag["integration"].get("shadows") != []):
        raise ValueError("degraded or unexpected default facade")
    return result


def _engine_control(turns, *, refine):
    """Run one A pipeline with slot binding disabled, before public view construction."""
    from s90_integrated.schema import validate_turns
    from s90_lanes.integration.api import _pipeline

    clean = validate_turns(turns)
    result = _pipeline(clean, selected_label="candidate", refine_frames=refine, bind_slots=False)
    diag = result["diagnostics"]
    if (clean != validate_turns(turns) or diag.get("selected") != "candidate"
            or diag.get("errors") or diag.get("missing_modules") or diag.get("input_mutations")
            or diag.get("stages") != dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN")
            or diag.get("predicate_decoder") != "rank:competition"
            or diag.get("segment_decoder") != "rank:segment-empty"
            or diag.get("role_decoder") != "rank:role-v3"
            or ("boundary_frames" in diag) != refine):
        raise ValueError("degraded or unexpected A pipeline control")
    return result


def ranked_control(turns):
    return _engine_control(turns, refine=False)


def boundary_control(turns):
    return _engine_control(turns, refine=True)


def _spec(key):
    from s90_lanes.eval import baselines, compare_arms, run

    if key in baselines.ARMS:
        predictor, route, files = baselines.spec(key)
        return predictor, route, baselines._files(files)
    if key == "s90-engine":
        return run.DECODER, key, compare_arms.ENGINE_WEIGHTS
    if key == ENGINE_PROJECTION:
        return "sem_eval_lab.panel:engine_joint", None, compare_arms.ENGINE_WEIGHTS
    if key in (RANKED, BOUNDARIES):
        function = "ranked_control" if key == RANKED else "boundary_control"
        return "sem_eval_lab.panel:" + function, None, compare_arms.ENGINE_WEIGHTS
    if key == FACADE:
        return "sem_eval_lab.panel:facade_default", None, baselines._files(baselines.spec("external_b")[2])
    predictor = PROJECTED.get(key) or PREDICTORS.get(key) or R4_PREDICTORS.get(key) or CHAIN.get(key)
    if not predictor:
        raise ValueError(f"unknown arm {key}")
    if key in CHAIN:
        weights = [run.MODEL_B, compare_arms.LANES / "competition.json"]
    elif key == "D-joint88":
        weights = [_joint88_model_path()]
    else:
        weights = [compare_arms.LANES / "competition.json"] if key.startswith("B-") else [run.MODEL_B]
    return predictor, None, weights


def measure(rows, key):
    """Keep the dev labels in the scorer process and time one fresh worker."""
    from s90_lanes.eval import baselines, run
    from .lab import assess

    predictor, route, models = _spec(key)
    inventory = {path.name: run.digest(path)[:12] for path in models}
    response = run.infer([{"turns": row["turns"]} for row in rows], predictor, route)
    if response["status"] != "RUN":
        raise RuntimeError(f"{key} unavailable, no scores produced")
    performance = response["performance"]
    calls = performance["predictor_calls"]
    if type(calls) is not int or calls != len(rows):
        raise ValueError(f"{key}: unmatched prediction budget")
    model_bytes = sum(p.stat().st_size for p in models)
    baselines._measurements(rows, dict(performance, model_bytes=model_bytes))
    score = assess(rows, response["outputs"])
    return dict(score, predictor=predictor, route=route, performance=performance,
                model_bytes=model_bytes, weights=inventory)


def run_panel(keys):
    """Enforce the reviewed dev inputs, scoring implementation and baseline weights."""
    from s90_lanes.eval import baselines, run

    if not keys or len(set(keys)) != len(keys):
        raise ValueError("expected distinct arms")
    rows = baselines.inputs()
    baselines._files(baselines.spec("external_b")[2])
    protocol = run.protocol("dev", rows)
    for name in ("split_sha256", "scorer_sha256"):
        protocol[name] = protocol[name][:12]
    arms = {key: measure(rows, key) for key in keys}
    if baselines.inputs() != rows:
        raise ValueError("evaluation inputs changed")
    return dict(protocol=protocol, arms=arms)


if __name__ == "__main__":
    json.dump(run_panel(sys.argv[1:]), sys.stdout, allow_nan=False)
