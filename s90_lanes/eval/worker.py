"""One fresh process per arm. The request contains turns, never labels or IDs."""
from __future__ import annotations

import importlib
import json
import math
import pickle
import resource
import sys
import time
from contextlib import redirect_stdout
from functools import partial

from s90_integrated.decoder import RouteUnavailable, decode_dialogue
from s90_integrated.schema import validate_result


SCOPE_VERSIONS = {"s90-engine-contrast": "1.15.0", "s90-engine-modal": "1.16.0"}
HISTORY_POLICIES = {"s90-engine-slots": "guard", "s90-engine-transfer": "postposition",
                    **dict.fromkeys(SCOPE_VERSIONS, "postposition")}
HISTORY_ROUTES = ("s90-engine-consensus", *HISTORY_POLICIES)
ENGINE_ROUTES = ("s90-engine", "s90-engine-guard", *HISTORY_ROUTES)


def _matches(actual, expected):
    # True or 1.0 compare equal to 1, but neither is an integer count.
    return (type(actual) is dict and actual == expected
            and all(type(actual[k]) is type(value) for k, value in expected.items()))


def _check_history(route, result):
    diagnostics = result["diagnostics"]
    version = ("1.14.0" if route in HISTORY_POLICIES else
               "1.13.0" if route in HISTORY_ROUTES else "1.12.0")
    wanted = "s90-engine/" + SCOPE_VERSIONS.get(route, version)
    origin = result.get("provenance", {})
    if (result.get("engine_version") != wanted or origin.get("artifact") != wanted
            or origin.get("mode") != "primary" or diagnostics.get("mode") != "primary"
            or any(item.get("provenance") != origin
                   for name in ("events", "triples", "candidates", "argument_candidates", "entities")
                   for row in result[name] for item in (row, *row.get("arguments", ())))):
        raise RouteUnavailable("mixed engine version or provenance")
    fields = ("segment_consensus", "state_subjects", "subject_types")
    if route in HISTORY_ROUTES:
        from s90_lanes.argument import subject, subject_type
        from s90_lanes.predicate import consensus
        votes = diagnostics.get("segment_consensus")
        pool = result["argument_candidates"]
        # Joint inference adjusts scores. Recount exported markers independently
        # of the pre-boost scores already checked by the integration facade.
        markers = [tag for c in result["candidates"] for tag in c["evidence"]
                   if isinstance(tag, str) and tag.startswith(consensus.POLICY + ":")]
        expected = dict(status="RUN", policy=consensus.POLICY, target_sha256=consensus.TARGET_SHA,
                        auxiliary_sha256=consensus.AUXILIARY_SHA, promoted=markers.count(consensus.ADD),
                        demoted=markers.count(consensus.DROP))
        if (len(markers) != expected["promoted"] + expected["demoted"]
                or not _matches(votes, expected)
                or not _matches(diagnostics.get("state_subjects"), subject.state_diagnostics(pool))
                or not _matches(diagnostics.get("subject_types"), subject_type.diagnostics(pool))):
            raise RouteUnavailable("unverified consensus or subject intervention")
    elif any(key in diagnostics for key in fields):
        raise RouteUnavailable("unexpected consensus or subject intervention")
    if route in HISTORY_POLICIES:
        from s90_lanes.argument.transfer_audit import summary
        expected = summary(HISTORY_POLICIES[route], result["argument_candidates"], result["events"])
        if not _matches(diagnostics.get("history_transfer"), expected):
            raise RouteUnavailable("unverified history transfer")
    elif "history_transfer" in diagnostics:
        raise RouteUnavailable("unexpected history transfer")


def _check_scope(route, result, turns):
    """Verify the full intervention before discarding evidence for scoring."""
    diag = result["diagnostics"]
    contrastive = route in SCOPE_VERSIONS
    scoped = route == "s90-engine-modal"
    if (("contrastive_negation" in diag) != contrastive or ("modality" in diag) != scoped
            or diag.get("route_mode") != "candidate"
            or (contrastive and result["provenance"].get("commit") != route + "-v1")):
        raise RouteUnavailable("unexpected scope policy")
    from s90_lanes.joint import contrast, modality
    try:
        for event in result["events"]:
            claim = event["attribution"]
            if not contrastive and ("contrast" in claim or "qualification" in claim["evidence"]):
                raise ValueError("unexpected contrast evidence")
            if not scoped and any("modality" in claim[field] for field in ("evidence", "cues")):
                raise ValueError("unexpected modal evidence")
        if not contrastive:
            return
        proposals = [dict(span=c["predicate"], evidence=c["evidence"]) for c in result["candidates"]]
        contrast.verify(result, turns, proposals)
        if scoped:
            modality.verify(result, turns, "scoped")
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        raise RouteUnavailable("unverified scope evidence") from exc


def check_projection(output):
    """Reject inconsistencies before the scorer's set union can hide them."""
    predicates = [tuple(e["predicate"]) for e in output["events"]]
    slots = [(tuple(e["predicate"]), a["role"], tuple(a["span"]))
             for e in output["events"] for a in e["arguments"]]
    triples = [(tuple(a["predicate"]), a["role"], tuple(a["span"])) for a in output["triples"]]
    if (len(set(predicates)) != len(predicates) or any("roles" in e for e in output["events"])
            or len({(p, role) for p, role, _ in slots}) != len(slots)
            or len(triples) != len(slots) or set(triples) != set(slots)):
        raise ValueError("inconsistent engine projection")


def resolve(predictor, route):
    if route is not None:
        return partial(decode_dialogue, route=route)
    module, separator, name = predictor.partition(":")
    if not separator or not module or not name:
        raise ValueError("expected module:function")
    try:
        function = getattr(importlib.import_module(module), name)
    except ModuleNotFoundError as exc:
        raise RouteUnavailable(f"missing module: {exc.name}") from exc
    if not callable(function):
        raise TypeError("predictor must be callable")
    return function


def _select(item, fields):
    return {field: item[field] for field in fields if field in item}


def project(result):
    """Keep scoring fields only, excluding free-form diagnostics and opaque artifacts."""
    events = []
    for event in result.get("events", []):
        record = _select(event, ("predicate", "roles", "factuality", "status", "memory_eligible",
                                 "negated", "quoted", "hypothetical", "source", "source_span"))
        if "arguments" in event:
            record["arguments"] = [_select(item, ("role", "span")) for item in event["arguments"]]
        events.append(record)
    projected = {"events": events}
    for field in ("triples", "argument_candidates", "candidates"):
        if field in result:
            projected[field] = [_select(item, ("predicate", "role", "span")) if isinstance(item, dict) else item
                                for item in result[field]]
    return projected


def _percentile(values, percent):
    return round(sorted(values)[math.ceil(len(values) * percent / 100) - 1], 6)


def _fitted_bytes(predictor, route):
    if route in ENGINE_ROUTES:
        from s90_lanes.predicate.api import _models
        model = _models()
    elif not route and predictor in ("s90_lanes.research.api:decode_d", "s90_lanes.research.api:decode_e"):
        from s90_lanes.research.api import _default_d, _default_e
        model = _default_d() if predictor.endswith("_d") else _default_e()
    else:
        return None
    return len(pickle.dumps(model, protocol=5))


def measure(dialogues, predictor=None, route=None):
    initial = time.perf_counter_ns()
    function = resolve(predictor, route)
    load_ms = (time.perf_counter_ns() - initial) / 1e6
    outputs, cpu, wall = [], [], []
    bands = {"2-4": [], "5-19": [], "20+": []}
    for turns in dialogues:
        start = time.perf_counter_ns()
        cpu_start = time.process_time_ns()
        result = function(turns)
        cpu.append((time.process_time_ns() - cpu_start) / 1e6)
        wall.append((time.perf_counter_ns() - start) / 1e6)
        bands["2-4" if len(turns) <= 4 else "5-19" if len(turns) < 20 else "20+"].append(cpu[-1])
        if not isinstance(result, dict) or not ("events" in result or "triples" in result):
            raise TypeError("predictor must return a dialogue result")
        if "schema" in result:
            validate_result(result, turns)
        if route in ENGINE_ROUTES:
            diagnostics = result["diagnostics"]
            if (diagnostics.get("route") != route or result.get("provenance", {}).get("route") != route
                    or diagnostics.get("selected") != "candidate" or diagnostics.get("errors")
                    or diagnostics.get("missing_modules") or diagnostics.get("input_mutations")
                    or diagnostics.get("stages") != dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN")
                    or diagnostics.get("predicate_decoder") != "rank:competition"
                    or diagnostics.get("segment_decoder") != "rank:segment-empty"
                    or diagnostics.get("role_decoder") != "rank:role-v3"):
                raise RouteUnavailable("s90-engine degraded during evaluation; refusing mixed predictions")
            _check_history(route, result)
            _check_scope(route, result, turns)
            guard = diagnostics.get("bio_guard")
            if route == "s90-engine-guard":
                from s90_lanes.predicate.bio_guard import MODEL_SHA256, POLICY
                if (not isinstance(guard, dict) or guard.get("status") != "RUN"
                        or guard.get("policy") != POLICY or guard.get("model_sha256") != MODEL_SHA256):
                    raise RouteUnavailable("unverified BIO guard")
            elif guard is not None:
                raise RouteUnavailable("unexpected BIO guard")
        output = project(result)
        if route in ENGINE_ROUTES:
            try:
                check_projection(output)
            except (KeyError, ValueError, TypeError) as exc:
                raise RouteUnavailable("invalid engine projection") from exc
        outputs.append(output)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    turns_count = sum(map(len, dialogues))
    performance = {
        "predictor_calls": len(cpu), "cpu_total_ms": round(sum(cpu), 6),
        "cpu_ms_per_turn": round(sum(cpu) / turns_count, 6),
        "wall_total_ms": round(sum(wall), 6), "wall_ms_per_turn": round(sum(wall) / turns_count, 6),
        "dialogues_per_wall_second": round(1000 * len(wall) / sum(wall), 3) if sum(wall) else None,
        "resolve_ms": round(load_ms, 6), "cold_first_call_ms": round(wall[0], 6),
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "runtime_fit_pickle_bytes": _fitted_bytes(predictor, route),
        "cpu_by_length": {name: {"calls": len(values), "p50_ms": _percentile(values, 50),
                                 "p95_ms": _percentile(values, 95)} for name, values in bands.items() if values},
    }
    for percent in (50, 95, 99):
        performance[f"cpu_ms_p{percent}"] = _percentile(cpu, percent)
        performance[f"wall_ms_p{percent}"] = _percentile(wall, percent)
    return dict(status="RUN", outputs=outputs, performance=performance)


def main():
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        try:
            response = measure(**request)
        except RouteUnavailable as exc:
            response = dict(status="NOT_RUN", reason=str(exc))
    json.dump(response, sys.stdout, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
