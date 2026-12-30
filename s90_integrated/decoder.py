"""Route adapters and shadow arbitration for S90 stage 0.

The integrated route keeps one primary output. Shadow routes are run only for
diagnostics. If a shadow agrees or disagrees, a conflict record is emitted,
while the primary event is retained exactly once. Missing experimental assets
are reported as ``NOT_RUN`` and do not silently become predictions.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from .schema import (
    SCHEMA,
    ContractError,
    confidence,
    provenance,
    span_key,
    status_for_event,
    validate_result,
    validate_span,
    validate_turns,
)

ROOT = Path(__file__).resolve().parent.parent
LOCAL_COMMIT = "6395d256c4fc7f3874493d1194accad482e57d39"
EXTERNAL_B_COMMIT = "277113ba3903ecc25a921e8def5dca598d6593d5"
ENGINE_REVISION = "s90-engine-v3"
CONTRAST_ROUTE = "s90-engine-contrast"
MODAL_ROUTE = "s90-engine-modal"
TRANSFER_ROUTES = {"s90-engine-slots": "guard", "s90-engine-transfer": "postposition",
                   CONTRAST_ROUTE: "postposition", MODAL_ROUTE: "postposition"}


class RouteUnavailable(RuntimeError):
    """A route cannot run because the sanitized snapshot lacks an artifact."""


def _predicate_key(value: Any) -> tuple[int, int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    if any(isinstance(x, bool) or not isinstance(x, int) for x in value):
        return None
    return int(value[0]), int(value[1]), int(value[2])


def _normalise_b(raw: dict[str, Any], pools: dict[Any, Any], turns: list[dict[str, str]], *, mode: str) -> dict[str, Any]:
    prov = provenance("external_b", commit=EXTERNAL_B_COMMIT, artifact="baselines/s89_b", mode=mode)
    events: list[dict[str, Any]] = []
    triples: list[dict[str, Any]] = []
    for index, raw_event in enumerate(raw.get("events", [])):
        predicate = validate_span(raw_event.get("predicate"), turns)
        status = status_for_event(raw_event)
        event_conf = confidence(raw_event.get("confidence"))
        arguments: list[dict[str, Any]] = []
        for role, raw_span in sorted((raw_event.get("roles") or {}).items()):
            if role not in {"actor", "theme", "experiencer", "time", "result"}:
                continue
            span = validate_span(raw_span, turns)
            arg = {
                "role": role,
                "span": span,
                "status": status,
                "confidence": event_conf,
                "provenance": dict(prov),
            }
            arguments.append(arg)
            triples.append({"predicate": predicate, "role": role, "span": span,
                            "confidence": event_conf, "provenance": dict(prov)})
        events.append({
            "id": f"external_b:e{index}",
            "predicate": predicate,
            "lemma": str(raw_event.get("lemma", "")),
            "kind": str(raw_event.get("kind", "open")),
            "status": status,
            "confidence": event_conf,
            "source": str(raw_event.get("source", "speaker")),
            "factuality": str(raw_event.get("factuality", "unknown")),
            "arguments": arguments,
            "provenance": dict(prov),
        })

    candidates = []
    for raw_candidate in raw.get("candidates", []):
        predicate = validate_span(raw_candidate.get("predicate"), turns)
        candidates.append({
            "predicate": predicate,
            "evidence": list(raw_candidate.get("evidence") or []),
            "status": "candidate",
            "confidence": confidence(raw_candidate.get("confidence"), 0.0),
            "provenance": dict(prov),
        })

    argument_candidates = []
    for predicate, role_map in (pools or {}).items():
        pkey = _predicate_key(predicate)
        if pkey is None:
            continue
        pspan = validate_span(list(pkey), turns)
        if not isinstance(role_map, dict):
            continue
        for role, spans in role_map.items():
            if role not in {"actor", "theme", "experiencer", "time", "result"} or not isinstance(spans, list):
                continue
            for raw_span in spans:
                try:
                    span = validate_span(raw_span, turns)
                except ContractError:
                    continue
                argument_candidates.append({
                    "predicate": pspan,
                    "role": role,
                    "span": span,
                    "status": "candidate",
                    "confidence": 0.0,
                    "provenance": dict(prov),
                })

    entities = []
    for raw_entity in raw.get("entities", []):
        raw_span = raw_entity.get("span")
        if raw_span is None:
            continue
        try:
            entity_span = validate_span(raw_span, turns)
        except ContractError:
            continue
        entities.append({
            "id": str(raw_entity.get("id", f"external_b:m{len(entities)}")),
            "text": str(raw_entity.get("text", "")),
            "kind": str(raw_entity.get("kind", "thing")),
            "span": entity_span,
            "status": "asserted",
            "confidence": 1.0,
            "provenance": dict(prov),
        })
    return {
        "schema": SCHEMA,
        "events": events,
        "candidates": candidates,
        "argument_candidates": argument_candidates,
        "entities": entities,
        "triples": triples,
        "diagnostics": {
            "route": "external_b",
            "mode": mode,
            "source_commit": EXTERNAL_B_COMMIT,
        },
    }


def _run_external_b(turns: list[dict[str, str]], *, mode: str) -> dict[str, Any]:
    try:
        engine_mod = importlib.import_module("baselines.s89_b.engine")
        ranker_mod = importlib.import_module("baselines.s89_b.ranker")
        model_path = ROOT / "baselines" / "s89_b" / "models" / "B.json"
        ranker = ranker_mod.Ranker.load(model_path)
        raw, pools = engine_mod.Engine(ranker).run(turns)
    except (ImportError, FileNotFoundError, OSError, ValueError) as exc:
        raise RouteUnavailable(f"external_b unavailable: {exc}") from exc
    return validate_result(_normalise_b(raw, pools, turns, mode=mode), turns)


def _run_local_s89(turns: list[dict[str, str]], base_rows: list[dict[str, Any]] | None) -> dict[str, Any]:
    required = [ROOT / "pred89" / "model.json", ROOT / "link87" / "model.json"]
    missing = [str(path.relative_to(ROOT)) for path in required if not path.is_file()]
    if missing:
        raise RouteUnavailable("local_s89 missing sanitized research artifact(s): " + ", ".join(missing))
    try:
        mod = importlib.import_module("joint89.run")
        deps = mod.load_dependencies(ROOT)
        model = mod.JointModel.load(ROOT / "joint89" / "model.json")
        triples, audit = mod.process_dialogue(turns, base_rows or [], deps, model)
    except Exception as exc:
        raise RouteUnavailable(f"local_s89 unavailable: {exc}") from exc
    prov = provenance("local_s89", commit=LOCAL_COMMIT, artifact="pred89+joint89", mode="primary")
    events_by_pred: dict[tuple[int, int, int], dict[str, Any]] = {}
    for tri in triples:
        pred = validate_span(tri["predicate"], turns)
        span = validate_span(tri["span"], turns)
        key = span_key(pred)
        event = events_by_pred.setdefault(key, {
            "id": f"local_s89:e{len(events_by_pred)}", "predicate": pred,
            "lemma": "", "kind": "open", "status": "possible", "confidence": 0.0,
            "source": "speaker", "factuality": "unknown", "arguments": [],
            "provenance": dict(prov),
        })
        event["arguments"].append({"role": tri["role"], "span": span, "status": "possible",
                                   "confidence": confidence(tri.get("confidence")), "provenance": dict(prov)})
        event["confidence"] = max(event["confidence"], confidence(tri.get("confidence")))
    return validate_result({
        "schema": SCHEMA, "events": list(events_by_pred.values()), "candidates": [],
        "argument_candidates": [], "entities": [],
        "triples": [dict(t, provenance=dict(prov)) for t in triples],
        "diagnostics": {"route": "local_s89", "mode": "primary", "audit": audit,
                        "source_commit": LOCAL_COMMIT},
    }, turns)


def _run_s88(turns: list[dict[str, str]], base_rows: list[dict[str, Any]] | None) -> dict[str, Any]:
    missing = [str(path.relative_to(ROOT)) for path in
               (ROOT / "fit88" / "model.json", ROOT / "link87" / "model.json")
               if not path.is_file()]
    if missing:
        raise RouteUnavailable("s88 missing sanitized research artifact(s): " + ", ".join(missing))
    raise RouteUnavailable("s88 adapter is intentionally not activated in stage 0")


def _engine_config(route: str) -> dict[str, Any]:
    """Return a fresh option set shared by routing and read-only host projections."""
    config = {"mode": "candidate"}
    if route == "s90-engine-guard":
        config["bio_guard"] = True
    elif route == "s90-engine-consensus" or route in TRANSFER_ROUTES:
        config.update(state_subjects=True, subject_types=True, segment_consensus=True)
        if route in TRANSFER_ROUTES:
            config["history_transfer"] = TRANSFER_ROUTES[route]
    elif route in ("s90-engine-state", "s90-engine-types"):
        config.update(state_subjects=True, subject_types=route == "s90-engine-types")
    if route in (CONTRAST_ROUTE, MODAL_ROUTE):
        config["contrastive_negation"] = True
    if route == MODAL_ROUTE:
        config["modality"] = "scoped"
    return config


def _run_engine(turns: list[dict[str, str]], *, mode: str, route: str = "s90-engine") -> dict[str, Any]:
    try:
        from s90_lanes.integration.api import analyze_dialogue
    except ImportError as exc:
        raise RouteUnavailable("s90-engine integration facade unavailable") from exc

    config = _engine_config(route)
    result = analyze_dialogue(turns, config=config)
    revision = route + "-v1" if route in (CONTRAST_ROUTE, MODAL_ROUTE) else ENGINE_REVISION
    origin = provenance(route, commit=revision, artifact=result["engine_version"], mode=mode)
    result["provenance"] = origin
    diagnostics = result["diagnostics"]
    diagnostics.update(upstream_route=diagnostics.get("route"), route=origin["route"], mode=mode)
    for collection in ("events", "triples", "candidates", "argument_candidates", "entities"):
        for item in result[collection]:
            for record in (item, *item.get("arguments", [])):
                if "provenance" in record:
                    record["upstream_provenance"] = record["provenance"]
                record["provenance"] = dict(origin)
    return validate_result(result, turns)


def _run_route(route: str, turns: list[dict[str, str]], base_rows: list[dict[str, Any]] | None,
               *, mode: str) -> dict[str, Any]:
    if route in TRANSFER_ROUTES or route in ("s90-engine", "s90-engine-guard", "s90-engine-state", "s90-engine-types", "s90-engine-consensus"):
        return _run_engine(turns, mode=mode, route=route)
    if route == "external_b":
        return _run_external_b(turns, mode=mode)
    if route == "local_s89":
        return _run_local_s89(turns, base_rows)
    if route == "s88":
        return _run_s88(turns, base_rows)
    raise ValueError(f"unknown decoder route {route!r}")


def _event_keys(result: dict[str, Any]) -> set[tuple[Any, ...]]:
    return {(span_key(event["predicate"]), argument["role"], span_key(argument["span"]))
            for event in result["events"] for argument in event.get("arguments", [])}


def _shadow_diagnostics(primary_route: str, primary: dict[str, Any], shadows: list[tuple[str, dict[str, Any] | None, str | None]]) -> dict[str, Any]:
    primary_keys = _event_keys(primary)
    records = []
    for route, result, error in shadows:
        if result is None:
            records.append({"route": route, "status": "NOT_RUN", "reason": error})
            continue
        if result["diagnostics"].get("errors"):
            records.append({"route": route, "status": "NOT_RUN", "reason": "degraded shadow"})
            continue
        shadow_keys = _event_keys(result)
        records.append({
            "route": route,
            "status": "RUN",
            "event_count": len(result["events"]),
            "agreement": len(primary_keys & shadow_keys),
            "primary_only": len(primary_keys - shadow_keys),
            "shadow_only": len(shadow_keys - primary_keys),
            "conflicts": [{"key": list(key), "action": "primary_kept"}
                          for key in sorted(primary_keys ^ shadow_keys, key=str)][:100],
        })
    return {"primary_route": primary_route, "policy": "primary_only_dedupe", "shadows": records}


def decode_dialogue(turns: Any, *, route: str = "s90-integrated",
                    shadow_routes: list[str] | None = None,
                    base_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    clean_turns = validate_turns(turns)
    if route == "s90-integrated":
        primary = _run_external_b(clean_turns, mode="primary")
        shadows: list[tuple[str, dict[str, Any] | None, str | None]] = []
        for shadow_route in shadow_routes or []:
            try:
                shadow = _run_route(shadow_route, clean_turns, base_rows, mode="shadow")
            except (RouteUnavailable, ValueError) as exc:
                shadows.append((shadow_route, None, str(exc)))
            else:
                shadows.append((shadow_route, shadow, None))
        primary["diagnostics"] = dict(primary["diagnostics"])
        primary["diagnostics"]["integration"] = _shadow_diagnostics("external_b", primary, shadows)
        return validate_result(primary, clean_turns)
    return _run_route(route, clean_turns, base_rows, mode="primary")
