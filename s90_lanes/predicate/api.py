"""Public S90 predicate-candidate API."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable

from s90_integrated.schema import ContractError, confidence, validate_span, validate_turns

from .data import load_split
from .model import PredicateModels, evaluate_routes, oracle_metrics, threshold_scan as _threshold_scan

BOUNDARY_ROUTE = "boundary-integrated"
_CANDIDATE_KINDS = frozenset({"explicit", "state", "implicit", "ellipsis", "compound"})


@lru_cache(maxsize=1)
def _models() -> PredicateModels:
    return PredicateModels.train()


def reset_models() -> None:
    from s90_lanes.ranking import coefficients
    from .consensus import _parse
    _models.cache_clear()
    coefficients.cache_clear()
    _parse.cache_clear()


def decode_boundary(turns: list[dict]) -> dict:
    """Decode the integrated boundary lattice with the frozen B search.

    The result includes every proposed UTF-16 span in `candidates` and
    only the winning frames in `events`. No ensemble fitting is required.
    """
    from .boundary import propose_boundary
    from .boundary_predictor import _decode

    return _decode(turns, propose_boundary, BOUNDARY_ROUTE, integrated=True)


def _public_row(turns, span, score, kind, evidence):
    """Project a proposal onto the four fields consumed by the predicate stage."""
    if not isinstance(kind, str) or kind not in _CANDIDATE_KINDS:
        raise ContractError("invalid candidate kind")
    if not isinstance(evidence, (list, tuple)) or not all(isinstance(tag, str) for tag in evidence):
        raise ContractError("expected predicate evidence tags")
    return dict(span=validate_span(span, turns), score=confidence(score),
                kind=kind, evidence=list(evidence))


def _public_rows(turns, rows):
    return [_public_row(turns, row["span"], row["score"], row["kind"], row["evidence"])
            for row in rows]


def _boundary_rows(turns, threshold, limit):
    """Filter the exported lattice only after the causal search has finished."""
    rows = [_public_row(turns, row["predicate"], row["confidence"], row["kind"], row["evidence"])
            for row in decode_boundary(turns)["candidates"]]
    if threshold is not None:
        rows = [row for row in rows if row["score"] >= threshold]
    if limit is not None and len(rows) > limit:
        def priority(i):
            row = rows[i]
            return "fusion:alternative" in row["evidence"], -row["score"], i

        keep = sorted(range(len(rows)), key=priority)[:limit]
        rows = [rows[i] for i in sorted(keep)]
    return rows


def predict_candidates(turns: list[dict], **kw: Any) -> list[dict]:
    """Return UTF-16 span, score, predicate kind and evidence for each proposal.

    Use route='boundary-integrated' for the exact decode_boundary pool. On
    this route threshold and max_candidates filter only the returned view.
    """
    route = str(kw.get("route", "ensemble"))
    threshold = kw.get("threshold")
    if threshold is not None:
        threshold = float(threshold)
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
    max_candidates = kw.get("max_candidates")
    if max_candidates is not None:
        max_candidates = int(max_candidates)
        if max_candidates <= 0:
            raise ValueError("max_candidates must be positive")
    if route == BOUNDARY_ROUTE:
        return _boundary_rows(turns, threshold, max_candidates)
    clean_turns = validate_turns(turns)
    fusion = route == "ensemble" and kw.get("fusion", True)
    if max_candidates is None:
        max_candidates = min(192, max(48, len(clean_turns) * 4)) if fusion else 48
    rows = _models().score(clean_turns, route=route, threshold=threshold, max_candidates=max_candidates)
    # The statistical ensemble is the seed source.  The bounded fusion pass
    # adds open-class and compositional spans while retaining the original
    # proposals and their evidence.  Explicit route ``a``/``b`` calls remain
    # isolated baselines for lane comparisons.
    if fusion:
        from .fusion import fuse
        rows = fuse(clean_turns, rows, limit=max_candidates)
        if kw.get("rerank", False):
            from .rescore import rescore
            rows = list(rescore(clean_turns, rows))
    return _public_rows(clean_turns, rows)


SEGMENT_DECODER = 'rank:segment-empty'


def predict_competition_candidates(turns: list[dict]) -> list[dict]:
    """The pre-segment route, retained for ablation and link-model reproduction."""
    from s90_lanes.ranking import coefficients
    from .competition import compete

    return list(compete(turns, predict_candidates(turns), coefficients('competition')))


def _ranked_pool(turns, *, segment_model=None):
    from s90_lanes.ranking import coefficients
    from .competition import compete
    from .segments import rerank

    pool = predict_candidates(turns)
    # Ranking may change scores and evidence only. Snapshot the anchors before
    # competition because the rankers can share mutable span lists with pool.
    anchors = [(tuple(row["span"]), row["kind"]) for row in pool]
    reference = list(compete(turns, pool, coefficients('competition')))
    model = coefficients('segments') if segment_model is None else segment_model
    ranked = _public_rows(turns, rerank(turns, pool, reference, model, policy='empty'))
    if [(tuple(row["span"]), row["kind"]) for row in ranked] != anchors:
        raise ContractError("predicate ranking changed proposal spans or kinds")
    return pool, ranked


def predict_engine_candidates(turns: list[dict], *, refine_frames=True) -> list[dict]:
    """Publish the engine's final boundary decisions on the original spans and kinds."""
    ranked = _ranked_pool(turns)[1]
    if not refine_frames:
        return ranked
    from s90_lanes.integration.boundaries import _refine_boundaries

    return _refine_boundaries(turns, ranked)


def predict_consensus_candidates(turns: list[dict]) -> list[dict]:
    from .consensus import load_models, vote

    models = load_models()
    pool, ranked = _ranked_pool(turns, segment_model=models[0])
    return vote(turns, pool, ranked, models)


def predict_guarded_candidates(turns: list[dict]) -> tuple[list[dict], dict]:
    """Reuse the same raw lattice for the segment and optional sequence decisions."""
    from .bio_guard import MODEL_SHA256, guard, load_model

    pool, ranked = _ranked_pool(turns)
    candidates, info = guard(turns, pool, ranked, load_model())
    return candidates, dict(info, model_sha256=MODEL_SHA256)


def evaluate_dev(models: PredicateModels | None = None) -> dict[str, dict[str, float]]:
    return evaluate_routes(models or _models())


def oracle_recall(rows: list[dict] | None = None, models: PredicateModels | None = None) -> dict[str, dict[str, float]]:
    return oracle_metrics(models or _models(), rows or load_split("dev"))


def threshold_scan(
    rows: list[dict] | None = None,
    *,
    route: str = "ensemble",
    thresholds: Iterable[float] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
    models: PredicateModels | None = None,
) -> list[dict[str, float]]:
    return _threshold_scan(models or _models(), rows or load_split("dev"), route, thresholds)
