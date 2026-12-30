#!/usr/bin/env python3
"""joint89: causal joint predicate competition and dual-role decoding.

Usage:
    python -B joint89/run.py --input FILE --base FILE --output FILE
        --sidecar FILE --candidates FILE [--model FILE]

Input JSONL rows contain only turns (speaker/text). Base JSONL rows are the
event87/predict.py triples. Output rows are standard triples
(predicate/role/span/confidence, UTF-16 half-open spans). The sidecar carries
event87 turn judgments, attribution87 annotations and factual commitment; it
never duplicates raw dialogue text. The candidates JSONL records every
predicate actually offered to the decoder (base plus pred89 proposals), never
the final prediction or gold labels.

At runtime the project root, link87, mention88 and pred89 directories are
placed on sys.path and pred89.propose.propose supplies extra predicate
candidates per turn using only the causal prefix. mention88.mentions.augment
is called with the unchanged output of link87/core.py build_slot_candidates.
Runtime is stdlib-only.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
MAX_EXTRA_PREDICATES = 24


class DependencyError(RuntimeError):
    """A required project-local runtime dependency is missing or unusable."""


DEFAULT_JOINT = {
    "m88_fallback_weight": 0.65,
    "m88_weights": {
        "m88_salience": 0.16,
        "m88_prior_role_exact": 0.55,
        "m88_query_head_match": 0.35,
        "m88_current_char_overlap": 0.30,
        "m88_entity_suffix": 0.15,
        "m88_parenthetical_branch": 0.10,
        "m88_title_alias": 0.15,
        "m88_before_verb": 0.10,
        "m88_current_actor_pronoun": 0.10,
        "m88_current_theme_pronoun": 0.10,
        "m88_turn_distance": -0.08,
        "m88_surface_chars": -0.004,
    },
    "m88_bias": 0.0,
    "attribution_threshold_add": {
        "asserted": 0.0,
        "not_asserted": 0.04,
        "unknown": 0.08,
    },
    "attribution_confidence_factor": {
        "asserted": 1.0,
        "not_asserted": 0.65,
        "unknown": 0.55,
    },
    "pred_weight": 0.6,
    "base_pred_bonus": 0.25,
    "pred_min_prob": 0.2,
    "history_conflict_margin": 0.5,
    "double_role_bonus": 0.15,
    "max_options_per_role": 8,
    "reject_unresolved_anaphora": True,
}


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def linear_score(weights: list, features: list, values: dict) -> float:
    total = 0.0
    for name, weight in zip(features, weights):
        value = values.get(name)
        if isinstance(value, bool):
            value = float(value)
        if isinstance(value, (int, float)) and math.isfinite(float(value)) and value:
            total += weight * float(value)
    return total


class JointModel:
    """Link/accept/predicate heads plus joint89 competition settings."""

    def __init__(self, data: dict):
        if not isinstance(data, dict):
            raise ValueError("joint89 model must be a JSON object")
        try:
            self.link_features = list(data["link"]["features"])
            self.link_weights = [float(x) for x in data["link"]["weights"]]
            self.link_bias = float(data["link"].get("bias", 0.0))
            self.accept_features = list(data["accept"]["features"])
            self.accept_weights = [float(x) for x in data["accept"]["weights"]]
            self.accept_bias = float(data["accept"].get("bias", 0.0))
            self.accept_threshold = float(data["accept_threshold"])
            pr = data["predicate_recovery"]
            self.pred_features = list(pr["features"])
            self.pred_weights = [float(x) for x in pr["weights"]]
            self.pred_bias = float(pr.get("bias", 0.0))
            self.pred_threshold = float(pr["threshold"])
            self.recover_empty = bool(data.get("recover_empty", False))
            self.recover_partial = bool(data.get("recover_partial", False))
            self.recover_partial_threshold = float(data.get("recover_partial_threshold", 0.92))
            self.max_recovered_per_turn = int(data.get("max_recovered_per_turn", 2))
            self.recovered_accept_threshold = float(data.get("recovered_accept_threshold", 0.30))
            self.base_retain_margin = float(data.get("base_retain_margin", 0.5))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"bad joint89/link87 model data: {exc}") from exc
        if len(self.link_features) != len(self.link_weights):
            raise ValueError("link feature/weight mismatch")
        if len(self.accept_features) != len(self.accept_weights):
            raise ValueError("accept feature/weight mismatch")
        if len(self.pred_features) != len(self.pred_weights):
            raise ValueError("predicate feature/weight mismatch")
        if not 0.0 < self.accept_threshold < 1.0:
            raise ValueError("bad accept threshold")
        if not 0.0 < self.pred_threshold < 1.0:
            raise ValueError("bad predicate threshold")
        if not all(math.isfinite(x) for x in (
                *self.link_weights, *self.accept_weights, *self.pred_weights,
                self.link_bias, self.accept_bias, self.pred_bias)):
            raise ValueError("non-finite model parameter")

        joint = copy.deepcopy(DEFAULT_JOINT)
        raw_joint = data.get("joint", {})
        if not isinstance(raw_joint, dict):
            raise ValueError("model joint section must be an object")
        for key, value in raw_joint.items():
            if key == "m88_weights":
                joint[key] = value
            elif isinstance(value, dict) and isinstance(joint.get(key), dict):
                merged = dict(joint[key])
                merged.update(value)
                joint[key] = merged
            else:
                joint[key] = value
        fallback = _finite(joint.get("m88_fallback_weight"))
        bias = _finite(joint.get("m88_bias", 0.0))
        if fallback is None or bias is None:
            raise ValueError("bad joint m88 parameter")
        weights_raw = joint.get("m88_weights", {})
        if not isinstance(weights_raw, dict):
            raise ValueError("joint m88_weights must be an object")
        m88_weights = {}
        for key, value in weights_raw.items():
            number = _finite(value)
            if not isinstance(key, str) or not key.startswith("m88_") or number is None:
                raise ValueError(f"bad m88 weight for {key!r}")
            m88_weights[key] = number
        add = {}
        raw_add = joint.get("attribution_threshold_add", {})
        if not isinstance(raw_add, dict):
            raise ValueError("attribution_threshold_add must be an object")
        for key in ("asserted", "not_asserted", "unknown"):
            number = _finite(raw_add.get(key, 0.0))
            if number is None:
                raise ValueError(f"bad attribution threshold add for {key}")
            add[key] = number
        factor = {}
        raw_factor = joint.get("attribution_confidence_factor", {})
        if not isinstance(raw_factor, dict):
            raise ValueError("attribution_confidence_factor must be an object")
        for key in ("asserted", "not_asserted", "unknown"):
            number = _finite(raw_factor.get(key, 1.0))
            if number is None or number < 0.0:
                raise ValueError(f"bad attribution confidence factor for {key}")
            factor[key] = number
        pred_weight = _finite(joint.get("pred_weight"))
        base_pred_bonus = _finite(joint.get("base_pred_bonus"))
        pred_min_prob = _finite(joint.get("pred_min_prob"))
        history_conflict_margin = _finite(joint.get("history_conflict_margin"))
        double_role_bonus = _finite(joint.get("double_role_bonus"))
        if any(x is None for x in (pred_weight, base_pred_bonus, pred_min_prob,
                                   history_conflict_margin, double_role_bonus)):
            raise ValueError("bad joint predicate/scoring parameter")
        if not 0.0 <= pred_min_prob <= 1.0:
            raise ValueError("pred_min_prob must be in [0, 1]")
        if history_conflict_margin < 0.0:
            raise ValueError("history_conflict_margin must be >= 0")
        max_opt = joint.get("max_options_per_role")
        if isinstance(max_opt, bool) or not isinstance(max_opt, int) or max_opt < 1:
            raise ValueError("bad joint max_options_per_role")
        self.m88_fallback_weight = fallback
        self.m88_bias = bias
        self.m88_weights = m88_weights
        self.attribution_threshold_add = add
        self.attribution_confidence_factor = factor
        self.pred_weight = float(pred_weight)
        self.base_pred_bonus = float(base_pred_bonus)
        self.pred_min_prob = float(pred_min_prob)
        self.history_conflict_margin = float(history_conflict_margin)
        self.double_role_bonus = float(double_role_bonus)
        self.max_options_per_role = int(max_opt)
        self.reject_unresolved_anaphora = bool(joint.get("reject_unresolved_anaphora", True))
        self.joint = {
            "m88_fallback_weight": fallback,
            "m88_bias": bias,
            "m88_weights": dict(m88_weights),
            "attribution_threshold_add": dict(add),
            "attribution_confidence_factor": dict(factor),
            "pred_weight": self.pred_weight,
            "base_pred_bonus": self.base_pred_bonus,
            "pred_min_prob": self.pred_min_prob,
            "history_conflict_margin": self.history_conflict_margin,
            "double_role_bonus": self.double_role_bonus,
            "max_options_per_role": self.max_options_per_role,
            "reject_unresolved_anaphora": self.reject_unresolved_anaphora,
        }

    @classmethod
    def load(cls, path) -> "JointModel":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"joint89 model missing: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load joint89 model {path}: {exc}") from exc
        return cls(data)


def _default_model_path() -> Path:
    local = HERE / "model.json"
    if local.is_file():
        return local
    fit = PROJECT_ROOT / "fit88" / "model.json"
    if fit.is_file():
        return fit
    return PROJECT_ROOT / "link87" / "model.json"


def _load_module(name: str, path: Path):
    import importlib.util

    if not path.is_file():
        raise DependencyError(f"required dependency file missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DependencyError(f"cannot load dependency module: {path}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses (attribution87) looks up the defining module in sys.modules.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(name, None)
        raise DependencyError(f"failed to load dependency {path}: {exc}") from exc
    return module


def load_dependencies(root=None, propose_override=None, augment_override=None):
    """Load project-local pred89, link87, mention88, attribution87, event87.

    With no override the real pred89/propose.py and mention88/mentions.py are
    mandatory and imported from sys.path; missing files raise DependencyError
    naming pred89 or mention88 explicitly.
    """
    root = Path(root) if root is not None else PROJECT_ROOT
    pred_dir = root / "pred89"
    propose_file = pred_dir / "propose.py"
    if propose_override is None and not propose_file.is_file():
        raise DependencyError(
            f"missing pred89/propose.py (pred89.propose.propose dependency) under {root}")
    link_dir = root / "link87"
    mention_dir = root / "mention88"
    core_file = link_dir / "core.py"
    if augment_override is None and not (mention_dir / "mentions.py").is_file():
        raise DependencyError(
            f"missing mention88/mentions.py (mentions.augment dependency) under {root}")
    if not core_file.is_file():
        raise DependencyError(
            f"missing link87/core.py under {root}; slot candidates cannot be built")
    attr_file = root / "attribution87" / "annotate.py"
    judg_file = root / "event87" / "judgment.py"
    if not attr_file.is_file():
        raise DependencyError(f"missing attribution87/annotate.py under {root}")
    if not judg_file.is_file():
        raise DependencyError(f"missing event87/judgment.py under {root}")

    for path in (str(pred_dir), str(mention_dir), str(link_dir), str(root)):
        while path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)

    cached = sys.modules.get("core")
    if cached is not None:
        cached_file = getattr(cached, "__file__", None)
        try:
            same = cached_file and Path(cached_file).resolve() == core_file.resolve()
        except OSError:
            same = False
        if not same:
            del sys.modules["core"]
    try:
        import core as core_mod
    except Exception as exc:
        raise DependencyError(f"failed to import link87 core from {link_dir}: {exc}") from exc

    attribution_mod = _load_module("joint89_attribution87_annotate", attr_file)
    judgment_mod = _load_module("joint89_event87_judgment", judg_file)

    if augment_override is not None:
        augment_fn = augment_override
    else:
        cached_m = sys.modules.get("mentions")
        if cached_m is not None:
            cached_file = getattr(cached_m, "__file__", None)
            try:
                same = cached_file and Path(cached_file).resolve().parent == mention_dir.resolve()
            except OSError:
                same = False
            if not same:
                del sys.modules["mentions"]
        try:
            from mentions import augment as augment_fn
        except Exception as exc:
            raise DependencyError(
                f"failed to import mention88 mentions.augment from {mention_dir}: {exc}") from exc
        if not callable(augment_fn):
            raise DependencyError("mention88 mentions.augment is not callable")

    if propose_override is not None:
        propose_fn = propose_override
    else:
        cached_p = sys.modules.get("pred89")
        if cached_p is not None:
            cp_file = getattr(cached_p, "__file__", None)
            try:
                same_p = cp_file and Path(cp_file).resolve().parent == pred_dir.resolve()
            except OSError:
                same_p = False
            if not same_p:
                for name in [k for k in list(sys.modules)
                             if k == "pred89" or k.startswith("pred89.")]:
                    sys.modules.pop(name, None)
        try:
            import importlib
            module = importlib.import_module("pred89.propose")
            propose_fn = getattr(module, "propose")
        except Exception as exc:
            raise DependencyError(
                f"failed to import pred89.propose.propose from {root}: {exc}") from exc
        if not callable(propose_fn):
            raise DependencyError("pred89.propose.propose is not callable")

    return SimpleNamespace(
        project_root=root, core=core_mod, augment=augment_fn,
        attribution=attribution_mod, judgment=judgment_mod, propose=propose_fn,
        link87_dir=link_dir, mention88_dir=mention_dir, pred89_dir=pred_dir,
    )


def _extract_pred(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    out = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, int):
            return None
        out.append(x)
    return out


def _proposal(item):
    """Accept pred89, stage and semantic proposals without importing the S90 stack."""
    if not isinstance(item, dict) or "role" in item:
        return None
    predicate = _extract_pred(item.get("predicate", item.get("span")))
    if predicate is None or ("span" in item and _extract_pred(item["span"]) != predicate):
        return None
    scores = [item[k] for k in ("prob", "score", "confidence") if k in item]
    if not scores or any(type(s) not in (int, float) or not 0 <= s <= 1 or s != scores[0]
                         for s in scores):
        return None
    return predicate, float(scores[0])


class _AttributionIndex(dict):
    """JSON object with turn:start:end keys and legacy tuple lookup."""

    @staticmethod
    def _key(key):
        if isinstance(key, (tuple, list)):
            return ":".join(map(str, key))
        return key

    def __getitem__(self, key):
        return super().__getitem__(self._key(key))

    def __contains__(self, key):
        return super().__contains__(self._key(key))

    def get(self, key, default=None):
        return super().get(self._key(key), default)

    def record(self, predicate, attribution):
        # Attribution87 analyzes a single utterance. Only the integrated audit
        # needs dialogue coordinates. Leave the original CLI sidecar untouched.
        evidence = []
        for cue in attribution.get("evidence") or []:
            span = cue.get("span") if isinstance(cue, dict) else None
            if isinstance(span, (list, tuple)):
                cue = dict(cue, span=[predicate[0], *span] if len(span) == 2 else list(span))
            evidence.append(cue)
        self[self._key(predicate)] = dict(attribution, predicate=list(predicate), evidence=evidence)


def _causal_base_rows(base_rows, pred_turn: int) -> list:
    out = []
    if not isinstance(base_rows, list):
        return out
    for tr in base_rows:
        if not isinstance(tr, dict):
            continue
        pr = _extract_pred(tr.get("predicate"))
        sp = _extract_pred(tr.get("span"))
        if pr is None or sp is None:
            continue
        if pr[0] > pred_turn or sp[0] > pr[0]:
            continue
        out.append(dict(tr, predicate=pr, span=sp))
    return out


_CAND_DEFAULTS = {
    "from_base": 0.0, "role_actor": 0.0, "role_theme": 0.0,
    "base_conf": 0.0, "base_source": 0.0, "score": 0.0,
    "source_score": 0.0, "clause_initial": 0.0, "is_history": 0.0,
    "is_current": 0.0, "is_pronoun_proposal": 0.0,
}


def _normalize_cand(raw_cand, base_cand=None):
    if not isinstance(raw_cand, dict):
        return None
    span = raw_cand.get("span")
    if isinstance(span, tuple):
        span = list(span)
    if not isinstance(span, list) or len(span) != 3:
        return None
    ints = []
    for x in span:
        if isinstance(x, bool) or not isinstance(x, int):
            return None
        ints.append(x)
    cand = copy.deepcopy(raw_cand)
    cand["span"] = ints
    kinds = cand.get("kinds")
    if isinstance(kinds, (set, frozenset, list, tuple)):
        cand["kinds"] = {str(k) for k in kinds if isinstance(k, str)}
    elif isinstance(kinds, str):
        cand["kinds"] = {kinds}
    else:
        cand["kinds"] = set()
    for key, default in _CAND_DEFAULTS.items():
        number = _finite(cand.get(key))
        if number is None:
            if base_cand is not None:
                inherited = _finite(base_cand.get(key))
                number = inherited if inherited is not None else default
            else:
                number = default
        cand[key] = float(number)
    for key in list(cand):
        if key.startswith("m88_"):
            number = _finite(cand[key])
            if number is None:
                del cand[key]
            else:
                cand[key] = float(number)
    return cand


def _merge_m88(target: dict, source: dict) -> None:
    target_kinds = target.setdefault("kinds", set())
    source_kinds = source.get("kinds")
    if isinstance(source_kinds, (set, frozenset, list, tuple)):
        target_kinds.update(str(k) for k in source_kinds if isinstance(k, str))
    for key, value in source.items():
        if not key.startswith("m88_"):
            continue
        number = _finite(value)
        if number is None:
            continue
        old = _finite(target.get(key))
        if old is None or number > old:
            target[key] = float(number)


def _complete_ctx(ctx, turns, pred, role, recovered, base_conf, deps):
    if isinstance(ctx, dict):
        out = dict(ctx)
    else:
        out = {}
    out.setdefault("pred", list(pred))
    out.setdefault("role", role)
    out.setdefault("pred_turn", pred[0])
    if not isinstance(out.get("turns"), list):
        out["turns"] = turns
    if "current_speaker" not in out:
        out["current_speaker"] = turns[pred[0]].get("speaker", "")
    out.setdefault("base_span", None)
    out.setdefault("query_span", None)
    out.setdefault("base_surf", "")
    if "base_type" not in out:
        base_type = "missing"
        if out.get("base_surf") and hasattr(deps.core, "mention_type"):
            try:
                base_type = deps.core.mention_type(out["base_surf"])
            except Exception:
                base_type = "explicit"
        out["base_type"] = base_type
    number = _finite(out.get("base_conf"))
    if number is None:
        number = _finite(base_conf) if base_conf is not None else 0.0
        out["base_conf"] = float(number if number is not None else 0.0)
    if "has_base_slot" not in out:
        out["has_base_slot"] = out.get("base_span") is not None
    if "recovered" not in out:
        out["recovered"] = bool(recovered)
    return out


def _normalize_augment_return(raw_out, turns, pred_turn, deps, base_conf, recovered):
    if not isinstance(raw_out, list):
        raise TypeError("mention88 augment must return a complete list of candidates")
    ordered = {}
    future_dropped = 0
    invalid_dropped = 0
    duplicates_merged = 0
    for raw in raw_out:
        if not isinstance(raw, dict):
            invalid_dropped += 1
            continue
        raw_cand = raw.get("cand")
        if isinstance(raw_cand, dict):
            sp = _extract_pred(raw_cand.get("span"))
            if sp is not None and sp[0] > pred_turn:
                future_dropped += 1
                continue
        cand = _normalize_cand(raw_cand)
        if cand is None:
            invalid_dropped += 1
            continue
        span = cand["span"]
        if not deps.core.valid_span(turns, span):
            invalid_dropped += 1
            continue
        if span[0] > pred_turn:
            future_dropped += 1
            continue
        ctx = raw.get("ctx")
        key = tuple(span)
        if key in ordered:
            _merge_m88(ordered[key]["cand"], cand)
            duplicates_merged += 1
            continue
        ordered[key] = {"cand": cand, "ctx": ctx}
    return list(ordered.values()), future_dropped, invalid_dropped, duplicates_merged


def _m88_bonus(cand: dict, model: JointModel) -> float:
    values = {}
    for key, value in cand.items():
        if key.startswith("m88_"):
            number = _finite(value)
            if number is not None:
                values[key] = number
    bonus = float(model.m88_bias)
    if model.m88_weights:
        for key, weight in model.m88_weights.items():
            if key in values:
                bonus += weight * values[key]
        unlisted = [v for k, v in values.items() if k not in model.m88_weights]
        if unlisted:
            bonus += model.m88_fallback_weight * max(0.0, max(unlisted)) * 0.25
    elif values:
        bonus += model.m88_fallback_weight * max(0.0, max(values.values()))
    return max(-6.0, min(6.0, bonus))


def _attribution_for_pred(turns, pred, deps) -> dict:
    text = turns[pred[0]]["text"]
    result = deps.attribution.analyze_text(text, [list(pred)])
    if isinstance(result, list) and result and isinstance(result[0], dict):
        return result[0]
    if isinstance(result, dict):
        return result
    return {"polarity": "unknown", "modality": "unknown", "source": "unknown",
            "factual_commitment": "unknown", "evidence": []}


def _commitment(attr: dict) -> str:
    commit = attr.get("factual_commitment") if isinstance(attr, dict) else None
    return commit if commit in ("asserted", "not_asserted", "unknown") else "unknown"


def _choose_candidate(scored: list, base_span) -> int:
    return max(range(len(scored)), key=lambda i: (
        scored[i]["logit"],
        1.0 if scored[i]["cand"]["span"] == base_span else 0.0,
        len(scored[i]["cand"]["span"]),
        -i,
    ))


def _overlaps_pred(a: list, b: list) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _build_role_pool(turns, causal_base, pred, role, deps, model,
                     recovered=False, base_conf=None, pred_meta=None):
    audit = {"m88_bonus": 0.0, "future_candidates_dropped": 0,
             "invalid_candidates_dropped": 0, "duplicates_merged": 0,
             "missing_originals_restored": 0}
    build = (deps.core.slot_builder(deps.core) if hasattr(deps.core, "slot_builder")
             else deps.core.build_slot_candidates)
    items = build(
        turns, causal_base, pred, role, base_conf=base_conf, recovered=recovered)
    if not isinstance(items, list):
        raise TypeError("link87 build_slot_candidates must return a list")
    original_items = items
    raw_out = deps.augment(turns, causal_base, list(pred), role, original_items)
    norm, fdrop, idrop, dmerge = _normalize_augment_return(
        raw_out, turns, pred[0], deps, base_conf, recovered)
    audit["future_candidates_dropped"] = fdrop
    audit["invalid_candidates_dropped"] = idrop
    audit["duplicates_merged"] = dmerge

    present = {tuple(it["cand"]["span"]) for it in norm}
    missing = 0
    for raw in original_items:
        if not isinstance(raw, dict) or not isinstance(raw.get("cand"), dict):
            continue
        cand = _normalize_cand(raw.get("cand"))
        if cand is None:
            continue
        sp = cand["span"]
        if sp[0] > pred[0] or not deps.core.valid_span(turns, sp):
            continue
        key = tuple(sp)
        if key in present:
            continue
        ctx = _complete_ctx(raw.get("ctx"), turns, pred, role, recovered, base_conf, deps)
        norm.append({"cand": cand, "ctx": ctx})
        present.add(key)
        missing += 1
    audit["missing_originals_restored"] = missing

    for it in norm:
        it["ctx"] = _complete_ctx(it.get("ctx"), turns, pred, role, recovered, base_conf, deps)

    scored = []
    for it in norm:
        try:
            lf = deps.core.featurize_link(it)
        except Exception as exc:
            raise RuntimeError(f"link87 featurize_link failed: {exc}") from exc
        if not isinstance(lf, dict):
            lf = {}
        base_logit = model.link_bias + linear_score(model.link_weights, model.link_features, lf)
        bonus = _m88_bonus(it["cand"], model)
        logit = base_logit + bonus
        scored.append({"cand": it["cand"], "ctx": it["ctx"], "logit": logit,
                       "prob": sigmoid(logit), "m88_bonus": bonus})
    return scored, audit


def _decode_frame(turns, causal_base, pred, deps, model, is_base, pred_prob, pred_meta):
    audit = {
        "future_candidates_dropped": 0,
        "invalid_candidates_dropped": 0,
        "duplicates_merged": 0,
        "missing_originals_restored": 0,
        "m88_bonus": 0.0,
        "rejected": 0,
        "rejected_no_evidence": 0,
        "changed_span": 0,
        "linked_history": 0,
        "accept_probs": [],
        "anaphora_rejected": 0,
        "history_conflicts": 0,
    }
    pred = list(pred)
    attr = _attribution_for_pred(turns, pred, deps)
    audit["attribution"] = attr
    commit = _commitment(attr)
    recovered = not is_base
    pool_conf = None if is_base else 0.60

    role_scored = {}
    for role in ("actor", "theme"):
        scored, ra = _build_role_pool(
            turns, causal_base, pred, role, deps, model,
            recovered=recovered, base_conf=pool_conf, pred_meta=pred_meta)
        for key in ("future_candidates_dropped", "invalid_candidates_dropped",
                    "duplicates_merged", "missing_originals_restored"):
            audit[key] += int(ra.get(key, 0))
        audit["m88_bonus"] = max(audit["m88_bonus"], float(ra.get("m88_bonus", 0.0) or 0.0))
        role_scored[role] = scored

    pair_indices = {}
    for role in ("actor", "theme"):
        scored = role_scored[role]
        if not scored:
            pair_indices[role] = []
            continue
        ctx0 = scored[0]["ctx"]
        base_span = _extract_pred(ctx0.get("base_span"))
        base_type = ctx0.get("base_type")
        order = sorted(range(len(scored)), key=lambda i: (
            -scored[i]["logit"],
            0 if (base_span is not None and scored[i]["cand"]["span"] == base_span) else 1,
            -len(scored[i]["cand"]["span"]),
            i,
        ))
        forced = None
        if base_span is not None and base_type not in ("third_person", "thing_pronoun"):
            base_idx = next((i for i, x in enumerate(scored)
                             if x["cand"]["span"] == base_span), None)
            if base_idx is not None:
                base_logit = float(scored[base_idx]["logit"])
                hist_comp = any(
                    i != base_idx and x["cand"].get("is_history")
                    and float(x["logit"]) > base_logit + 1e-9
                    for i, x in enumerate(scored))
                if hist_comp:
                    audit["history_conflicts"] += 1
                bi = _choose_candidate(scored, base_span)
                if (bi != base_idx
                        and float(scored[bi]["logit"]) - base_logit < model.history_conflict_margin):
                    forced = base_idx
        pair_indices[role] = [forced] if forced is not None else order[:model.max_options_per_role]

    a_scored = role_scored["actor"]
    t_scored = role_scored["theme"]
    a_pool = pair_indices["actor"]
    t_pool = pair_indices["theme"]
    chosen = {}
    if a_pool and t_pool:
        best = None
        for pa, ia in enumerate(a_pool):
            sa = a_scored[ia]["cand"]["span"]
            for pt, it in enumerate(t_pool):
                st = t_scored[it]["cand"]["span"]
                if sa == st:
                    continue
                score = (float(a_scored[ia]["logit"])
                         + float(t_scored[it]["logit"])
                         + model.double_role_bonus)
                key = (score, float(a_scored[ia]["logit"]),
                       float(t_scored[it]["logit"]), -pa, -pt)
                if best is None or key > best[0]:
                    best = (key, ia, it)
        if best is not None:
            chosen = {"actor": best[1], "theme": best[2]}
        else:
            singles = [("actor", a_pool[0]), ("theme", t_pool[0])]
            role, idx = max(singles, key=lambda r: (
                float(role_scored[r[0]][r[1]]["logit"]),
                1 if r[0] == "actor" else 0,
            ))
            chosen = {role: idx}
    elif a_pool:
        chosen = {"actor": a_pool[0]}
    elif t_pool:
        chosen = {"theme": t_pool[0]}
    else:
        return [], audit

    for role, idx in chosen.items():
        item = role_scored[role][idx]
        ctx = item["ctx"]
        placeholder = _extract_pred(ctx.get("base_span"))
        if placeholder is None:
            placeholder = _extract_pred(ctx.get("query_span"))
        btype = ctx.get("base_type")
        if (model.reject_unresolved_anaphora and placeholder is not None
                and btype in ("third_person", "thing_pronoun")
                and item["cand"]["span"] == placeholder):
            audit["anaphora_rejected"] += 1
            return [], audit

    out_triples = []
    for role, idx in chosen.items():
        scored = role_scored[role]
        best = scored[idx]
        ctx = best["ctx"]
        try:
            accf = deps.core.featurize_accept(ctx, scored, idx, pred_meta=pred_meta)
        except Exception as exc:
            raise RuntimeError(f"link87 featurize_accept failed: {exc}") from exc
        if not isinstance(accf, dict):
            accf = {}
        accept_logit = model.accept_bias + linear_score(
            model.accept_weights, model.accept_features, accf)
        accept_prob = sigmoid(accept_logit)
        audit["accept_probs"].append(float(accept_prob))
        threshold = model.recovered_accept_threshold if recovered else model.accept_threshold
        threshold = min(0.9999, max(0.0, threshold + model.attribution_threshold_add.get(commit, 0.0)))

        base_span = _extract_pred(ctx.get("base_span"))
        best_kinds = set(best["cand"].get("kinds", set()))
        independent = best_kinds - {"base_slot", "base_mention"}
        if not independent:
            m88_positive = any(
                str(key).startswith("m88_") and (_finite(value) or 0.0) > 0.0
                for key, value in best["cand"].items())
            if m88_positive and (best["cand"].get("is_history")
                                 or best["cand"]["span"] != base_span):
                independent = {"m88_evidence"}
        if not recovered and ctx.get("has_base_slot") and not independent:
            audit["rejected"] += 1
            audit["rejected_no_evidence"] += 1
            continue
        if accept_prob < threshold:
            audit["rejected"] += 1
            continue

        span = list(best["cand"]["span"])
        if base_span is not None and span == base_span:
            conf = float(ctx.get("base_conf", 0.0) or 0.0)
        else:
            if ctx.get("has_base_slot"):
                hyp = float(ctx.get("base_conf", 0.5) or 0.5)
            elif recovered:
                hyp = max(0.25, float(pred_prob) if pred_prob is not None else 0.55)
            else:
                hyp = 0.55
            conf = hyp * max(0.35, float(best["prob"]))
            if recovered or not ctx.get("has_base_slot"):
                conf *= accept_prob
        if recovered and pred_prob is not None:
            conf *= max(0.0, min(1.0, float(pred_prob)))
        attr_factor = model.attribution_confidence_factor.get(commit, 1.0)
        conf = max(0.0, min(1.0, conf * attr_factor))
        out_triples.append({
            "predicate": list(pred),
            "role": role,
            "span": span,
            "confidence": round(conf, 6),
        })
        if base_span is None or span != base_span:
            audit["changed_span"] += 1
        if best["cand"].get("is_history") and (base_span is None or span != base_span):
            audit["linked_history"] += 1
        audit["m88_bonus"] = max(audit["m88_bonus"], float(best["m88_bonus"]))
    return out_triples, audit


def process_dialogue(turns: list, base_rows: list, deps, model: JointModel):
    """Return actor/theme triples and a JSON-safe audit for causal joint decoding.

    The proposer may emit predicate/prob, span/score or predicate/confidence.
    Multiple aliases must agree. All spans use half-open UTF-16 coordinates.
    """
    kept = {}
    audit = {
        "base": len(base_rows) if isinstance(base_rows, list) else 0,
        "kept": 0, "rejected": 0, "changed_span": 0, "linked_history": 0,
        "recovered_predicates": 0, "recovered_slots": 0,
        "rejected_no_evidence": 0,
        "future_candidates_dropped": 0,
        "invalid_candidates_dropped": 0,
        "duplicates_merged": 0,
        "m88_bonus": 0.0,
        "attribution_by_predicate": _AttributionIndex(),
        "accept_probs": [],
        "predicate_probs": [],
        "predicates": [],
        "predicate_conflicts": 0,
        "history_conflicts": 0,
        "anaphora_rejected": 0,
        "empty_decisions": 0,
    }
    offered = set()
    base_list = base_rows if isinstance(base_rows, list) else []

    for ti in range(len(turns)):
        causal_turns = list(turns[:ti + 1])
        causal_base = _causal_base_rows(base_list, ti)
        base_preds = {}
        for tr in causal_base:
            if not isinstance(tr, dict):
                continue
            if tr.get("role") not in ("actor", "theme"):
                continue
            p = _extract_pred(tr.get("predicate"))
            sp = _extract_pred(tr.get("span"))
            if p is None or sp is None or p[0] != ti:
                continue
            if not deps.core.valid_span(causal_turns, p) or not deps.core.valid_span(causal_turns, sp):
                continue
            conf = _finite(tr.get("confidence", 0.5))
            if conf is None:
                conf = 0.5
            conf = max(0.0, min(1.0, float(conf)))
            key = tuple(p)
            if key not in base_preds or conf > base_preds[key]:
                base_preds[key] = conf
        for key in base_preds:
            offered.add(key)

        raw_props = deps.propose(causal_turns, ti, causal_base)
        if raw_props is None:
            raw_props = []
        if not isinstance(raw_props, list):
            raise TypeError("pred89.propose must return a list of dictionaries")
        valid_props = []
        for item in raw_props:
            if len(valid_props) >= MAX_EXTRA_PREDICATES:
                break
            proposal = _proposal(item)
            if proposal is None:
                continue
            p = proposal[0]
            if p[0] != ti or not deps.core.valid_span(causal_turns, p):
                continue
            valid_props.append(proposal)
            offered.add(tuple(p))
        offered_for_turn = bool(base_preds) or bool(valid_props)

        options = []
        option_map = {}
        for pkey, conf in base_preds.items():
            opt = {
                "predicate": list(pkey), "prob": conf, "is_base": True,
                "score": model.pred_weight * conf + model.base_pred_bonus,
                "order": len(options),
            }
            options.append(opt)
            option_map[pkey] = opt
        for p, prob in valid_props:
            key = tuple(p)
            if key in option_map:
                opt = option_map[key]
                if not opt["is_base"] and prob > opt["prob"]:
                    opt["prob"] = prob
                    opt["score"] = model.pred_weight * prob
                continue
            if prob < model.pred_min_prob:
                continue
            opt = {
                "predicate": list(p), "prob": prob, "is_base": False,
                "score": model.pred_weight * prob,
                "order": len(options),
            }
            options.append(opt)
            option_map[key] = opt

        options.sort(key=lambda o: (
            -o["score"],
            0 if o["is_base"] else 1,
            o["predicate"][1],
            -o["predicate"][2],
            o["predicate"][0],
            o["order"],
        ))
        selected = []
        selected_preds = []
        for opt in options:
            if any(_overlaps_pred(opt["predicate"], q) for q in selected_preds):
                audit["predicate_conflicts"] += 1
                continue
            selected.append(opt)
            selected_preds.append(opt["predicate"])

        turn_emitted = 0
        for opt in selected:
            pred = opt["predicate"]
            is_base = opt["is_base"]
            pred_prob = None if is_base else float(opt["prob"])
            pred_meta = None if is_base else {"prob": float(opt["prob"]), "score": float(opt["prob"])}
            frame_triples, fa = _decode_frame(
                causal_turns, causal_base, pred, deps, model,
                is_base, pred_prob, pred_meta)
            audit["future_candidates_dropped"] += int(fa.get("future_candidates_dropped", 0))
            audit["invalid_candidates_dropped"] += int(fa.get("invalid_candidates_dropped", 0))
            audit["duplicates_merged"] += int(fa.get("duplicates_merged", 0))
            audit["rejected"] += int(fa.get("rejected", 0))
            audit["rejected_no_evidence"] += int(fa.get("rejected_no_evidence", 0))
            audit["changed_span"] += int(fa.get("changed_span", 0))
            audit["linked_history"] += int(fa.get("linked_history", 0))
            audit["anaphora_rejected"] += int(fa.get("anaphora_rejected", 0))
            audit["history_conflicts"] += int(fa.get("history_conflicts", 0))
            audit["m88_bonus"] = max(audit["m88_bonus"], float(fa.get("m88_bonus", 0.0) or 0.0))
            audit["accept_probs"].extend(float(x) for x in fa.get("accept_probs", []))
            audit["attribution_by_predicate"].record(pred, fa["attribution"])
            for out in frame_triples:
                key = (tuple(out["predicate"]), out["role"])
                old = kept.get(key)
                if old is None or out["confidence"] > old["confidence"]:
                    kept[key] = out
                turn_emitted += 1
            if not is_base and frame_triples:
                audit["recovered_predicates"] += 1
                audit["recovered_slots"] += len(frame_triples)
                audit["predicate_probs"].append([list(pred), float(opt["prob"])])
        if offered_for_turn and turn_emitted == 0:
            audit["empty_decisions"] += 1

    audit["predicates"] = [list(k) for k in sorted(offered)]
    triples = sorted(kept.values(), key=lambda t: (
        t["predicate"][0], t["predicate"][1], t["predicate"][2],
        0 if t["role"] == "actor" else 1,
        t["span"][0], t["span"][1], t["span"][2],
    ))
    audit["kept"] = len(triples)
    return triples, audit


def sidecar_row(turns: list, triples: list, deps, line=None) -> dict:
    """Build event87 judgments and attribution87 annotations per frame."""
    base = deps.judgment.analyze_dialogue(turns, triples)
    if not isinstance(base, dict):
        base = {}
    turns_info = base.get("turns", [])
    if not isinstance(turns_info, list):
        turns_info = []
    frames = []
    for frame in base.get("frames", []) or []:
        if isinstance(frame, dict):
            frames.append(copy.deepcopy(frame))
    by_pred = {}
    for frame in frames:
        p = _extract_pred(frame.get("predicate"))
        if p is not None:
            by_pred[tuple(p)] = frame
    annotations = []
    seen = set()
    for tri in triples:
        p = _extract_pred(tri.get("predicate"))
        if p is None or not deps.core.valid_span(turns, p):
            continue
        key = tuple(p)
        if key in seen:
            continue
        seen.add(key)
        attr = _attribution_for_pred(turns, p, deps)
        ann = copy.deepcopy(attr) if isinstance(attr, dict) else {}
        ann["predicate"] = list(p)
        annotations.append(ann)
        frame = by_pred.get(key)
        if frame is None:
            frame = {"predicate": list(p)}
            frames.append(frame)
            by_pred[key] = frame
        clean = copy.deepcopy(attr) if isinstance(attr, dict) else {}
        clean.pop("predicate", None)
        frame["attribution87"] = clean
    frames.sort(key=lambda f: tuple(_extract_pred(f.get("predicate")) or [10 ** 9]))
    annotations.sort(key=lambda a: tuple(a.get("predicate") or []))
    row = {
        "schema": "heart.joint89.sidecar.v1",
        "turns": copy.deepcopy(turns_info),
        "frames": frames,
        "annotations": annotations,
    }
    if line is not None:
        row["line"] = int(line)
    return row


def _validate_turns_row(row, line_no: int) -> list:
    if not isinstance(row, dict) or set(row) != {"turns"}:
        raise ValueError(f"input line {line_no}: row must contain only turns")
    turns = row["turns"]
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"input line {line_no}: turns must be a non-empty list")
    for ti, turn in enumerate(turns):
        if (not isinstance(turn, dict) or set(turn) != {"speaker", "text"}
                or not isinstance(turn["speaker"], str) or not turn["speaker"]
                or not isinstance(turn["text"], str) or not turn["text"].strip()):
            raise ValueError(f"input line {line_no} turn {ti}: bad speaker/text schema")
        try:
            turn["text"].encode("utf-16-le", "strict")
        except UnicodeEncodeError as exc:
            raise ValueError(f"input line {line_no} turn {ti}: invalid unicode") from exc
    return turns


def _validate_base_row(obj, turns: list, line_no: int, deps) -> list:
    if isinstance(obj, dict):
        raw = obj.get("triples")
    elif isinstance(obj, list):
        raw = obj
    else:
        raise ValueError(f"base line {line_no}: row must be an object with triples")
    if not isinstance(raw, list):
        raise ValueError(f"base line {line_no}: triples must be a list")
    out = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"base line {line_no} triple {idx}: must be an object")
        pred = _extract_pred(item.get("predicate"))
        span = _extract_pred(item.get("span"))
        role = item.get("role")
        if role not in ("actor", "theme") or pred is None or span is None:
            continue
        if not deps.core.valid_span(turns, pred) or not deps.core.valid_span(turns, span):
            continue
        if span[0] > pred[0]:
            continue
        conf = _finite(item.get("confidence", 0.5))
        if conf is None:
            conf = 0.5
        out.append({"predicate": pred, "role": role, "span": span,
                    "confidence": max(0.0, min(1.0, float(conf)))})
    return out


def _read_jsonl(path: Path, label: str) -> list:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file missing: {path}")
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read {label} as UTF-8: {exc}") from exc
    rows = []
    for no, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{label} line {no} is blank")
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label} line {no} invalid JSON: {exc.msg}") from exc
    return rows


def _same_path(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return str(a) == str(b)


def run_file(input_path, base_path, output_path, sidecar_path=None, candidates_path=None,
             deps=None, model=None) -> int:
    """Process JSONL files; refuses to overwrite existing outputs."""
    input_path = Path(input_path)
    base_path = Path(base_path)
    output_path = Path(output_path)
    side_path = Path(sidecar_path) if sidecar_path is not None else None
    cand_path = Path(candidates_path) if candidates_path is not None else None
    for path, label in ((output_path, "output"), (side_path, "sidecar"), (cand_path, "candidates")):
        if path is not None and path.exists():
            raise FileExistsError(f"refusing to overwrite {label}: {path}")
    paths = [p for p in (output_path, side_path, cand_path) if p is not None]
    for i, a in enumerate(paths):
        for b in paths[i + 1:]:
            if _same_path(a, b):
                raise ValueError("output/sidecar/candidates paths must differ")
    for a in paths:
        if _same_path(a, input_path) or _same_path(a, base_path):
            raise ValueError("output paths must differ from input/base paths")

    if deps is None:
        deps = load_dependencies(PROJECT_ROOT)
    if model is None:
        model = JointModel.load(_default_model_path())

    input_rows = _read_jsonl(input_path, "input")
    base_rows_raw = _read_jsonl(base_path, "base")
    if len(input_rows) != len(base_rows_raw):
        raise ValueError(
            f"input/base line count mismatch: {len(input_rows)} vs {len(base_rows_raw)}")

    output_lines = []
    side_lines = []
    cand_lines = []
    for idx, (inp, base_obj) in enumerate(zip(input_rows, base_rows_raw), 1):
        turns = _validate_turns_row(inp, idx)
        base_triples = _validate_base_row(base_obj, turns, idx, deps)
        triples, audit = process_dialogue(turns, base_triples, deps, model)
        output_lines.append(json.dumps({"triples": triples}, ensure_ascii=False))
        if side_path is not None:
            side = sidecar_row(turns, triples, deps, line=idx)
            side_lines.append(json.dumps(side, ensure_ascii=False))
        if cand_path is not None:
            preds = sorted({tuple(p) for p in audit.get("predicates", [])})
            cand_lines.append(json.dumps(
                {"predicates": [list(p) for p in preds]}, ensure_ascii=False))

    for path in (output_path, side_path, cand_path):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
    for path, label in ((output_path, "output"), (side_path, "sidecar"), (cand_path, "candidates")):
        if path is not None and path.exists():
            raise FileExistsError(f"refusing to overwrite {label}: {path}")
    with output_path.open("x", encoding="utf-8", newline="\n") as fo:
        for line in output_lines:
            fo.write(line + "\n")
    if side_path is not None:
        with side_path.open("x", encoding="utf-8", newline="\n") as fs:
            for line in side_lines:
                fs.write(line + "\n")
    if cand_path is not None:
        with cand_path.open("x", encoding="utf-8", newline="\n") as fc:
            for line in cand_lines:
                fc.write(line + "\n")
    return len(output_lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="joint89 causal joint predicate competition and dual-role decoding")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sidecar", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        deps = load_dependencies(PROJECT_ROOT)
        model_path = args.model if args.model is not None else _default_model_path()
        model = JointModel.load(model_path)
        n = run_file(args.input, args.base, args.output, args.sidecar, args.candidates,
                     deps=deps, model=model)
    except Exception as exc:
        print(f"joint89 error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    summary = {"rows": n, "output": str(args.output), "sidecar": str(args.sidecar),
               "candidates": str(args.candidates)}
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

