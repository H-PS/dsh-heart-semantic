#!/usr/bin/env python3
"""joint88: causal joint slot reranking, predicate recovery and attribution.

Usage:
    python -B -X utf8 joint88/run.py --input FILE --base FILE --output FILE \
        [--sidecar FILE] [--model FILE]

The input JSONL rows contain only ``turns`` (speaker/text).  The base JSONL
rows contain ``triples`` produced by event87/predict.py.  Output rows contain
only standard ``triples`` (predicate/role/span/confidence, UTF-16 half-open
spans).  An optional sidecar carries event87 turn judgments and attribution87
annotations; it never duplicates the raw dialogue text.

Package imports use the local modules by qualified name. Standalone scripts
and custom project roots retain the file loader. Runtime is stdlib-only.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
# Both runtime lookup and public provenance use this checkout-relative name.
DEFAULT_MODEL_ARTIFACT = "artifacts/baselines_s90/fit88.json"


class DependencyError(RuntimeError):
    """A required project-local runtime dependency is missing or unusable."""


DEFAULT_JOINT = {
    "m88_fallback_weight": 0.65,
    # Transparent prior over mention88's documented structural features (no
    # lexical answer lists).  m88_salience already aggregates the generator's
    # causal structural cues; the remaining terms break ties toward supported
    # role evidence and against distant/very long spans.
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
}


def _finite(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def linear_score(weights: list[float], features: list[str], values: dict) -> float:
    total = 0.0
    for name, weight in zip(features, weights):
        value = values.get(name)
        if isinstance(value, bool):
            value = float(value)
        if isinstance(value, (int, float)) and math.isfinite(float(value)) and value:
            total += weight * float(value)
    return total


class JointModel:
    """Link/accept/predicate heads plus joint m88 and attribution settings."""

    def __init__(self, data: dict):
        if not isinstance(data, dict):
            raise ValueError("joint88 model must be a JSON object")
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
            self.recover_empty = bool(data.get("recover_empty", True))
            self.recover_partial = bool(data.get("recover_partial", False))
            self.recover_partial_threshold = float(data.get("recover_partial_threshold", 0.92))
            self.max_recovered_per_turn = int(data.get("max_recovered_per_turn", 2))
            self.recovered_accept_threshold = float(data.get("recovered_accept_threshold", 0.30))
            self.base_retain_margin = float(data.get("base_retain_margin", 0.5))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"bad joint88/link87 model data: {exc}") from exc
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
                # An explicit mapping (including {}) replaces the built-in
                # prior; tests/experiments rely on exact control here.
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
        for key in ("asserted", "not_asserted", "unknown"):
            number = _finite(joint.get("attribution_threshold_add", {}).get(key, 0.0))
            if number is None:
                raise ValueError(f"bad attribution threshold add for {key}")
            add[key] = number
        factor = {}
        for key in ("asserted", "not_asserted", "unknown"):
            number = _finite(joint.get("attribution_confidence_factor", {}).get(key, 1.0))
            if number is None or number < 0.0:
                raise ValueError(f"bad attribution confidence factor for {key}")
            factor[key] = number
        self.m88_fallback_weight = fallback
        self.m88_bias = bias
        self.m88_weights = m88_weights
        self.attribution_threshold_add = add
        self.attribution_confidence_factor = factor
        self.joint = {
            "m88_fallback_weight": fallback,
            "m88_bias": bias,
            "m88_weights": dict(m88_weights),
            "attribution_threshold_add": dict(add),
            "attribution_confidence_factor": dict(factor),
        }

    @classmethod
    def load(cls, path: Path | str) -> "JointModel":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"joint88 model missing: {path}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot load joint88 model {path}: {exc}") from exc
        return cls(data)


def _default_model_path() -> Path:
    # Training outputs are opt-in, even when the packaged fit is missing.
    return PROJECT_ROOT / DEFAULT_MODEL_ARTIFACT


def _runtime(deps, model):
    if deps is None:
        deps = load_dependencies()
    if model is None:
        model = JointModel.load(_default_model_path())
    return deps, model


@contextmanager
def _module_binding(name, module):
    """Expose a file-loaded dependency only while its import needs the name."""
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        yield
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def _load_module(name: str, path: Path):
    import importlib.util

    if not path.is_file():
        raise DependencyError(f"required dependency file missing: {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DependencyError(f"cannot load dependency module: {path}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses (used by attribution87) looks up the defining module in
    # sys.modules during class creation.
    try:
        with _module_binding(name, module):
            spec.loader.exec_module(module)
    except Exception as exc:
        raise DependencyError(f"failed to load dependency {path}: {exc}") from exc
    return module


def load_dependencies(root: Path | str | None = None, augment_override=None):
    """Load project-local link87, mention88, attribution87 and event87.

    The default root is the checkout containing this file. Script and
    alternate-root loads leave the host search path intact. An explicit
    augment callable makes mention88/mentions.py optional.
    """
    root = Path(root).resolve() if root is not None else PROJECT_ROOT
    mention_dir = root / "mention88"
    mention_file = mention_dir / "mentions.py"
    core_file = root / "link87" / "core.py"
    if augment_override is None and not mention_file.is_file():
        raise DependencyError(
            f"missing mention88/mentions.py (mentions.augment dependency) under {root}")
    if not core_file.is_file():
        raise DependencyError(
            f"missing link87/core.py under {root}; mention88 augment cannot be scored")
    attr_file = root / "attribution87" / "annotate.py"
    judg_file = root / "event87" / "judgment.py"
    if not attr_file.is_file():
        raise DependencyError(f"missing attribution87/annotate.py under {root}")
    if not judg_file.is_file():
        raise DependencyError(f"missing event87/judgment.py under {root}")

    if __package__ == "joint88" and root == PROJECT_ROOT:
        # Embedded decoders must not replace a host's 'core' or 'mentions'
        # module, reorder sys.path, or reload attribution classes per call.
        try:
            from attribution87 import annotate
            from event87 import judgment
            from link87 import core as core_mod
            if augment_override is None:
                from mention88 import augment as augment_override
        except ImportError as exc:
            raise DependencyError(f"cannot import joint88 dependencies: {exc}") from exc
        return SimpleNamespace(
            project_root=root, core=core_mod, augment=augment_override,
            attribution=annotate, judgment=judgment, rerank=None, mention88_dir=mention_dir,
        )

    # Script and alternate-root loads must work without an installed package.
    core_mod = _load_module("joint88_link87_core", core_file)
    attribution_mod = _load_module("joint88_attribution87_annotate", attr_file)
    judgment_mod = _load_module("joint88_event87_judgment", judg_file)

    augment_fn = augment_override
    if augment_fn is None:
        # Standalone mentions.py imports 'core' at module scope. Bind the
        # matching checkout for that import without changing the search path.
        with _module_binding("core", core_mod):
            mentions = _load_module("joint88_mention88_mentions", mention_file)
        augment_fn = getattr(mentions, "augment", None)
        if not callable(augment_fn):
            raise DependencyError("mention88 mentions.augment is not callable")

    return SimpleNamespace(
        project_root=root, core=core_mod, augment=augment_fn,
        attribution=attribution_mod, judgment=judgment_mod, rerank=None,
        mention88_dir=mention_dir,
    )


def _extract_pred(value) -> list[int] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    out = []
    for x in value:
        if isinstance(x, bool) or not isinstance(x, int):
            return None
        out.append(x)
    return out


def _causal_base_rows(base_rows, pred_turn: int) -> list[dict]:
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
        if pr[0] > pred_turn or sp[0] > pred_turn:
            continue
        out.append(tr)
    return out


def _causal_rows_for_predicate(base_rows, pred: list[int]) -> list[dict]:
    """Remove same-turn frames that begin after the predicate being decoded."""
    pred_turn, pred_start, pred_end = (int(x) for x in pred)
    out = []
    for row in _causal_base_rows(base_rows, pred_turn):
        current = _extract_pred(row.get("predicate")) if isinstance(row, dict) else None
        if current is None:
            continue
        if current[0] == pred_turn and tuple(current) != (pred_turn, pred_start, pred_end):
            if current[2] > pred_start:
                continue
        out.append(row)
    return out


_CAND_DEFAULTS = {
    "from_base": 0.0, "role_actor": 0.0, "role_theme": 0.0,
    "base_conf": 0.0, "base_source": 0.0, "score": 0.0,
    "source_score": 0.0, "clause_initial": 0.0, "is_history": 0.0,
    "is_current": 0.0, "is_pronoun_proposal": 0.0,
}


def _normalize_cand(raw_cand, base_cand=None) -> dict | None:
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
    # Only finite m88_ numeric features (never bools) participate in scoring.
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


def _valid_argument_span(core, turns, pred, span) -> bool:
    """Use link87's geometry for both returned and restored proposals."""
    if span[0] > pred[0] or not core.valid_span(turns, span):
        return False
    checker = getattr(core, "argument_geometry", None)
    if not callable(checker):
        # Older providers own their same-turn proposals. The augmenter
        # can only add spans from strictly earlier turns.
        return True
    try:
        return bool(checker(pred, span))
    except (TypeError, ValueError):
        return False


def _normalize_augment_return(raw_out, turns, pred, deps, base_conf, recovered,
                              original_spans=None):
    if not isinstance(raw_out, list):
        raise TypeError("mention88 augment must return a complete list of candidates")
    pred_turn = int(pred[0])
    original_spans = set(original_spans or ())
    ordered: dict[tuple, dict] = {}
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
        if not _valid_argument_span(deps.core, turns, pred, span):
            invalid_dropped += 1
            continue
        if span[0] == pred_turn and tuple(span) not in original_spans:
            invalid_dropped += 1
            continue
        ctx = raw.get("ctx")
        key = tuple(span)
        if key in ordered:
            _merge_m88(ordered[key]["cand"], cand)
            duplicates_merged += 1
            continue
        item = {"cand": cand, "ctx": ctx}
        ordered[key] = item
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


def _attribution_for_pred(turns: list[dict], pred: list[int], deps) -> dict:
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


def _choose_candidate(scored: list[dict], base_span) -> int:
    return max(range(len(scored)), key=lambda i: (
        scored[i]["logit"],
        1.0 if scored[i]["cand"]["span"] == base_span else 0.0,
        len(scored[i]["cand"]["span"]),
        -i,
    ))


_LOCAL_PRONOUN = {"local_participant", "local_reflexive"}


def _personal_antecedent(scored, rows, pred, deps, query, grounded_sources):
    """Resolve a singular personal subject against overt actors in its voice."""
    ctx = scored[0]["ctx"]
    turns = ctx["turns"]
    indices = {tuple(item["cand"]["span"]): i for i, item in enumerate(scored)}
    neutral = indices.get(tuple(query))
    if (neutral is None or query[0] != pred[0] or not hasattr(deps.core, "surface")
            or not hasattr(deps.core, "PURE_PRONOUN")):
        return None
    analyzers = {}

    def quote(span):
        # Quote IDs are turn-local. Outside quotes a change of speaker
        # alone does not prevent referring to a named third person.
        turn, start, _ = span
        if turn not in analyzers:
            text = turns[turn]["text"]
            analyzers[turn] = (deps.attribution.Analyzer(text)
                               if any(ch in text for ch in '“「『‘"')
                               and hasattr(deps.attribution, "Analyzer") else None)
        analyzer = analyzers[turn]
        if analyzer is None:
            return None
        context = analyzer.context_at(analyzer.to_py(start, "mention"))
        return (turn, context) if context is not None else None

    voice = quote(query)
    speaker = ctx["current_speaker"] if voice is None else None

    def compatible(span):
        word = deps.core.surface(turns, span).strip()
        return (word != speaker and word != "自己"
                and word.removesuffix("自己") not in deps.core.PURE_PRONOUN
                and quote(span) == voice)

    by_event = {}
    incompatible = False
    for row in rows:
        source, span = row["predicate"], row["span"]
        if (row.get("role") != "actor" or not pred[0] - 4 <= source[0] == span[0]
                or (source[0], source[2]) > (pred[0], pred[1])
                or (span[0], span[2]) > (query[0], query[1])
                or (_finite(row.get("confidence", 0.5)) or 0) <= 0
                or not deps.core.valid_span(turns, source)
                or not deps.core.valid_span(turns, span) or _overlaps_pred(source, span)):
            continue
        i = indices.get(tuple(span))
        if not compatible(span) or quote(source) != voice:
            # A bare 我 is usually absent from the historical pool. Its
            # object still cannot serve as the missing person's name.
            incompatible = True
            if i is not None:
                scored[i]["cand"]["kinds"].add("outside_person_scope")
            continue
        if i is not None and scored[i]["cand"]["kinds"] & {"hist_base", "prior_clause"}:
            by_event.setdefault(tuple(source), set()).add(i)

    # Partial upstream frames can leave only structural subject boundaries.
    # Keep their actual turn and offsets even when the adjacent utterance
    # contains an incompatible first-person subject.
    subjects = []
    for i, item in enumerate(scored):
        cand = item["cand"]
        if not cand["kinds"] & {"hist_subject", "clause_subject"}:
            continue
        if not compatible(cand["span"]) or "outside_person_scope" in cand["kinds"]:
            incompatible = True
            cand["kinds"].add("outside_person_scope")
        elif item["logit"] > scored[neutral]["logit"]:
            subjects.append(i)
    latest = max(by_event, default=None)
    adjacent = [i for i in subjects if "clause_subject" in scored[i]["cand"]["kinds"]]
    if len(adjacent) == 1 and (latest is None or latest[0] < pred[0]):
        return adjacent[0]
    if latest is not None:
        source = _containing_event(latest, grounded_sources, query)
        choices = by_event.get(source, set())
        if len(choices) == 1 or (choices and incompatible):
            best = max(choices, key=lambda i: (scored[i]["logit"], -i))
            if scored[best]["logit"] > scored[neutral]["logit"]:
                return best
    elif subjects:
        return max(subjects, key=lambda i: (scored[i]["cand"]["span"][0], scored[i]["logit"]))
    if incompatible or voice is not None:
        return neutral
    return None


def _rank_slot(turns, base_rows, pred, role, deps, model, recovered, base_conf, grounded_sources=None):
    """Build one scored pool. Defer acceptance until both rankings are known."""
    audit = {"m88_bonus": 0.0, "future_candidates_dropped": 0,
             "invalid_candidates_dropped": 0, "duplicates_merged": 0,
             "attribution_by_predicate": {}}
    if role not in ("actor", "theme"):
        return [], "invalid_role", audit
    pred_list = _extract_pred(pred)
    if pred_list is None or not deps.core.valid_span(turns, pred_list):
        return [], "invalid_predicate_span", audit
    pred = pred_list
    pred_turn = pred[0]

    attr = _attribution_for_pred(turns, pred, deps)
    audit["attribution_by_predicate"][tuple(pred)] = attr

    causal_base = _causal_rows_for_predicate(base_rows, pred)
    build = (deps.core.slot_builder(deps.core) if hasattr(deps.core, "slot_builder")
             else deps.core.build_slot_candidates)
    items = build(
        turns, causal_base, pred, role, base_conf=base_conf, recovered=recovered)
    if not isinstance(items, list):
        raise TypeError("link87 build_slot_candidates must return a list")
    original_items = items
    original_spans = {
        tuple(candidate["cand"]["span"])
        for candidate in original_items
        if isinstance(candidate, dict)
        and isinstance(candidate.get("cand"), dict)
        and isinstance(candidate["cand"].get("span"), (list, tuple))
        and len(candidate["cand"]["span"]) == 3
    }
    raw_out = deps.augment(turns, causal_base, pred, role, original_items)
    items, fdrop, idrop, dmerge = _normalize_augment_return(
        raw_out, turns, pred, deps, base_conf, recovered, original_spans)
    audit["future_candidates_dropped"] = fdrop
    audit["invalid_candidates_dropped"] = idrop
    audit["duplicates_merged"] = dmerge

    # Defensive contract repair: retain any original link87 candidate omitted by
    # an augment implementation, without mutating the original objects.
    present = {tuple(it["cand"]["span"]) for it in items}
    missing_originals = 0
    for raw in original_items:
        if not isinstance(raw, dict) or not isinstance(raw.get("cand"), dict):
            continue
        cand = _normalize_cand(raw.get("cand"))
        if cand is None:
            continue
        sp = cand["span"]
        key = tuple(sp)
        if key in present or not _valid_argument_span(deps.core, turns, pred, sp):
            continue
        ctx = _complete_ctx(raw.get("ctx"), turns, pred, role, recovered, base_conf, deps)
        items.append({"cand": cand, "ctx": ctx})
        present.add(key)
        missing_originals += 1
    audit["missing_originals_restored"] = missing_originals

    # Complete missing contexts with actual predicate/role information.
    for it in items:
        it["ctx"] = _complete_ctx(
            it.get("ctx"), turns, pred, role, recovered, base_conf, deps)

    if not items:
        return [], "no_candidates", audit

    first_ctx = items[0]["ctx"]
    local_pronoun = next((i for i, item in enumerate(items)
                          if item["cand"]["kinds"] & _LOCAL_PRONOUN), None)
    placeholder = first_ctx.get("base_span") if first_ctx.get("base_span") is not None else first_ctx.get("query_span")
    if (local_pronoun is None and placeholder is not None
            and first_ctx.get("base_type") in ("third_person", "thing_pronoun")):
        # S87 behavior: an upstream pronoun is a query placeholder, not a strong
        # retention anchor; keep it and supported historical antecedents.
        items = [it for it in items if it["cand"]["span"] == placeholder
                 or it["cand"].get("is_history") or "prior_clause" in it["cand"]["kinds"]]
    if not items:
        return [], "no_candidates", audit

    scored = []
    for it in items:
        try:
            link_features = deps.core.featurize_link(it)
        except Exception as exc:
            raise RuntimeError(f"link87 featurize_link failed: {exc}") from exc
        if not isinstance(link_features, dict):
            link_features = {}
        base_logit = model.link_bias + linear_score(model.link_weights, model.link_features, link_features)
        bonus = _m88_bonus(it["cand"], model)
        logit = base_logit + bonus
        scored.append({"cand": it["cand"], "ctx": it["ctx"], "logit": logit,
                       "prob": sigmoid(logit), "m88_bonus": bonus})

    if local_pronoun is not None:
        return scored, local_pronoun, audit
    base_span = first_ctx.get("base_span")
    base_kind = first_ctx.get("base_type")
    if (role == "actor" and base_kind == "third_person"
            and first_ctx.get("base_surf") in ("他", "她") and placeholder):
        subject = _personal_antecedent(scored, causal_base, pred, deps, placeholder, grounded_sources)
        if subject is not None:
            return scored, subject, audit
    bi = _choose_candidate(scored, base_span)
    if base_kind == "missing":
        bi = next((i for i, x in enumerate(scored)
                   if "marked_partner" in x["cand"]["kinds"]), bi)
    # In a subject switch, an independent clause-prefix hit for the agent
    # should not defeat the introduced object just because 了 was omitted.
    if "introducing_agent" in scored[bi]["cand"]["kinds"]:
        neutral = next((x["logit"] for x in scored if x["cand"]["span"] == placeholder), None)
        if neutral is not None:
            bi = next((i for i, x in enumerate(scored) if "continued_object" in x["cand"]["kinds"]
                       and x["logit"] > neutral), bi)
    # When a fragment wins a personal anaphor, compare it with grounded
    # subjects from that same source turn, never a new or more distant topic.
    winner = scored[bi]["cand"]
    if (role == "actor" and first_ctx.get("base_surf") in ("他", "她")
            and winner["is_history"] and not winner["from_base"]
            and "hist_subject" not in winner["kinds"]):
        subjects = [i for i, x in enumerate(scored)
                    if x["cand"]["span"][0] == winner["span"][0]
                    and "hist_subject" in x["cand"]["kinds"]]
        neutral = next((x["logit"] for x in scored if x["cand"]["span"] == placeholder), None)
        if subjects and neutral is not None:
            subject = max(subjects, key=lambda i: scored[i]["logit"])
            if scored[subject]["logit"] > neutral:
                bi = subject
    if (base_span is not None and scored[bi]["cand"]["span"] != base_span
            and base_kind not in ("third_person", "thing_pronoun")):
        base_idx = next((i for i, x in enumerate(scored)
                         if x["cand"]["span"] == base_span), None)
        if base_idx is not None:
            # An exact local repetition, including a title whose previous
            # mention omitted its marks, supplies its own source offsets.
            winner = scored[bi]["cand"]
            local = scored[base_idx]["cand"]
            repeated = (base_kind == "explicit" and base_span[0] == pred_turn
                        and winner["is_history"]
                        and local["kinds"] & {"theme_ba", "theme_post", "actor_prefix"}
                        and hasattr(deps.core, "surface"))
            if repeated:
                previous = deps.core.surface(turns, winner["span"])
                repeated = previous == first_ctx["base_surf"] or any(
                    deps.core.surface(turns, head) == previous for head in local.get("head_spans", ()))
            reflexive = (first_ctx["base_surf"].endswith("自己") and winner["is_pronoun_proposal"]
                         and base_span[0] == winner["span"][0]
                         and base_span[1] <= winner["span"][1] < winner["span"][2] <= base_span[2])
            if repeated or reflexive or scored[bi]["logit"] - scored[base_idx]["logit"] < model.base_retain_margin:
                bi = base_idx
    return scored, bi, audit


def _finish_slot(ranking, pred, role, deps, model, recovered, pred_meta):
    scored, bi, audit = ranking
    if not scored:
        info = {"accepted": False, "reason": bi}
        if bi == "no_candidates":
            info["recovered"] = bool(recovered)
        return None, info, audit
    attr = audit["attribution_by_predicate"][tuple(pred)]
    commit = _commitment(attr)
    base_span = scored[0]["ctx"].get("base_span")
    best = scored[bi]
    ctx = best["ctx"]
    try:
        accept_features = deps.core.featurize_accept(ctx, scored, bi, pred_meta=pred_meta)
    except Exception as exc:
        raise RuntimeError(f"link87 featurize_accept failed: {exc}") from exc
    if not isinstance(accept_features, dict):
        accept_features = {}
    accept_logit = model.accept_bias + linear_score(
        model.accept_weights, model.accept_features, accept_features)
    accept_prob = sigmoid(accept_logit)
    audit["m88_bonus"] = float(best["m88_bonus"])
    audit["best_candidate"] = list(best["cand"]["span"])
    audit["n_candidates"] = len(scored)

    threshold = model.recovered_accept_threshold if recovered else model.accept_threshold
    threshold = min(0.9999, max(0.0, threshold + model.attribution_threshold_add.get(commit, 0.0)))
    base_info = {
        "accepted": False,
        "accept_prob": float(accept_prob),
        "threshold": float(threshold),
        "best": list(best["cand"]["span"]),
        "recovered": bool(recovered),
        "attribution_commitment": commit,
        "attribution_source": attr.get("source"),
    }

    best_kinds = set(best["cand"].get("kinds", set()))
    independent = best_kinds - {"base_slot", "base_mention"}
    if not independent:
        m88_positive = any(
            key.startswith("m88_") and (_finite(value) or 0.0) > 0.0
            for key, value in best["cand"].items())
        if m88_positive and (best["cand"].get("is_history") or best["cand"]["span"] != base_span):
            independent = {"m88_evidence"}
    if not recovered and ctx.get("has_base_slot") and not independent:
        info = dict(base_info)
        info["reason"] = "no_independent_evidence"
        return None, info, audit
    if accept_prob < threshold:
        info = dict(base_info)
        info["reason"] = "below_accept_threshold"
        return None, info, audit

    span = list(best["cand"]["span"])
    if base_span is not None and span == base_span:
        conf = float(ctx.get("base_conf", 0.0))
    else:
        if ctx.get("has_base_slot"):
            hyp = float(ctx.get("base_conf", 0.5))
        elif recovered:
            hyp = max(0.25, float(pred_meta.get("prob", 0.6)) if pred_meta else 0.55)
        else:
            hyp = 0.55
        conf = hyp * max(0.35, float(best["prob"]))
        if recovered or not ctx.get("has_base_slot"):
            conf *= accept_prob
    attr_factor = model.attribution_confidence_factor.get(commit, 1.0)
    conf = max(0.0, min(1.0, conf * attr_factor))
    out = {"predicate": list(pred), "role": role, "span": span,
           "confidence": round(conf, 6)}
    info = {
        "accepted": True,
        "accept_prob": float(accept_prob),
        "threshold": float(threshold),
        "changed_span": span != base_span,
        "linked_history": bool(best["cand"].get("is_history") and span != base_span),
        "link_prob": float(best["prob"]),
        "recovered": bool(recovered),
        "m88_bonus": float(best["m88_bonus"]),
        "attribution_commitment": commit,
        "attribution_source": attr.get("source"),
    }
    return out, info, audit


def score_slot(turns: list[dict], base_rows: list[dict], pred: list[int], role: str,
               deps, model: JointModel, recovered: bool = False,
               base_conf: float | None = None, pred_meta: dict | None = None):
    """Rerank a standalone role with the same acceptance head used for frames."""
    ranking = _rank_slot(turns, base_rows, pred, role, deps, model, recovered, base_conf)
    return _finish_slot(ranking, pred, role, deps, model, recovered, pred_meta)


def _overlaps_pred(a: list[int], b: list[int]) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _encloses(phrase, predicate):
    return (phrase[0] == predicate[0] and phrase[1] <= predicate[1]
            and predicate[2] <= phrase[2])


def _outer_source(matches, owners):
    """Collapse nested predicates only under one complete enclosing mention."""
    if len(matches) == 1:
        return next(iter(matches))
    roots = {p for p, phrase in owners.items()
             if all(q == p or _encloses(phrase, q) for q in matches)}
    return next(iter(roots)) if len(roots) == 1 else None


def _containing_event(latest, grounded_sources, before):
    # In 收到了小周寄来的相机 the relative verb occurs later than 收到.
    # Only an accepted, complete outer mention can enclose it.
    owners = {p: span for p, phrases in (grounded_sources or {}).items()
              if (p[0], p[2]) <= (before[0], before[1])
              for span in phrases if _encloses(span, latest)
              and (span[0], span[2]) <= (before[0], before[1])}
    return _outer_source({latest, *owners}, owners)


def _shared_antecedent(rankings, rows, pred, deps, grounded_sources):
    """Join the two role pools on a single supported antecedent event.

    Two pronouns need the nearest frame. An explicit local repetition can
    reopen an older frame, but only if it identifies a unique source.
    """
    actors, themes = rankings["actor"][0], rankings["theme"][0]
    if not actors or not themes:
        return None
    if any(pool[idx]["cand"]["kinds"] & _LOCAL_PRONOUN for pool, idx, _ in rankings.values()):
        return None
    person = (actors[0]["ctx"]["base_type"] == "third_person"
              and actors[0]["ctx"]["base_surf"] in ("他", "她"))
    thing = (themes[0]["ctx"]["base_type"] == "thing_pronoun"
             and themes[0]["ctx"]["base_surf"] in ("它", "它们"))
    if not (person or thing):
        return None
    prior = [r for r in rows if (r["predicate"][0], r["predicate"][2]) <= (pred[0], pred[1])]
    turns = actors[0]["ctx"]["turns"]
    anchor = None
    if person and thing:
        if not prior:
            return None
        latest = max(tuple(r["predicate"]) for r in prior)
        if latest[0] < pred[0] and "clause_subject" in actors[rankings["actor"][1]]["cand"]["kinds"]:
            return None
        source = _containing_event(latest, grounded_sources, pred)
    else:
        anchor = "theme" if person else "actor"
        pool, best, _ = rankings[anchor]
        local_ctx, local = pool[best]["ctx"], pool[best]["cand"]
        syntax = {"actor_prefix"} if anchor == "actor" else {"theme_post", "theme_ba"}
        if (local["span"][0] != pred[0]
                or not local["kinds"] & syntax or not hasattr(deps.core, "surface")):
            return None
        if local_ctx["base_type"] == "missing" and "marked_partner" in local["kinds"]:
            anchor_word = deps.core.surface(local_ctx["turns"], local["span"])
        elif (local_ctx["base_type"] in ("explicit", "demonstrative")
              and local["span"] == local_ctx["base_span"]):
            anchor_word = local_ctx["base_surf"]
        else:
            return None
        if len(anchor_word) < 2:
            return None
        matches, owners = set(), {}
        for row in prior:
            p, span = tuple(row["predicate"]), tuple(row["span"])
            if (row.get("role") != anchor or not pred[0] - 4 <= p[0] == span[0]
                    or (span[0], span[2]) > (pred[0], pred[1])
                    or not deps.core.valid_span(turns, row["predicate"])
                    or _overlaps_pred(p, span) or (_finite(row.get("confidence", 0.5)) or 0) <= 0):
                continue
            # A repeated head can also be the relative verb's exact object.
            # Only an accepted outer role supplies shorter forms of its name.
            heads = grounded_sources.get(p, {}).get(span, ())
            if any(deps.core.surface(turns, head) == anchor_word for head in heads):
                owners[p] = span
                matches.add(p)
            elif deps.core.surface(turns, row["span"]) == anchor_word:
                matches.add(p)
        if local_ctx["base_type"] == "demonstrative" and not owners:
            return None
        source = _outer_source(matches, owners)
    if source is None or not deps.core.valid_span(turns, list(source)):
        return None
    attr = _attribution_for_pred(turns, list(source), deps)
    if _commitment(attr) != "asserted" or attr.get("polarity") != "affirmed":
        return None
    chosen = {}
    original = {}
    for role, (scored, _, _) in rankings.items():
        spans = {tuple(r["span"]) for r in prior if tuple(r["predicate"]) == source
                 and r.get("role") == role and (_finite(r.get("confidence", 0.5)) or 0) > 0}
        if len(spans) != 1:
            return None
        original[role] = span = spans.pop()
        if role == anchor:
            continue
        ctx = scored[0]["ctx"]
        query = ctx["base_span"] or ctx["query_span"]
        indices = {tuple(x["cand"]["span"]): i for i, x in enumerate(scored)}
        if (not query or query[0] != pred[0] or span[0] != source[0]
                or span not in indices or tuple(query) not in indices):
            return None
        option = scored[indices[span]]
        if ("outside_person_scope" in option["cand"]["kinds"]
                or not option["cand"]["kinds"] & {"hist_base", "prior_clause"}
                or option["logit"] <= scored[indices[tuple(query)]]["logit"]):
            return None
        chosen[role] = indices[span]
    if _overlaps_pred(original["actor"], original["theme"]):
        return None
    return source, chosen


def _modifier_pair(rankings, rows, pred):
    """Join one full attributive phrase to its independently anchored partner."""
    observed = {"actor": set(), "theme": set()}
    for row in rows:
        if tuple(row["predicate"]) != tuple(pred) or row["role"] not in observed:
            continue
        if (_finite(row.get("confidence", 0.5)) or 0) <= 0:
            return None
        observed[row["role"]].add(tuple(row["span"]))
    chosen = {}
    modified = False
    for role, (pool, _, _) in rankings.items():
        if not pool or len(observed[role]) > 1:
            return None
        syntax = "actor_prefix" if role == "actor" else "theme_post"
        for i, item in enumerate(pool):
            cand = item["cand"]
            kinds = cand["kinds"]
            if syntax not in kinds or kinds & {"disposal", "passive"}:
                continue
            if (observed[role] and tuple(cand["span"]) not in observed[role]
                    and "modifier_extension" not in kinds):
                continue
            if "modified_phrase" in kinds:
                modified = True
                chosen[role] = i
                break
            if not observed[role] or item["ctx"]["base_type"] in ("third_person", "thing_pronoun"):
                continue
            chosen[role] = i
    if modified and len(chosen) == 2 and any(observed.values()):
        return chosen
    return None


def _bind_local_roles(rankings, results, pred, deps, model, recovered, meta):
    """Check independent local syntax supplied by the accepted coargument."""
    actor, theme = results["actor"][0], results["theme"][0]
    pool, best, sa = rankings["theme"]
    actors, ai, _ = rankings["actor"]
    if not actors or not pool:
        return
    if not actor:
        # A complete reflexive object supports the pronominal subject in
        # its own clause, even if there is no compatible named antecedent.
        local = actors[ai]["cand"]
        if (theme and theme["confidence"] > 0 and theme["span"] == pool[best]["cand"]["span"]
                and "local_reflexive" in pool[best]["cand"]["kinds"]
                and theme["span"][1] >= pred[2] and local["span"][2] <= pred[1]
                and actors[ai]["ctx"]["base_surf"] in ("他", "她")
                and {"actor_prefix", "base_slot", "pronoun_current"} <= local["kinds"]):
            results["actor"] = _finish_slot(rankings["actor"], pred, "actor", deps, model,
                                            recovered, dict(meta or {}, participant_pair=True))
        return
    span = actor["span"]
    ctx = pool[best]["ctx"]
    # The accepted participant disambiguates the embedded predicate. Its
    # other role must agree with the entire observed post-verbal phrase.
    if (actors[ai]["cand"]["kinds"] & _LOCAL_PRONOUN
            and span == actors[ai]["cand"]["span"] and actor["confidence"] > 0
            and span[2] <= pred[1] and ctx["has_base_slot"]):
        for i, option in enumerate(pool):
            if {"complete_object", "theme_post"} <= option["cand"]["kinds"]:
                results["theme"] = _finish_slot((pool, i, sa), pred, "theme", deps, model,
                                                 recovered, dict(meta or {}, participant_pair=True))
                return
    continued = any(x["cand"]["span"] == span and "continued_object" in x["cand"]["kinds"]
                    for x in rankings["actor"][0])
    if continued and ctx["base_type"] in ("explicit", "missing"):
        # The old object now fills the subject slot. Keep an explicit local
        # object, or recover the whole phrase instead of a one-character edge.
        objects = [i for i, x in enumerate(pool) if "theme_post" in x["cand"]["kinds"]
                   and (not ctx["has_base_slot"] or x["cand"]["span"] == ctx["base_span"])]
        if objects:
            def width(i):
                _, a, b = pool[i]["cand"]["span"]
                return b - a

            idx = max(objects, key=width)
            evidence = dict(meta or {}, frame_antecedent=span)
            results["theme"] = _finish_slot((pool, idx, sa), pred, "theme", deps, model,
                                             recovered, evidence)
            return
    if not theme or ctx["has_base_slot"]:
        return
    if not continued and (span[0] != pred[0] or span[2] > pred[1]):
        return
    # A possessor inside a fronted noun phrase is not the object by itself.
    for i, option in enumerate(pool):
        cand = option["cand"]
        if "theme_topic" in cand["kinds"] and cand["span"][2] == span[1]:
            results["theme"] = _finish_slot((pool, i, sa), pred, "theme", deps, model, recovered, meta)
            return
    if theme["span"] != span:
        return
    # The subject's upstream evidence alone cannot license another role.
    # Prefer an independently proposed object, including a distinct reflexive.
    objects = [i for i, x in enumerate(pool) if x["cand"]["kinds"] & {"theme_ba", "theme_post"}
               and not _overlaps_pred(x["cand"]["span"], span)]
    if objects:
        idx = max(objects, key=lambda i: pool[i]["logit"])
        results["theme"] = _finish_slot((pool, idx, sa), pred, "theme", deps, model, recovered, meta)
    else:
        results["theme"] = None, {"accepted": False, "reason": "no_independent_evidence"}, sa


def process_dialogue(turns: list[dict], base_rows: list[dict], deps=None,
                     model: JointModel | None = None, enable_recovery: bool = True,
                     *, collect_candidates: bool = False):
    """Return (triples, audit) using half-open UTF-16 spans in the original turns.

    Omit model to use the packaged S88 fit. To select a training output,
    pass JointModel.load(path) explicitly.
    With collect_candidates, audit also contains all proposed predicates and
    the actual scored role pools, including losing links. Legacy tuple-keyed
    audit maps remain available here. Use joint88.decode for JSON output.
    """
    deps, model = _runtime(deps, model)
    kept: dict[tuple, dict] = {}
    grounded_sources = {}
    proposals = {}
    links = []
    audit = {
        "base": len(base_rows) if isinstance(base_rows, list) else 0,
        "kept": 0, "rejected": 0, "changed_span": 0, "linked_history": 0,
        "recovered_predicates": 0, "recovered_slots": 0,
        "rejected_no_evidence": 0,
        "future_candidates_dropped": 0,
        "m88_bonus": 0.0,
        "attribution_by_predicate": {},
        "antecedent_events": {},
        "accept_probs": [],
        "predicate_probs": [],
    }

    def merge_audit(sa: dict) -> None:
        audit["future_candidates_dropped"] += int(sa.get("future_candidates_dropped", 0))
        audit["m88_bonus"] = max(audit["m88_bonus"], float(sa.get("m88_bonus", 0.0) or 0.0))
        for key, value in sa.get("attribution_by_predicate", {}).items():
            audit["attribution_by_predicate"][key] = value

    def emit(out, info):
        if out is None:
            audit["rejected"] += 1
            if info.get("reason") == "no_independent_evidence":
                audit["rejected_no_evidence"] += 1
            return
        key = (tuple(out["predicate"]), out["role"])
        old = kept.get(key)
        if old is None or out["confidence"] > old["confidence"]:
            kept[key] = out
        if info.get("changed_span"):
            audit["changed_span"] += 1
        if info.get("linked_history"):
            audit["linked_history"] += 1
        if info.get("recovered"):
            audit["recovered_slots"] += 1

    def decode_frame(pred, rows, pred_meta=None):
        recovered = pred_meta is not None
        rankings = {role: _rank_slot(turns, rows, pred, role, deps, model,
                                     recovered, 0.60 if recovered else None, grounded_sources)
                    for role in ("actor", "theme")}
        if collect_candidates:
            for role, (pool, _, _) in rankings.items():
                for option in pool:
                    cand, ctx = option["cand"], option["ctx"]
                    span = list(cand["span"])
                    link = dict(predicate=list(pred), role=role, span=span,
                                is_history=span[0] < pred[0], confidence=option["prob"],
                                evidence=sorted(cand["kinds"]))
                    mention = ctx.get("mention_span")
                    if mention is not None:
                        link["mention_span"] = list(mention)
                    links.append(link)

        def finish(choices, meta=pred_meta):
            return {role: _finish_slot((pool, choices.get(role, idx), sa), pred, role,
                                       deps, model, recovered, meta)
                    for role, (pool, idx, sa) in rankings.items()}

        grounded = None
        pair = _shared_antecedent(rankings, rows, pred, deps, grounded_sources)
        if pair:
            meta = pred_meta
            if pair[0] in grounded_sources:
                meta = dict(pred_meta or {}, marked_antecedent=True)
                if grounded_sources[pair[0]] and len(pair[1]) == 1:
                    # A repeated local head has a resolved coargument even
                    # when its source is an earlier clause of this turn.
                    role, idx = next(iter(pair[1].items()))
                    meta["frame_antecedent"] = rankings[role][0][idx]["cand"]["span"]
            results = finish(pair[1], meta)
            if all(out is not None for out, _, _ in results.values()):
                audit["antecedent_events"][tuple(pred)] = list(pair[0])
            else:
                results = finish({})
        else:
            # Both roles must come from the same marked construction and
            # still pass through ordinary acceptance and attribution.
            for kind in ("passive", "disposal"):
                evidence = {kind + "_agreement", kind + "_reversal"}
                marked = {role: i for role, (pool, _, _) in rankings.items()
                          for i, item in enumerate(pool)
                          if item["cand"]["kinds"] & evidence
                          and item["ctx"]["base_type"] not in ("third_person", "thing_pronoun")}
                if len(marked) == 2:
                    local = marked
                    break
            else:
                kind = "modifier"
                local = _modifier_pair(rankings, rows, pred)
            if local:
                results = finish(local, {**(pred_meta or {}), kind + "_pair": True})
                # Only a fully accepted, affirmed pair can replace upstream
                # evidence. Retain its modified role bounds for later events.
                attr = rankings["actor"][2]["attribution_by_predicate"][tuple(pred)]
                if (not recovered and _commitment(attr) == "asserted" and attr.get("polarity") == "affirmed"
                        and all(out and out["confidence"] > 0 for out, _, _ in results.values())):
                    grounded = [out for out, _, _ in results.values()]
                    grounded_sources[tuple(pred)] = {
                        tuple(results[role][0]["span"]): rankings[role][0][i]["cand"].get("head_spans", ())
                        for role, i in local.items()
                        if "modified_phrase" in rankings[role][0][i]["cand"]["kinds"]}
            else:
                results = finish({})
        _bind_local_roles(rankings, results, pred, deps, model, recovered, pred_meta)
        slots = []
        for role, (out, info, sa) in results.items():
            merge_audit(sa)
            if info.get("accept_prob") is not None:
                audit["accept_probs"].append(info["accept_prob"])
            slots.append((role, out, info))
        return slots, grounded

    by_turn = {}
    for row in _causal_base_rows(base_rows, len(turns) - 1):
        p = tuple(row["predicate"])
        if row["span"][0] > p[0] or row.get("role") not in ("actor", "theme"):
            continue
        by_turn.setdefault(p[0], {}).setdefault(p, []).append(row)
    causal_base = []
    for ti in range(len(turns)):
        causal_base = [row for row in causal_base if row["predicate"][0] >= ti - 4]
        grounded_sources = {p: spans for p, spans in grounded_sources.items() if p[0] >= ti - 4}
        frames = by_turn.get(ti, {})
        preds = sorted(frames)
        for p in preds:
            source = frames[p]
            if collect_candidates and deps.core.valid_span(turns, list(p)):
                # An upstream role score is not a predicate probability.
                proposals[p] = dict(predicate=list(p), confidence=0.0, evidence=["base"])
            pred_slots, grounded = decode_frame(list(p), causal_base + source)
            causal_base.extend(grounded or source)
            base_roles = {tr["role"] for tr in source}
            if base_roles and not any(
                    out is not None and role in base_roles for role, out, _ in pred_slots):
                # Upstream asserted this frame but every asserted role failed;
                # do not invent a replacement frame for it.
                audit["rejected"] += sum(1 for _, out, _ in pred_slots if out is not None)
                continue
            for role, out, info in pred_slots:
                emit(out, info)

        if enable_recovery and ((not preds and model.recover_empty)
                                or (preds and model.recover_partial)):
            props = deps.core.propose_recovery_predicates(turns, ti)
            scored_props = []
            if isinstance(props, list):
                for it in props:
                    pf = deps.core.featurize_predicate(it, turns)
                    if not isinstance(pf, dict):
                        pf = {}
                    lg = model.pred_bias + linear_score(model.pred_weights, model.pred_features, pf)
                    prob = sigmoid(lg)
                    if collect_candidates:
                        span = _extract_pred(it.get("predicate"))
                        if span and span[0] == ti and deps.core.valid_span(turns, span):
                            proposals.setdefault(tuple(span), dict(
                                predicate=span, confidence=prob,
                                evidence=["recovery", *sorted(it.get("flags", ()))],
                            ))
                    scored_props.append((prob, it))
            scored_props.sort(key=lambda x: (-x[0], x[1].get("a", 0),
                                             -(x[1].get("b", 0) - x[1].get("a", 0))))
            taken: list[list[int]] = []
            threshold = model.pred_threshold if not preds else max(
                model.pred_threshold, model.recover_partial_threshold)
            for prob, it in scored_props:
                if len(taken) >= model.max_recovered_per_turn:
                    break
                if prob < threshold:
                    continue
                pspan = _extract_pred(it.get("predicate"))
                if pspan is None or not deps.core.valid_span(turns, pspan):
                    continue
                if any(_overlaps_pred(pspan, list(p)) for p in preds):
                    continue
                if any(_overlaps_pred(pspan, p) for p in taken):
                    continue
                accepted_any = False
                meta = {"prob": prob, "score": it.get("score", 0.0)}
                recovered_slots, _ = decode_frame(pspan, causal_base, meta)
                for role, out, info in recovered_slots:
                    if out is not None:
                        out["confidence"] = round(max(
                            0.0, min(1.0, float(out["confidence"]) * prob)), 6)
                        accepted_any = True
                        emit(out, info)
                if accepted_any:
                    taken.append(list(pspan))
                    audit["recovered_predicates"] += 1
                    audit["predicate_probs"].append([list(pspan), float(prob)])

    triples = sorted(kept.values(), key=lambda t: (
        t["predicate"][0], t["predicate"][1], t["predicate"][2],
        0 if t["role"] == "actor" else 1,
        t["span"][0], t["span"][1], t["span"][2]))
    audit["kept"] = len(triples)
    if collect_candidates:
        audit["candidates"] = [proposals[p] for p in sorted(proposals)]
        audit["argument_candidates"] = links
    return triples, audit


def sidecar_row(turns: list[dict], triples: list[dict], deps) -> dict:
    """Build event87 judgments plus attribution87 annotations per frame."""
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
        frame = by_pred.get(key)
        if frame is None:
            frame = {"predicate": list(p)}
            frames.append(frame)
            by_pred[key] = frame
        clean_attr = copy.deepcopy(attr)
        if isinstance(clean_attr, dict):
            clean_attr.pop("predicate", None)
        frame["attribution87"] = clean_attr
    frames.sort(key=lambda f: tuple(_extract_pred(f.get("predicate")) or []))
    return {
        "schema": "heart.joint88.sidecar.v1",
        "turns": copy.deepcopy(turns_info),
        "frames": frames,
    }


def _validate_turns_row(row, line_no: int) -> list[dict]:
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


def _validate_base_row(obj, turns: list[dict], line_no: int, deps) -> list[dict]:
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


def run_file(input_path, base_path, output_path, sidecar_path=None,
             deps=None, model: JointModel | None = None) -> int:
    """Process JSONL files; refuses to overwrite existing output/sidecar."""
    input_path = Path(input_path)
    base_path = Path(base_path)
    output_path = Path(output_path)
    side_path = Path(sidecar_path) if sidecar_path is not None else None
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite output: {output_path}")
    if side_path is not None:
        if side_path.exists():
            raise FileExistsError(f"refusing to overwrite sidecar: {side_path}")
        if _same_path(side_path, output_path):
            raise ValueError("output and sidecar paths must differ")
    if _same_path(output_path, input_path) or _same_path(output_path, base_path):
        raise ValueError("output path must differ from input/base paths")
    if side_path is not None and (_same_path(side_path, input_path) or _same_path(side_path, base_path)):
        raise ValueError("sidecar path must differ from input/base paths")

    deps, model = _runtime(deps, model)

    input_rows = _read_jsonl(input_path, "input")
    base_rows_raw = _read_jsonl(base_path, "base")
    if len(input_rows) != len(base_rows_raw):
        raise ValueError(
            f"input/base line count mismatch: {len(input_rows)} vs {len(base_rows_raw)}")

    output_lines = []
    side_lines = []
    for idx, (inp, base_obj) in enumerate(zip(input_rows, base_rows_raw), 1):
        turns = _validate_turns_row(inp, idx)
        base_triples = _validate_base_row(base_obj, turns, idx, deps)
        triples, _audit = process_dialogue(turns, base_triples, deps, model)
        output_lines.append(json.dumps({"triples": triples}, ensure_ascii=False))
        if side_path is not None:
            side = sidecar_row(turns, triples, deps)
            side_lines.append(json.dumps(side, ensure_ascii=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if side_path is not None:
        side_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite output: {output_path}")
    if side_path is not None and side_path.exists():
        raise FileExistsError(f"refusing to overwrite sidecar: {side_path}")
    try:
        with output_path.open("x", encoding="utf-8", newline="\n") as fo:
            for line in output_lines:
                fo.write(line + "\n")
        if side_path is not None:
            with side_path.open("x", encoding="utf-8", newline="\n") as fs:
                for line in side_lines:
                    fs.write(line + "\n")
    except FileExistsError:
        raise
    return len(output_lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="joint88 causal joint role reranking / predicate recovery")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sidecar", type=Path, default=None)
    parser.add_argument("--model", type=Path, default=None,
                        help=f"override the packaged model ({DEFAULT_MODEL_ARTIFACT})")
    args = parser.parse_args(argv)
    try:
        model = JointModel.load(args.model) if args.model is not None else None
        n = run_file(args.input, args.base, args.output, args.sidecar, model=model)
    except Exception as exc:
        print(f"joint88 error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    summary = {"rows": n, "output": str(args.output)}
    if args.sidecar is not None:
        summary["sidecar"] = str(args.sidecar)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
