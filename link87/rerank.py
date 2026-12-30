"""link87 offline causal cross-turn entity reranker / slot recovery / rejecter.

Usage:
  parser-venv python -B -X utf8 link87/rerank.py --input dialog.jsonl \
      --base upstream.jsonl --output new.jsonl [--model link87/model.json]

Input rows {"turns":[{"speaker":"A","text":"..."}]}; output rows {"triples":[...]}.
All spans are zero-based UTF-16 half-open. Runtime is stdlib only and each turn
only reads current/past dialogue turns plus upstream predictions whose predicate
turn is not in the future.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from core import (build_slot_candidates, featurize_accept, featurize_link,  # noqa: E402
                  featurize_predicate, propose_recovery_predicates, valid_span)

DEFAULT_MODEL = HERE / "model.json"


def sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def linear_score(weights: list[float], features: list[str], values: dict) -> float:
    s = 0.0
    for name, w in zip(features, weights):
        v = values.get(name)
        if v:
            s += w * v
    return s


class Model:
    def __init__(self, data: dict):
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
            raise ValueError(f"bad link87 model file: {exc}") from exc
        if len(self.link_features) != len(self.link_weights):
            raise ValueError("link feature/weight mismatch")
        if len(self.accept_features) != len(self.accept_weights):
            raise ValueError("accept feature/weight mismatch")
        if len(self.pred_features) != len(self.pred_weights):
            raise ValueError("predicate feature/weight mismatch")
        if not 0.0 < self.accept_threshold < 1.0 or not 0.0 < self.pred_threshold < 1.0:
            raise ValueError("bad model threshold")

    @classmethod
    def load(cls, path: Path) -> "Model":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"model file missing: {path}")
        return cls(json.loads(path.read_text(encoding="utf-8")))


def validate_input_row(row) -> list[dict]:
    if not isinstance(row, dict) or set(row) != {"turns"}:
        raise ValueError("each input row must contain only turns")
    turns = row["turns"]
    if not isinstance(turns, list) or not turns:
        raise ValueError("turns must be a non-empty list")
    for turn in turns:
        if (not isinstance(turn, dict) or set(turn) != {"speaker", "text"}
                or not isinstance(turn["speaker"], str) or not turn["speaker"]
                or not isinstance(turn["text"], str) or not turn["text"].strip()):
            raise ValueError("bad turn schema")
        turn["text"].encode("utf-16-le", "strict")
    return turns


def normalize_base_row(obj, turns: list[dict]) -> list[dict]:
    if isinstance(obj, dict):
        raw = obj.get("triples")
    elif isinstance(obj, list):
        raw = obj
    else:
        return []
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        pred, role, span = item.get("predicate"), item.get("role"), item.get("span")
        if role not in ("actor", "theme"):
            continue
        if not (isinstance(pred, (list, tuple)) and len(pred) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in pred)):
            continue
        if not valid_span(turns, pred) or not valid_span(turns, span):
            continue
        pred = [int(x) for x in pred]
        span = [int(x) for x in span]
        if span[0] > pred[0]:
            continue
        conf = item.get("confidence", 0.5)
        if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not math.isfinite(float(conf)):
            conf = 0.5
        conf = max(0.0, min(1.0, float(conf)))
        out.append({"predicate": pred, "role": role, "span": span, "confidence": conf})
    return out


def choose_candidate(scored: list[dict]) -> int:
    return max(range(len(scored)), key=lambda i: (
        scored[i]["logit"],
        1.0 if scored[i]["cand"]["span"] == scored[i]["ctx"]["base_span"] else 0.0,
        len(scored[i]["cand"]["span"]),
        -i,
    ))


def score_slot(turns: list[dict], base_rows: list[dict], pred: list[int], role: str,
               model: Model, recovered: bool = False, base_conf: float | None = None,
               pred_meta: dict | None = None, allow_history: bool = True,
               lock_base: bool = False):
    items = build_slot_candidates(turns, base_rows, pred, role, base_conf=base_conf, recovered=recovered)
    if items:
        first_ctx = items[0]["ctx"]
        placeholder = first_ctx.get("base_span") if first_ctx.get("base_span") is not None else first_ctx.get("query_span")
        if placeholder is not None and first_ctx.get("base_type") in ("third_person", "thing_pronoun"):
            # An explicit upstream pronoun is a placeholder: learn whether to
            # bind it to a historical antecedent or leave it unresolved.
            items = [it for it in items if it["cand"]["span"] == placeholder
                     or it["cand"]["is_history"] or "prior_clause" in it["cand"]["kinds"]]
    if not allow_history:
        items = [it for it in items if not it["cand"]["is_history"]]
    if not items:
        return None, {"accepted": False, "fallback": True}
    scored = []
    for it in items:
        li = featurize_link(it)
        lg = model.link_bias + linear_score(model.link_weights, model.link_features, li)
        scored.append({"cand": it["cand"], "ctx": it["ctx"], "logit": lg, "prob": sigmoid(lg)})
    base_span_ctx = items[0]["ctx"]["base_span"]
    base_kind = items[0]["ctx"].get("base_type")
    bi = choose_candidate(scored)
    if lock_base:
        base_idx = next((i for i, x in enumerate(scored) if x["cand"]["span"] == base_span_ctx), None)
        if base_idx is None:
            return None, {"accepted": False, "fallback": True}
        bi = base_idx
    # Protect high-confidence explicit/historical upstream spans from marginal churn,
    # but always let the learned linker replace a bare third-person/thing pronoun
    # with a supported antecedent.
    if (base_span_ctx is not None and scored[bi]["cand"]["span"] != base_span_ctx
            and base_kind not in ("third_person", "thing_pronoun")):
        base_idx = next((i for i, x in enumerate(scored) if x["cand"]["span"] == base_span_ctx), None)
        if base_idx is not None and scored[bi]["logit"] - scored[base_idx]["logit"] < model.base_retain_margin:
            bi = base_idx
    best = scored[bi]
    ctx = best["ctx"]
    af = featurize_accept(ctx, scored, bi, pred_meta=pred_meta)
    al = model.accept_bias + linear_score(model.accept_weights, model.accept_features, af)
    accept_prob = sigmoid(al)
    best_kinds = set(best["cand"].get("kinds", set()))
    independent_evidence = best_kinds - {"base_slot", "base_mention"}
    if not recovered and ctx.get("has_base_slot") and not independent_evidence:
        # Conservative abstention: a same-turn slot supported only by its own
        # upstream assertion (circular base prior) has no independent syntactic
        # or historical evidence in the candidate generator.
        return None, {"accepted": False, "accept_prob": accept_prob, "best": best["cand"]["span"],
                      "reason": "no_independent_evidence"}
    threshold = model.recovered_accept_threshold if recovered else model.accept_threshold
    if accept_prob < threshold:
        return None, {"accepted": False, "accept_prob": accept_prob, "best": best["cand"]["span"]}
    base_span = ctx["base_span"]
    span = list(best["cand"]["span"])
    if base_span is not None and span == base_span:
        conf = float(ctx["base_conf"])
    else:
        hyp = float(ctx["base_conf"]) if ctx["has_base_slot"] else (0.55 if not recovered else max(0.25, float(pred_meta.get("prob", 0.6)) if pred_meta else 0.55))
        conf = hyp * max(0.35, float(best["prob"])) * (accept_prob if recovered or not ctx["has_base_slot"] else 1.0)
    out = {"predicate": list(pred), "role": role, "span": span,
           "confidence": round(max(0.0, min(1.0, conf)), 6)}
    return out, {"accepted": True, "accept_prob": accept_prob, "changed_span": span != base_span,
                 "linked_history": bool(best["cand"]["is_history"] and span != base_span),
                 "link_prob": float(best["prob"]), "recovered": bool(recovered)}


def overlaps_pred(a: list[int], b: list[int]) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def predict_dialogue(turns: list[dict], base_triples: list[dict], model: Model,
                     enable_recovery: bool = True, allow_history: bool = True,
                     reject_only: bool = False) -> tuple[list[dict], dict]:
    kept: dict[tuple, dict] = {}
    stats = {"base": len(base_triples), "kept": 0, "rejected": 0, "changed_span": 0,
             "linked_history": 0, "recovered_predicates": 0, "recovered_slots": 0,
             "rejected_no_evidence": 0,
             "accept_probs": [], "predicate_probs": []}

    def emit(out, info):
        if out is None:
            stats["rejected"] += 1
            if info.get("reason") == "no_independent_evidence":
                stats["rejected_no_evidence"] += 1
            return
        key = (tuple(out["predicate"]), out["role"])
        old = kept.get(key)
        if old is None or out["confidence"] > old["confidence"]:
            kept[key] = out
        if info.get("changed_span"):
            stats["changed_span"] += 1
        if info.get("linked_history"):
            stats["linked_history"] += 1
        if info.get("recovered"):
            stats["recovered_slots"] += 1

    for ti in range(len(turns)):
        turn_base = [tr for tr in base_triples if tr["predicate"][0] == ti]
        preds = []
        for tr in turn_base:
            p = tuple(tr["predicate"])
            if p not in preds:
                preds.append(p)
        if reject_only:
            # Ablation: keep every upstream span/confidence exactly, using the
            # learned accept head only to drop unsupported slots.
            for tr in turn_base:
                out, info = score_slot(turns, base_triples, tr["predicate"], tr["role"], model,
                                       allow_history=allow_history, lock_base=True)
                if info.get("accept_prob") is not None:
                    stats["accept_probs"].append(info["accept_prob"])
                if out is not None:
                    emit(dict(tr), {"changed_span": False, "linked_history": False, "recovered": False})
                else:
                    if info.get("reason") == "no_independent_evidence":
                        emit(out, info)
                    else:
                        stats["rejected"] += 1
            continue
        # 1) rerank/complete every upstream predicate slot (both roles; missing role is synthesized)
        for p in preds:
            pred_slots = []
            base_roles = {tr["role"] for tr in turn_base if tuple(tr["predicate"]) == p}
            for role in ("actor", "theme"):
                out, info = score_slot(turns, base_triples, list(p), role, model, allow_history=allow_history)
                if info.get("accept_prob") is not None:
                    stats["accept_probs"].append(info["accept_prob"])
                pred_slots.append((role, out, info))
            # If upstream asserted this predicate but every asserted role was
            # rejected, do not invent a replacement role for that bad frame.
            if base_roles and not any(out is not None and role in base_roles for role, out, _ in pred_slots):
                for role, out, info in pred_slots:
                    if out is not None:
                        stats["rejected"] += 1
                continue
            for role, out, info in pred_slots:
                emit(out, info)
        # 2) event recovery for missing upstream frames
        if enable_recovery and ((not preds and model.recover_empty) or (preds and model.recover_partial)):
            props = propose_recovery_predicates(turns, ti)
            scored_props = []
            for it in props:
                pf = featurize_predicate(it, turns)
                lg = model.pred_bias + linear_score(model.pred_weights, model.pred_features, pf)
                prob = sigmoid(lg)
                scored_props.append((prob, it))
            scored_props.sort(key=lambda x: (-x[0], x[1]["a"], -(x[1]["b"] - x[1]["a"])))
            taken = []
            threshold = model.pred_threshold if not preds else max(model.pred_threshold, model.recover_partial_threshold)
            for prob, it in scored_props:
                if len(taken) >= model.max_recovered_per_turn:
                    break
                if prob < threshold:
                    continue
                pspan = it["predicate"]
                if any(overlaps_pred(pspan, list(p)) for p in preds) or any(overlaps_pred(pspan, list(p)) for p in taken):
                    continue
                accepted_any = False
                child_stats = []
                for role in ("actor", "theme"):
                    out, info = score_slot(turns, base_triples, pspan, role, model, recovered=True,
                                           base_conf=0.60, pred_meta={"prob": prob, "score": it["score"]},
                                           allow_history=allow_history)
                    if info.get("accept_prob") is not None:
                        stats["accept_probs"].append(info["accept_prob"])
                    if out is not None:
                        # include recovery confidence as product of predicate and slot evidence
                        out["confidence"] = round(max(0.0, min(1.0, float(out["confidence"]) * prob)), 6)
                        accepted_any = True
                        emit(out, info)
                    else:
                        child_stats.append(info)
                if accepted_any:
                    taken.append(pspan)
                    stats["recovered_predicates"] += 1
                    stats["predicate_probs"].append([pspan, prob])
                elif child_stats:
                    stats["rejected"] += 0
    triples = sorted(kept.values(), key=lambda t: (
        t["predicate"][0], t["predicate"][1], t["predicate"][2],
        0 if t["role"] == "actor" else 1, t["span"][0], t["span"][1], t["span"][2]))
    stats["kept"] = len(triples)
    return triples, stats


def load_dialogues(path: Path) -> list[list[dict]]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(validate_input_row(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"invalid input line {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("input is empty")
    return rows


def load_base_rows(path: Path, dialogues: list[list[dict]]):
    lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    aligned, fallbacks = [], []
    for i, turns in enumerate(dialogues):
        if i >= len(lines):
            aligned.append([])
            fallbacks.append({"row": i, "reason": "missing_base_row"})
            continue
        try:
            obj = json.loads(lines[i])
        except Exception:
            aligned.append([])
            fallbacks.append({"row": i, "reason": "invalid_base_json"})
            continue
        norm = normalize_base_row(obj, turns)
        if not norm and obj not in ([], {}, None) and not (isinstance(obj, dict) and obj.get("triples") == []):
            fallbacks.append({"row": i, "reason": "unusable_or_dropped_triples"})
        aligned.append(norm)
    extras = max(0, len(lines) - len(dialogues))
    return aligned, fallbacks, extras


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="link87 causal cross-turn entity reranker")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--no-recovery", action="store_true")
    parser.add_argument("--no-history", action="store_true", help="diagnostic ablation only")
    parser.add_argument("--reject-only", action="store_true", help="diagnostic ablation only")
    parser.add_argument("--stats-json", type=Path, default=None)
    args = parser.parse_args(argv)
    source = args.input.resolve()
    base_path = args.base.resolve()
    target = args.output.resolve()
    if args.stats_json:
        sp = args.stats_json.resolve()
        if sp == target:
            raise ValueError("stats and prediction outputs must be distinct")
        if sp.exists():
            raise FileExistsError(sp)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not base_path.is_file():
        raise FileNotFoundError(base_path)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {target}")
    model = Model.load(args.model)
    dialogues = load_dialogues(source)
    bases, fallbacks, extras = load_base_rows(base_path, dialogues)
    if extras:
        print(f"warning: ignored {extras} extra base line(s)", file=sys.stderr)
    output_rows = []
    totals = {"dialogues": len(dialogues), "base": 0, "kept": 0, "rejected": 0, "changed_span": 0,
              "linked_history": 0, "recovered_predicates": 0, "recovered_slots": 0,
              "rejected_no_evidence": 0}
    all_probs = []
    for turns, base_triples in zip(dialogues, bases):
        triples, stats = predict_dialogue(turns, base_triples, model,
                                          enable_recovery=(not args.no_recovery and not args.reject_only),
                                          allow_history=not args.no_history,
                                          reject_only=args.reject_only)
        output_rows.append({"triples": triples})
        for k in ("base", "kept", "rejected", "changed_span", "linked_history", "recovered_predicates", "recovered_slots", "rejected_no_evidence"):
            totals[k] += stats[k]
        all_probs.extend(p for p in stats["accept_probs"] if p is not None)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {"version": "link87-v1", "totals": totals, "base_fallbacks": fallbacks,
               "extra_base_lines": extras,
               "accept_prob_p50": round(statistics.median(all_probs), 6) if all_probs else None}
    if args.stats_json:
        sp = args.stats_json.resolve()
        sp.parent.mkdir(parents=True, exist_ok=True)
        with sp.open("x", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    else:
        print(json.dumps(summary, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

