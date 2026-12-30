"""HEART R7 S86 causal86: causal offline historical role reranker with NULL rejection.

Usage:
  parser-venv python -B -X utf8 rank86/rerank.py \
      --input dialogue.jsonl --base upstream-current.jsonl --output new.jsonl

Input rows follow lab85/predict85.py
({"turns":[{"speaker":"A","text":"..."},...]}); base rows are arbitrary
upstream role predictions {"triples":[{"predicate":[t,s,e],
"role":"actor"|"theme","span":[t,s,e],"confidence":0..1},...]}.
Output has the same {"triples":[...]} shape as lab85/predict85.py.

Processing is causal per turn: turn t only reads turns <= t, never future
turns and never any gold/label file.  Offline stdlib only at runtime.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from causal_core import (build_candidates, featurize_accept, featurize_link,  # noqa: E402
                         valid_span)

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
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"bad causal86 model file: {exc}") from exc
        if len(self.link_features) != len(self.link_weights):
            raise ValueError("link feature/weight length mismatch")
        if len(self.accept_features) != len(self.accept_weights):
            raise ValueError("accept feature/weight length mismatch")
        if not 0.0 < self.accept_threshold < 1.0:
            raise ValueError("bad accept threshold")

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
    """Accept {"triples":[...]} or a bare list; drop malformed individual triples."""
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
        pred = item.get("predicate")
        role = item.get("role")
        span = item.get("span")
        if role not in ("actor", "theme"):
            continue
        if not (isinstance(pred, (list, tuple)) and len(pred) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in pred)):
            continue
        if not valid_span(turns, pred) or not valid_span(turns, span):
            continue
        pred = [int(x) for x in pred]
        span = [int(x) for x in span]
        # Current-role predictions may resolve to earlier turns only; reject future argument spans.
        if span[0] > pred[0]:
            continue
        conf = item.get("confidence", 0.5)
        if not isinstance(conf, (int, float)) or isinstance(conf, bool) or not math.isfinite(float(conf)):
            conf = 0.5
        conf = max(0.0, min(1.0, float(conf)))
        out.append({"predicate": pred, "role": role, "span": span, "confidence": conf})
    return out


def rerank_slot(turns: list[dict], base_rows: list[dict], triple: dict, model: Model):
    items = build_candidates(turns, base_rows, triple)
    if not items:
        return None, {"accepted": False, "fallback": True}
    scored = []
    for item in items:
        li = featurize_link(item)
        logit = model.link_bias + linear_score(model.link_weights, model.link_features, li)
        prob = sigmoid(logit)
        scored.append({"cand": item["cand"], "logit": logit, "prob": prob})
    # deterministic argmax: higher logit, then base, then longer span
    best_idx = max(range(len(scored)), key=lambda i: (
        scored[i]["logit"],
        scored[i]["cand"].get("is_base", 0.0),
        len(scored[i]["cand"]["span"]),
        -i,
    ))
    best = scored[best_idx]
    ctx = items[best_idx]["ctx"]
    af = featurize_accept(ctx, scored, best_idx)
    a_logit = model.accept_bias + linear_score(model.accept_weights, model.accept_features, af)
    accept_prob = sigmoid(a_logit)
    if accept_prob < model.accept_threshold:
        return None, {"accepted": False, "accept_prob": accept_prob}
    base_span = triple["span"]
    span = list(best["cand"]["span"])
    base_conf = float(triple.get("confidence", 0.5))
    if span == base_span:
        conf = base_conf
    else:
        conf = base_conf * max(0.35, float(best["prob"]))
    out = {
        "predicate": list(triple["predicate"]),
        "role": triple["role"],
        "span": span,
        "confidence": round(max(0.0, min(1.0, conf)), 6),
    }
    return out, {
        "accepted": True,
        "accept_prob": accept_prob,
        "changed_span": span != base_span,
        "best_is_history": bool(best["cand"].get("is_history", 0.0)),
        "link_prob": float(best["prob"]),
    }


def predict_dialogue(turns: list[dict], base_triples: list[dict], model: Model):
    kept: dict[tuple, dict] = {}
    stats = {"base": len(base_triples), "kept": 0, "rejected": 0,
             "changed_span": 0, "linked_history": 0, "accept_probs": []}
    for triple in base_triples:
        out, info = rerank_slot(turns, base_triples, triple, model)
        stats["accept_probs"].append(info.get("accept_prob"))
        if out is None:
            stats["rejected"] += 1
            continue
        key = (tuple(out["predicate"]), out["role"], tuple(out["span"]))
        old = kept.get(key)
        if old is None or out["confidence"] > old["confidence"]:
            kept[key] = out
        if info.get("changed_span"):
            stats["changed_span"] += 1
        if info.get("best_is_history") and info.get("changed_span"):
            stats["linked_history"] += 1
    triples = sorted(kept.values(), key=lambda t: (
        t["predicate"][0], t["predicate"][1], t["predicate"][2],
        0 if t["role"] == "actor" else 1, t["span"][0], t["span"][1], t["span"][2],
    ))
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
    """Return normalized base rows aligned to dialogues; missing/corrupt -> empty."""
    lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    aligned = []
    fallbacks = []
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
    parser = argparse.ArgumentParser(description="causal86 causal historical role reranker")
    parser.add_argument("--input", type=Path, required=True, help="dialogue jsonl (turns)")
    parser.add_argument("--base", type=Path, required=True, help="upstream current-turn predictions jsonl")
    parser.add_argument("--output", type=Path, required=True, help="new predictions jsonl")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--stats-json", type=Path, default=None, help="optional run summary (kept out of output)")
    args = parser.parse_args(argv)
    source = args.input.resolve()
    base_path = args.base.resolve()
    target = args.output.resolve()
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
    totals = {"dialogues": len(dialogues), "base": 0, "kept": 0, "rejected": 0,
              "changed_span": 0, "linked_history": 0}
    all_probs = []
    for turns, base_triples in zip(dialogues, bases):
        triples, stats = predict_dialogue(turns, base_triples, model)
        output_rows.append({"triples": triples})
        totals["base"] += stats["base"]
        totals["kept"] += stats["kept"]
        totals["rejected"] += stats["rejected"]
        totals["changed_span"] += stats["changed_span"]
        totals["linked_history"] += stats["linked_history"]
        all_probs.extend(p for p in stats["accept_probs"] if p is not None)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "version": "causal86-v1",
        "totals": totals,
        "base_fallbacks": fallbacks,
        "extra_base_lines": extras,
        "accept_prob_p50": round(statistics.median(all_probs), 6) if all_probs else None,
    }
    if args.stats_json:
        sp = args.stats_json.resolve()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(summary, ensure_ascii=False), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
