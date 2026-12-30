"""Development-only ablation for link87.

Reads the explicitly authorized V70 talkDev diagnostic split, never a blind or
retained set. Gold is used only after all predictions have been produced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from rerank import DEFAULT_MODEL, Model, normalize_base_row, predict_dialogue, validate_input_row  # noqa: E402


def load_jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def triple_key(t: dict) -> tuple[tuple[int, ...], str, tuple[int, ...]]:
    return (tuple(int(x) for x in t["predicate"]), str(t["role"]), tuple(int(x) for x in t["span"]))


def gold_keys(row: dict) -> set[tuple[tuple[int, ...], str, tuple[int, ...]]]:
    out = set()
    for t in row.get("triples", []):
        if t.get("role") in ("actor", "theme") and isinstance(t.get("predicate"), list) and isinstance(t.get("span"), list):
            out.add((tuple(int(x) for x in t["predicate"]), str(t["role"]), tuple(int(x) for x in t["span"])))
    return out


def prf(pred: set, gold: set) -> dict:
    tp = len(pred & gold)
    fp = len(pred - gold)
    fn = len(gold - pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 6), "recall": round(r, 6), "f1": round(f, 6)}


def evaluate_outputs(outputs, dialog_rows, gold_rows) -> dict:
    pred_all, gold_all = set(), set()
    pred_hist, gold_hist = set(), set()
    by_role = {"actor": [set(), set()], "theme": [set(), set()]}
    per_dialogue_exact = 0
    for di, (out, turns, grow) in enumerate(zip(outputs, dialog_rows, gold_rows)):
        pred = {triple_key(t) for t in out.get("triples", [])}
        gold = gold_keys(grow)
        for t in pred:
            key = (di, tuple(t[0]), t[1], tuple(t[2]))
            pred_all.add(key)
            by_role[t[1]][0].add(key)
            if t[2][0] < t[0][0]:
                pred_hist.add(key)
        for t in gold:
            key = (di, tuple(t[0]), t[1], tuple(t[2]))
            gold_all.add(key)
            by_role[t[1]][1].add(key)
            if t[2][0] < t[0][0]:
                gold_hist.add(key)
        if pred == gold:
            per_dialogue_exact += 1
    result = prf(pred_all, gold_all)
    result.update({
        "pred": len(pred_all), "gold": len(gold_all),
        "exact_dialogues": per_dialogue_exact, "dialogues": len(dialog_rows),
        "history_gold": len(gold_hist), "history_hits": len(pred_hist & gold_hist),
        "history_pred": len(pred_hist),
        "actor": prf(*by_role["actor"]), "theme": prf(*by_role["theme"]),
    })
    return result


def run_mode(mode: str, dialog_rows, base_rows, model: Model):
    outputs = []
    totals = {"rejected": 0, "rejected_no_evidence": 0, "changed_span": 0, "linked_history": 0,
              "recovered_predicates": 0, "recovered_slots": 0}
    timings = []
    for turns, base in zip(dialog_rows, base_rows):
        t0 = time.perf_counter()
        if mode == "upstream_base":
            triple_list = sorted((dict(t) for t in base), key=lambda t: (
                t["predicate"][0], t["predicate"][1], t["predicate"][2],
                0 if t["role"] == "actor" else 1, t["span"][0], t["span"][1], t["span"][2]))
            stats = {}
        elif mode == "reject_only":
            triple_list, stats = predict_dialogue(turns, base, model, reject_only=True)
        elif mode == "link_only":
            triple_list, stats = predict_dialogue(turns, base, model, enable_recovery=False)
        elif mode == "no_history":
            triple_list, stats = predict_dialogue(turns, base, model, allow_history=False)
        elif mode == "full":
            triple_list, stats = predict_dialogue(turns, base, model)
        else:
            raise ValueError(mode)
        timings.append((time.perf_counter() - t0) * 1000.0)
        outputs.append({"triples": triple_list})
        for k in totals:
            totals[k] += int(stats.get(k, 0))
    return outputs, totals, timings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="link87 authorized talkDev ablation")
    ap.add_argument("--input", type=Path, default=ROOT.parent / "HEART-R7-V66-Local" / "v70" / "talkDev" / "input.jsonl")
    ap.add_argument("--gold", type=Path, default=ROOT.parent / "HEART-R7-V66-Local" / "v70" / "talkDev" / "gold.jsonl")
    ap.add_argument("--base", type=Path, default=ROOT / "tmp" / "link87" / "base_talkDev.jsonl")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--report", type=Path, default=HERE / "ablation_report.json")
    ap.add_argument("--timing-repeats", type=int, default=5)
    args = ap.parse_args(argv)
    raw_in = load_jsonl(args.input)
    gold = load_jsonl(args.gold)
    raw_base = load_jsonl(args.base)
    if len(raw_in) != len(gold) or len(raw_in) != len(raw_base) or not raw_in:
        raise ValueError("input/gold/base must be non-empty and aligned")
    dialog_rows = [validate_input_row(row) for row in raw_in]
    base_rows = [normalize_base_row(row, turns) for row, turns in zip(raw_base, dialog_rows)]
    model = Model.load(args.model)
    modes = ["upstream_base", "reject_only", "link_only", "no_history", "full"]
    results = {}
    full_outputs = None
    for mode in modes:
        outputs, totals, timings = run_mode(mode, dialog_rows, base_rows, model)
        metrics = evaluate_outputs(outputs, dialog_rows, gold)
        results[mode] = {"metrics": metrics, "stats": totals, "median_ms": round(statistics.median(timings), 4)}
        if mode == "full":
            full_outputs = outputs
    # Repeated timing is isolated from correctness evaluation.
    repeats = max(1, args.timing_repeats)
    full_ms = []
    for _ in range(repeats):
        _, _, timings = run_mode("full", dialog_rows, base_rows, model)
        full_ms.extend(timings)
    report = {
        "kind": "authorized_dev_diagnostic_not_independent_acceptance",
        "model": str(args.model.name), "model_sha256": sha(args.model),
        "input_sha256": sha(args.input), "gold_sha256": sha(args.gold), "base_sha256": sha(args.base),
        "dialogues": len(dialog_rows), "modes": results,
        "full_runtime_ms": {"repeats": repeats, "median_per_dialogue": round(statistics.median(full_ms), 4),
                            "p95_per_dialogue": round(sorted(full_ms)[max(0, int(len(full_ms) * 0.95) - 1)], 4),
                            "total_ms_median_run": round(sum(full_ms[:len(dialog_rows)]), 4)},
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"modes": {m: results[m]["metrics"] for m in modes}, "full_runtime_ms": report["full_runtime_ms"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
