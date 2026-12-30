"""Aggregate candidate coverage statistics for HEART S89 offline diagnosis.

Usage:
  python -B -X utf8 diagnosis89/coverage.py \
      --input input.jsonl --gold gold.jsonl \
      --candidates candidates.jsonl --out coverage.json

Output contains only aggregate counts, ratios and SHA-256 digests. No dialogue
ids, text, spans, per-row results or answers are written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path, label: str) -> list[dict]:
    rows = []
    try:
        with path.open("r", encoding="utf-8") as fp:
            for number, line in enumerate(fp, 1):
                if not line.strip():
                    raise ValueError(f"{label}: empty line at {number}")
                try:
                    row = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError(f"{label}: invalid JSON at line {number}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{label}: row must be an object at line {number}")
                rows.append(row)
    except OSError as exc:
        raise ValueError(f"{label}: cannot read file") from exc
    return rows


def utf16_units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def valid_u16_span(text: str, start: int, end: int) -> tuple[bool, str | None]:
    units = utf16_units(text)
    if start < 0 or end < 0 or start > units or end > units:
        return False, "out_of_range"
    if start >= end:
        return False, "bad_range"
    raw = text.encode("utf-16-le")
    try:
        raw[2 * start:2 * end].decode("utf-16-le", "strict")
    except UnicodeDecodeError:
        return False, "surrogate_split"
    return True, None


def validate_predicate(turns: list[dict], value) -> tuple[tuple[int, int, int] | None, str | None]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None, "bad_shape"
    if any(isinstance(x, bool) or not isinstance(x, int) for x in value):
        return None, "non_integer"
    turn, start, end = value
    if not (0 <= turn < len(turns)):
        return None, "turn_out_of_range"
    text = turns[turn].get("text")
    if not isinstance(text, str):
        return None, "turn_out_of_range"
    ok, reason = valid_u16_span(text, start, end)
    if not ok:
        return None, reason
    return (turn, start, end), None


def validate_input_row(row: dict, index: int) -> list[dict]:
    turns = row.get("turns")
    if not isinstance(turns, list):
        raise ValueError(f"input: invalid turns at line {index}")
    out = []
    for turn in turns:
        if not isinstance(turn, dict) or not isinstance(turn.get("text"), str):
            raise ValueError(f"input: invalid turn at line {index}")
        out.append(turn)
    return out


def validate_gold_row(row: dict, index: int) -> tuple[list[dict], list[tuple[int, int, int]]]:
    triples = row.get("triples")
    if not isinstance(triples, list):
        raise ValueError(f"gold: invalid triples at line {index}")
    history = []
    for triple in triples:
        if not isinstance(triple, dict):
            raise ValueError(f"gold: invalid triple at line {index}")
        pred, span = triple.get("predicate"), triple.get("span")
        if not (isinstance(pred, (list, tuple)) and len(pred) == 3
                and all(isinstance(x, int) and not isinstance(x, bool) for x in pred)):
            raise ValueError(f"gold: invalid predicate at line {index}")
        if not (isinstance(span, (list, tuple)) and len(span) == 3
                and all(isinstance(x, int) and not isinstance(x, bool) for x in span)):
            raise ValueError(f"gold: invalid span at line {index}")
        history.append((tuple(pred), tuple(span)))
    return triples, history


def numeric_summary(values: list[int]) -> dict:
    if not values:
        return {"min": 0, "max": 0, "mean": 0.0, "total": 0}
    return {
        "min": min(values),
        "max": max(values),
        "mean": round(sum(values) / len(values), 6),
        "total": sum(values),
    }


def ratio(num: int, den: int) -> float | None:
    return round(num / den, 6) if den else None


def compute(inputs: list[dict], golds: list[dict], candidates: list[dict]) -> dict:
    if not (len(inputs) == len(golds) == len(candidates)):
        raise ValueError(
            f"line count mismatch: input={len(inputs)} gold={len(golds)} candidates={len(candidates)}"
        )
    invalid_reasons: Counter[str] = Counter()
    raw_per, unique_per = [], []
    candidate_raw = 0
    candidate_valid_raw = 0
    candidate_unique = 0
    candidate_duplicates = 0
    gold_triples_total = 0
    gold_predicates_total = 0
    exact_hits_total = 0
    historical_triples_total = 0
    historical_gold_predicates_total = 0
    historical_exact_hits_total = 0
    historical_triple_hits_total = 0
    turns_total = 0
    domains: dict[str, dict] = {}

    for index, (inp, gold, cand) in enumerate(zip(inputs, golds, candidates), 1):
        turns = validate_input_row(inp, index)
        turns_total += len(turns)
        triples, parsed_gold = validate_gold_row(gold, index)
        if "predicates" not in cand:
            raise ValueError(f"candidates: missing predicates at line {index}")
        raw_preds = cand.get("predicates")
        if not isinstance(raw_preds, list):
            raise ValueError(f"candidates: predicates must be a list at line {index}")

        gold_preds: set[tuple[int, int, int]] = set()
        historical_preds: set[tuple[int, int, int]] = set()
        historical_triple_preds: list[tuple[int, int, int]] = []
        for triple, (pred, span) in zip(triples, parsed_gold):
            gold_preds.add(pred)
            if span[0] < pred[0]:
                historical_preds.add(pred)
                historical_triple_preds.append(pred)

        valid_set: set[tuple[int, int, int]] = set()
        raw_count = len(raw_preds)
        valid_raw_count = 0
        candidate_raw += raw_count
        for value in raw_preds:
            parsed, reason = validate_predicate(turns, value)
            if reason is not None:
                invalid_reasons[reason] += 1
                continue
            valid_raw_count += 1
            valid_set.add(parsed)
        candidate_valid_raw += valid_raw_count
        candidate_unique += len(valid_set)
        candidate_duplicates += valid_raw_count - len(valid_set)
        raw_per.append(raw_count)
        unique_per.append(len(valid_set))

        hits = gold_preds & valid_set
        hist_hits = historical_preds & valid_set
        hist_triple_hits = sum(1 for pred in historical_triple_preds if pred in valid_set)
        gold_triples_total += len(triples)
        gold_predicates_total += len(gold_preds)
        exact_hits_total += len(hits)
        historical_triples_total += len(historical_triple_preds)
        historical_gold_predicates_total += len(historical_preds)
        historical_exact_hits_total += len(hist_hits)
        historical_triple_hits_total += hist_triple_hits

        domain = gold.get("domain")
        if isinstance(domain, str) and domain:
            bucket = domains.setdefault(domain, {
                "dialogues": 0, "gold_triples": 0, "gold_predicates": 0,
                "exact_hits": 0, "historical_gold_predicates": 0,
                "historical_exact_hits": 0, "historical_triples": 0,
                "historical_triple_hits": 0,
            })
            bucket["dialogues"] += 1
            bucket["gold_triples"] += len(triples)
            bucket["gold_predicates"] += len(gold_preds)
            bucket["exact_hits"] += len(hits)
            bucket["historical_gold_predicates"] += len(historical_preds)
            bucket["historical_exact_hits"] += len(hist_hits)
            bucket["historical_triples"] += len(historical_triple_preds)
            bucket["historical_triple_hits"] += hist_triple_hits

    invalid_total = candidate_raw - candidate_valid_raw
    result = {
        "dialogues": len(inputs),
        "turns": turns_total,
        "gold_triples": gold_triples_total,
        "gold_predicates": gold_predicates_total,
        "candidate_raw": candidate_raw,
        "candidate_valid_raw": candidate_valid_raw,
        "candidate_unique": candidate_unique,
        "candidate_duplicates": candidate_duplicates,
        "candidate_invalid": invalid_total,
        "invalid_reasons": dict(sorted(invalid_reasons.items())),
        "candidate_position_legal_rate": ratio(candidate_valid_raw, candidate_raw),
        "candidate_raw_per_dialogue": numeric_summary(raw_per),
        "candidate_unique_per_dialogue": numeric_summary(unique_per),
        "exact_hits": exact_hits_total,
        "exact_misses": gold_predicates_total - exact_hits_total,
        "exact_recall": ratio(exact_hits_total, gold_predicates_total),
        "extra_candidates": candidate_unique - exact_hits_total,
        "candidate_precision": ratio(exact_hits_total, candidate_unique),
        "historical_triples": historical_triples_total,
        "historical_gold_predicates": historical_gold_predicates_total,
        "historical_exact_hits": historical_exact_hits_total,
        "historical_exact_misses": historical_gold_predicates_total - historical_exact_hits_total,
        "historical_recall": ratio(historical_exact_hits_total, historical_gold_predicates_total),
        "historical_triple_hits": historical_triple_hits_total,
        "historical_triple_hit_rate": ratio(historical_triple_hits_total, historical_triples_total),
    }
    if domains:
        for bucket in domains.values():
            bucket["exact_recall"] = ratio(bucket["exact_hits"], bucket["gold_predicates"])
            bucket["historical_recall"] = ratio(
                bucket["historical_exact_hits"], bucket["historical_gold_predicates"]
            )
        result["domains"] = dict(sorted(domains.items()))
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        inputs = read_jsonl(args.input, "input")
        golds = read_jsonl(args.gold, "gold")
        candidates = read_jsonl(args.candidates, "candidates")
        result = compute(inputs, golds, candidates)
        result["input_sha256"] = sha256_file(args.input)
        result["gold_sha256"] = sha256_file(args.gold)
        result["candidates_sha256"] = sha256_file(args.candidates)
        payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
        return 0
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
