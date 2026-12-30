"""Two lightweight local statistical routes for predicate candidates."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable

from .data import gold_spans, load_split
from .features import (
    SpanCandidate,
    candidate_to_public,
    generate_seed_candidates,
    is_content_char,
    suppress_local_non_event,
    ngram_features,
    route_a_features,
    turn_indices,
)


@dataclass
class SparseLogistic:
    weights: dict[str, float]
    bias: float = 0.0

    def score(self, features: dict[str, float]) -> float:
        value = self.bias
        for name, amount in features.items():
            value += self.weights.get(name, 0.0) * amount
        if value >= 0:
            exp_value = math.exp(-min(value, 60.0))
            return 1.0 / (1.0 + exp_value)
        exp_value = math.exp(max(value, -60.0))
        return exp_value / (1.0 + exp_value)


def fit_logistic(
    rows: list[tuple[dict[str, float], int]],
    *,
    epochs: int = 24,
    learning_rate: float = 0.22,
    l2: float = 0.0008,
    positive_weight: float = 1.0,
) -> SparseLogistic:
    if not rows:
        return SparseLogistic({})
    weights: dict[str, float] = {}
    bias = 0.0
    for epoch in range(epochs):
        rate = learning_rate / (1.0 + epoch * 0.055)
        for features, label in rows:
            value = bias
            for name, amount in features.items():
                value += weights.get(name, 0.0) * amount
            if value >= 0:
                exp_value = math.exp(-min(value, 60.0))
                probability = 1.0 / (1.0 + exp_value)
            else:
                exp_value = math.exp(max(value, -60.0))
                probability = exp_value / (1.0 + exp_value)
            error = (probability - float(label)) * (positive_weight if label else 1.0)
            bias -= rate * error
            for name, amount in features.items():
                old = weights.get(name, 0.0)
                weights[name] = old - rate * (error * amount + l2 * old)
    return SparseLogistic(weights, bias)


def _candidate_from_gold(row: dict, span: tuple[int, int, int]) -> SpanCandidate:
    turn, start, end = span
    text = row["turns"][turn]["text"]
    return SpanCandidate(turn, start, end, text[start:end], "explicit", ("gold_pool_seed",))


def _route_a_training_rows(rows: Iterable[dict]) -> list[tuple[dict[str, float], int]]:
    training: list[tuple[dict[str, float], int]] = []
    for row in rows:
        gold = set(gold_spans(row))
        pool = {candidate.key: candidate for candidate in generate_seed_candidates(row["turns"])}
        for span in gold:
            pool.setdefault(span, _candidate_from_gold(row, span))
        for candidate in pool.values():
            training.append((route_a_features(row["turns"], candidate), int(candidate.key in gold)))
    return training


def _route_b_training_rows(rows: Iterable[dict], max_span_len: int = 4) -> list[tuple[dict[str, float], int]]:
    training: list[tuple[dict[str, float], int]] = []
    for row in rows:
        gold = set(gold_spans(row))
        for turn_index, turn in enumerate(row["turns"]):
            text = turn["text"]
            for start in range(len(text)):
                if not is_content_char(text[start]):
                    continue
                for end in range(start + 1, min(len(text), start + max_span_len) + 1):
                    surface = text[start:end]
                    if not all(is_content_char(char) for char in surface):
                        break
                    span = (turn_index, start, end)
                    training.append((ngram_features(text, start, end), int(span in gold)))
    return training


def _kind_for_surface(surface: str) -> str:
    if surface in {"担心", "喜欢", "相信", "知道", "记得", "觉得", "需要", "希望", "害怕", "疼", "生气", "高兴", "睡不着"}:
        return "state"
    if surface in {"打开", "放回", "关上", "搬", "摔", "贴到", "洗干净"}:
        return "implicit"
    if surface in {"来", "去", "做", "办", "好", "行", "可以", "有"}:
        return "ellipsis"
    if len(surface) >= 2:
        return "compound"
    return "explicit"


def _route_b_pool(turns: list[dict[str, str]], max_span_len: int = 4, *, start_turn: int = 0) -> list[SpanCandidate]:
    pool: list[SpanCandidate] = []
    for turn_index in turn_indices(turns, start_turn):
        turn = turns[turn_index]
        text = turn["text"]
        for start in range(len(text)):
            if not is_content_char(text[start]):
                continue
            for end in range(start + 1, min(len(text), start + max_span_len) + 1):
                surface = text[start:end]
                if not all(is_content_char(char) for char in surface):
                    break
                pool.append(SpanCandidate(turn_index, start, end, surface, _kind_for_surface(surface), ("char_ngram_boundary",)))
    return pool


def _non_overlapping_ranked(rows: list[tuple[SpanCandidate, float]], max_candidates: int) -> list[tuple[SpanCandidate, float]]:
    ordered = sorted(rows, key=lambda item: (-item[1], -len(item[0].surface), item[0].turn, item[0].start, item[0].end))
    selected: list[tuple[SpanCandidate, float]] = []
    occupied: list[tuple[int, int, int]] = []
    for candidate, score in ordered:
        if len(selected) >= max_candidates:
            break
        conflict = False
        for turn, start, end in occupied:
            if turn == candidate.turn and candidate.start < end and start < candidate.end:
                conflict = True
                break
        if conflict:
            continue
        selected.append((candidate, score))
        occupied.append(candidate.key)
    return sorted(selected, key=lambda item: (item[0].turn, item[0].start, item[0].end))


@dataclass
class PredicateModels:
    route_a: SparseLogistic
    route_b: SparseLogistic
    train_rows: int
    route_b_max_span_len: int = 4

    @classmethod
    def train(cls, rows: list[dict] | None = None) -> "PredicateModels":
        rows = rows if rows is not None else load_split("train")
        route_a_rows = _route_a_training_rows(rows)
        route_b_rows = _route_b_training_rows(rows)
        return cls(
            route_a=fit_logistic(route_a_rows, epochs=28, learning_rate=0.2),
            route_b=fit_logistic(route_b_rows, epochs=22, learning_rate=0.16, positive_weight=4.0),
            train_rows=len(rows),
        )

    def score_route_a(self, turns: list[dict[str, str]], threshold: float = 0.32, max_candidates: int = 48,
                      *, start_turn: int = 0) -> list[tuple[SpanCandidate, float]]:
        pool = generate_seed_candidates(turns, start_turn=start_turn)
        composed = [candidate for candidate in pool if "compositional_verb" in candidate.evidence]
        scored = []
        for candidate in pool:
            if suppress_local_non_event(text := turns[candidate.turn]["text"], candidate.start, candidate.end):
                continue
            if any(
                full.turn == candidate.turn
                and full.start <= candidate.start
                and candidate.end <= full.end
                and full.key != candidate.key
                for full in composed
            ):
                continue
            score = self.route_a.score(route_a_features(turns, candidate))
            if score >= threshold:
                scored.append((candidate, score))
        return _non_overlapping_ranked(scored, max_candidates)

    def score_route_b(self, turns: list[dict[str, str]], threshold: float = 0.52, max_candidates: int = 48,
                      *, start_turn: int = 0) -> list[tuple[SpanCandidate, float]]:
        scored = []
        for candidate in _route_b_pool(turns, self.route_b_max_span_len, start_turn=start_turn):
            text = turns[candidate.turn]["text"]
            if suppress_local_non_event(text, candidate.start, candidate.end):
                continue
            score = self.route_b.score(ngram_features(text, candidate.start, candidate.end))
            if score >= threshold:
                scored.append((candidate, score))
        return _non_overlapping_ranked(scored, max_candidates)

    def score(self, turns: list[dict[str, str]], route: str = "ensemble", threshold: float | None = None,
              max_candidates: int = 48, *, start_turn: int = 0) -> list[dict]:
        if route not in {"a", "b", "ensemble"}:
            raise ValueError("route must be one of 'a', 'b', or 'ensemble'")
        if route == "a":
            threshold_a = 0.32 if threshold is None else threshold
            rows = self.score_route_a(turns, threshold_a, max_candidates, start_turn=start_turn)
        elif route == "b":
            threshold_b = 0.35 if threshold is None else threshold
            rows = self.score_route_b(turns, threshold_b, max_candidates, start_turn=start_turn)
        else:
            threshold_a = 0.32 if threshold is None else threshold
            threshold_b = 0.35 if threshold is None else threshold
            primary = self.score_route_a(turns, threshold_a, max_candidates, start_turn=start_turn)
            supplement = self.score_route_b(turns, threshold_b, max_candidates, start_turn=start_turn)
            rows = list(primary)
            occupied = [candidate.key for candidate, _ in rows]
            for candidate, score in sorted(supplement, key=lambda item: (-item[1], item[0].turn, item[0].start)):
                if len(rows) >= max_candidates:
                    break
                if any(
                    turn == candidate.turn and candidate.start < end and start < candidate.end
                    for turn, start, end in occupied
                ):
                    continue
                rows.append((candidate, score))
                occupied.append(candidate.key)
            rows.sort(key=lambda item: (item[0].turn, item[0].start, item[0].end))
        return [candidate_to_public(candidate, score, turns[candidate.turn]["text"]) for candidate, score in rows]

    def pool(self, turns: list[dict[str, str]], route: str) -> list[SpanCandidate]:
        if route == "a":
            return generate_seed_candidates(turns)
        if route == "b":
            return _route_b_pool(turns, self.route_b_max_span_len)
        if route == "ensemble":
            merged = {candidate.key: candidate for candidate in generate_seed_candidates(turns)}
            merged.update({candidate.key: candidate for candidate in _route_b_pool(turns, self.route_b_max_span_len)})
            return list(merged.values())
        raise ValueError("route must be one of 'a', 'b', or 'ensemble'")


def exact_metrics(models: PredicateModels, rows: list[dict], route: str, threshold: float | None = None) -> dict[str, float]:
    gold_count = 0
    hit_count = 0
    predicted_count = 0
    for row in rows:
        gold = set(gold_spans(row))
        predicted = {
            tuple(item["span"])
            for item in models.score(row["turns"], route=route, threshold=threshold, max_candidates=64)
        }
        gold_count += len(gold)
        hit_count += len(gold & predicted)
        predicted_count += len(predicted)
    precision = hit_count / predicted_count if predicted_count else 0.0
    recall = hit_count / gold_count if gold_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gold": float(gold_count),
        "predicted": float(predicted_count),
        "hits": float(hit_count),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def oracle_metrics(models: PredicateModels, rows: list[dict]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for route in ("a", "b", "ensemble"):
        gold_count = 0
        hits = 0
        for row in rows:
            gold = set(gold_spans(row))
            pool = {candidate.key for candidate in models.pool(row["turns"], route)}
            gold_count += len(gold)
            hits += len(gold & pool)
        result[route] = {"gold": float(gold_count), "pool_hits": float(hits), "oracle_recall": hits / gold_count if gold_count else 0.0}
    return result


def threshold_scan(models: PredicateModels, rows: list[dict], route: str = "ensemble", thresholds: Iterable[float] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)) -> list[dict[str, float]]:
    result = []
    for threshold in thresholds:
        metrics = exact_metrics(models, rows, route, threshold)
        result.append({"threshold": float(threshold), **metrics})
    return result


def evaluate_routes(models: PredicateModels | None = None) -> dict[str, dict[str, float]]:
    models = models or PredicateModels.train()
    rows = load_split("dev")
    return {route: exact_metrics(models, rows, route) for route in ("a", "b", "ensemble")}
