"""Independent semi-Markov argument-span proposal study for M1.

The study is deliberately read-only.  It learns source-span boundaries from
train families, proposes the union of the three best non-overlapping segment
paths, and measures which new edges are legally reachable by the frozen role
decoder on dev.  It never replaces the production route or reads holdout
labels.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import log
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import utf16_offsets
from s90_lanes.argument.spans import CLASSIFIER, PLACE, PUNCT, TIME, animate
from scripts.study_supply93 import expected_roles, indexed, inputs, keys
from scripts.supply93 import SparseHead, pairs
from s90_lanes.argument import transfer57


MECHANISM_ID = "M1-103"
TOP_K = 3


def _category(char: str) -> str:
    if not char:
        return "boundary"
    if PUNCT.fullmatch(char):
        return "punct"
    if char.isdigit():
        return "digit"
    if "\u4e00" <= char <= "\u9fff" or "\U00020000" <= char <= "\U000323af":
        return "han"
    return "other"


def _bucket(value: int, cuts=(0, 1, 2, 4, 8)) -> str:
    for cut in cuts:
        if value <= cut:
            return str(cut)
    return ">8"


def _span_features(text: str, left: int, right: int, turn: int, turn_count: int) -> dict[str, float]:
    word = text[left:right]
    before = text[left - 1:left]
    after = text[right:right + 1]
    features: dict[str, float] = {
        "bias": 1.0,
        "width:" + _bucket(right - left, (1, 2, 3, 4, 5, 8)): 1.0,
        "first:" + _category(word[:1]): 1.0,
        "last:" + _category(word[-1:]): 1.0,
        "before:" + _category(before): 1.0,
        "after:" + _category(after): 1.0,
        "boundary:" + _category(before) + "/" + _category(after): 1.0,
        "pair:" + before + "/" + after: 1.0,
        "shape:" + "/".join(_category(c) for c in word): 1.0,
        "prefix1:" + word[:1]: 1.0,
        "prefix2:" + word[:2]: 1.0,
        "suffix1:" + word[-1:]: 1.0,
        "suffix2:" + word[-2:]: 1.0,
        "left2:" + text[max(0, left - 2):left]: 1.0,
        "right2:" + text[right:right + 2]: 1.0,
        "left3:" + text[max(0, left - 3):left]: 1.0,
        "right3:" + text[right:right + 3]: 1.0,
        "char_count:" + str(len(set(word))): 1.0,
        "marker_before:" + str(before in "把被给向对在从于里"): 1.0,
        "marker_after:" + str(after in "了着过吗呢，。！？"): 1.0,
        "left_punct": float(bool(before and PUNCT.fullmatch(before))),
        "right_punct": float(bool(after and PUNCT.fullmatch(after))),
        "has_punct": float(bool(PUNCT.search(word))),
        "quantity": float(bool(CLASSIFIER.search(word))),
        "animate": float(animate(word)),
        "place": float(bool(PLACE.search(word))),
        "time": float(bool(TIME.fullmatch(word))),
        "start_bucket:" + _bucket(left): 1.0,
        "end_bucket:" + _bucket(len(text) - right): 1.0,
        "turn_bucket:" + _bucket(turn): 1.0,
        "turn_last": float(turn == turn_count - 1),
    }
    return features


def _transition_key(previous: tuple[int, int] | None, current: tuple[int, int], text: str) -> str:
    if previous is None:
        return "START/" + _bucket(current[1] - current[0], (1, 2, 3, 4, 5, 8))
    gap = current[0] - previous[1]
    return "/".join((
        _bucket(previous[1] - previous[0], (1, 2, 3, 4, 5, 8)),
        _bucket(current[1] - current[0], (1, 2, 3, 4, 5, 8)),
        _bucket(gap, (0, 1, 2, 4, 8)),
        _category(text[previous[1] - 1:previous[1]]),
        _category(text[current[0]:current[0] + 1]),
    ))


def _gold_turn_spans(row: dict, turn: int) -> set[tuple[int, int]]:
    spans = set()
    for event in row["gold"]["events"]:
        for value in event.get("roles", {}).values():
            if value[0] == turn:
                offsets = utf16_offsets(row["turns"][turn]["text"])
                spans.add((offsets.index(value[1]), offsets.index(value[2])))
    return spans


def _family_fold(family: str, modulo: int = 4) -> int:
    return int.from_bytes(sha256(family.encode()).digest()[:4], "big") % modulo


def _canonical_result(result: dict) -> dict:
    """Canonicalize unordered decoder collections for cross-process fingerprints."""
    out = {}
    for field in ("events", "candidates", "argument_candidates", "triples", "entities"):
        rows = []
        for item in result.get(field, []):
            value = dict(item)
            if "arguments" in value:
                value["arguments"] = sorted(
                    (_canonical_result({"triples": [argument]})["triples"][0]
                     for argument in value["arguments"]), key=lambda row: repr(row))
            if "evidence" in value:
                value["evidence"] = sorted(value["evidence"])
            rows.append(value)
        out[field] = sorted(rows, key=lambda row: repr(row))
    out["diagnostics"] = result.get("diagnostics", {})
    return out


@dataclass(frozen=True)
class SegmentModel:
    width: int
    vectorizer: DictVectorizer
    classifier: LogisticRegression
    transitions: dict[str, float]
    overlap_turns: int = 0

    def _score(self, text: str, left: int, right: int, turn: int, turn_count: int) -> float:
        row = self.vectorizer.transform([_span_features(text, left, right, turn, turn_count)])
        return float(self.classifier.decision_function(row)[0])

    def top_paths(self, text: str, *, turn: int = 0, turn_count: int = 1, top_k: int = TOP_K):
        """Return deterministic top-k non-overlapping paths and their scores."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        n = len(text)
        candidates = [(left, right, self._score(text, left, right, turn, turn_count))
                      for left in range(n) for right in range(left + 1, min(n, left + self.width) + 1)]
        states: dict[int, list[tuple[float, tuple[tuple[int, int], ...]]]] = defaultdict(list)
        all_paths: list[tuple[float, tuple[tuple[int, int], ...]]] = [(0.0, ())]
        for left, right, local in candidates:
            choices = [(0.0, ())]
            for end, rows in states.items():
                if end <= left:
                    choices.extend(rows)
            best: dict[tuple[tuple[int, int], ...], float] = {}
            for prior_score, path in choices:
                previous = path[-1] if path else None
                score = prior_score + local + self.transitions.get(_transition_key(previous, (left, right), text), 0.0)
                old = best.get(path)
                if old is None or score > old:
                    best[path + ((left, right),)] = score
            ranked = sorted(((score, path) for path, score in best.items()),
                            key=lambda item: (-item[0], item[1]))[:top_k]
            states[right] = sorted(states[right] + ranked, key=lambda item: (-item[0], item[1]))[:top_k]
            all_paths.extend(ranked)
        unique = {}
        for score, path in all_paths:
            unique[path] = max(score, unique.get(path, float("-inf")))
        return sorted(((score, path) for path, score in unique.items()),
                      key=lambda item: (-item[0], item[1]))[:top_k]

    def propose(self, text: str, *, turn: int = 0, turn_count: int = 1) -> list[dict]:
        paths = self.top_paths(text, turn=turn, turn_count=turn_count)
        found: dict[tuple[int, int], tuple[float, int]] = {}
        for rank, (score, path) in enumerate(paths, 1):
            for span in path:
                previous = found.get(span)
                if previous is None or score > previous[0]:
                    found[span] = (score, rank)
        return [{"span": span, "score": round(score, 6), "path_rank": rank}
                for span, (score, rank) in sorted(found.items())]


def fit_model(rows: list[dict], *, held_fold: int | None = None) -> SegmentModel:
    """Fit local span scores and transition priors on complete train families."""
    selected = [row for row in rows if held_fold is None or _family_fold(row["family"]) != held_fold]
    widths = []
    examples: list[tuple[dict[str, float], int]] = []
    transitions = Counter()
    transition_totals = Counter()
    overlap_turns = 0
    for row in selected:
        turn_count = len(row["turns"])
        for turn, item in enumerate(row["turns"]):
            text = item["text"]
            gold = _gold_turn_spans(row, turn)
            ordered = sorted(gold)
            if any(left < prior_right for (left, _), (_, prior_right) in zip(ordered, ordered[1:])):
                overlap_turns += 1
            widths.extend(right - left for left, right in ordered)
    width = max(widths, default=1)
    for row in selected:
        turn_count = len(row["turns"])
        for turn, item in enumerate(row["turns"]):
            text = item["text"]
            gold = _gold_turn_spans(row, turn)
            ordered = sorted(gold)
            for left in range(len(text)):
                for right in range(left + 1, min(len(text), left + width) + 1):
                    examples.append((_span_features(text, left, right, turn, turn_count),
                                     int((left, right) in gold)))
            # Gold roles frequently overlap.  Color the interval graph into
            # non-overlapping layers and count every layer as an acceptable
            # reference path instead of silently turning a conflicting span O.
            layers: list[list[tuple[int, int]]] = []
            for current in sorted(ordered, key=lambda span: (span[1], span[0])):
                for layer in layers:
                    if layer[-1][1] <= current[0]:
                        layer.append(current)
                        break
                else:
                    layers.append([current])
            for layer in layers:
                previous = None
                for current in layer:
                    key = _transition_key(previous, current, text)
                    transitions[key] += 1
                    previous = current
                transition_totals["segments"] += len(layer)
    if not examples or not any(label for _, label in examples):
        raise ValueError("segment training has no positive examples")
    vectorizer = DictVectorizer()
    design = vectorizer.fit_transform([features for features, _ in examples])
    labels = [label for _, label in examples]
    classifier = LogisticRegression(max_iter=400, random_state=103, class_weight="balanced")
    classifier.fit(design, labels)
    transition_weights = {}
    for key, count in transitions.items():
        transition_weights[key] = log((count + 1.0) / (transition_totals["segments"] + 2.0))
    return SegmentModel(width, vectorizer, classifier, transition_weights, overlap_turns)


def _capture(row: dict):
    captured = []
    original = transfer57.refine

    def observe(turns, candidates, arguments, context, **kwargs):
        captured.append((turns, candidates, arguments, context))
        return original(turns, candidates, arguments, context, **kwargs)

    with patch.object(transfer57, "refine", observe):
        result = decode_dialogue(row["turns"], route="s90-engine-modal")
    if len(captured) != 1 or result["diagnostics"].get("errors"):
        raise RuntimeError("modal parent capture failed")
    return captured[0], result


def evaluate_dev(rows: list[dict], model: SegmentModel) -> dict:
    totals = Counter()
    families: dict[str, Counter] = defaultdict(Counter)
    rows_out = []
    baseline_outputs = []
    start = process_time_ns()
    for row in rows:
        (turns, candidates, arguments, context), baseline = _capture(row)
        baseline_outputs.append(baseline)
        baseline_pool = keys(baseline["argument_candidates"])
        proposed = []
        for turn, item in enumerate(turns):
            offsets = utf16_offsets(item["text"])
            for entry in model.propose(item["text"], turn=turn, turn_count=len(turns)):
                left, right = entry["span"]
                proposed.append((turn, offsets[left], offsets[right]))
        # A source span may already be an argument of another predicate.  It
        # remains a new edge for this predicate, so do not subtract spans
        # globally before applying the legal-pair filter.
        additions = sorted(set(proposed))
        offered = list(pairs(turns, candidates, context, additions, blocked={}))
        edge_set = {edge for edge, _ in offered}
        gold = expected_roles(indexed(row["gold"]["events"]))
        missing = gold - baseline_pool
        reachable = {triple for triple in missing if (triple[0], triple[2]) in edge_set}
        proposed_gold_spans = {span for _, _, span in reachable}
        family = families[row["family"]]
        totals.update(dialogues=1, turns=len(turns), proposals=len(proposed), new_proposals=len(additions),
                      legal_edges=len(edge_set), gold=len(gold), baseline_hit=len(gold & baseline_pool),
                      missing=len(missing), reachable_edges=len(reachable),
                      direct_source_gold=len({span for _, _, span in missing if span in set(additions)}),
                      reachable_source_gold=len(proposed_gold_spans))
        family.update(dialogues=1, gold=len(gold), missing=len(missing), reachable=len(reachable),
                      additions=len(additions), source_gold=len(proposed_gold_spans))
        rows_out.append({"id": row["id"], "family": row["family"], "proposals": proposed,
                         "new_proposals": additions, "legal_edges": len(edge_set),
                         "missing": len(missing), "reachable": sorted(reachable)})
    elapsed = (process_time_ns() - start) / 1e6
    totals["families"] = len(families)
    totals["families_with_reachable"] = sum(bool(item["reachable"]) for item in families.values())
    digest = sha256(json.dumps([_canonical_result(item) for item in baseline_outputs],
                              ensure_ascii=False, sort_keys=True,
                              separators=(",", ":")).encode()).hexdigest()
    return {"totals": dict(totals), "families": {k: dict(v) for k, v in sorted(families.items())},
            "rows": rows_out, "cpu_ms": round(elapsed, 3), "width": model.width,
            "overlap_turns": model.overlap_turns, "baseline_prediction_digest": digest}


def evaluate_upper_bound(rows: list[dict], width: int) -> dict:
    """Measure all contiguous source spans to separate model loss from supply."""
    totals = Counter()
    families = defaultdict(Counter)
    for row in rows:
        (turns, candidates, _arguments, context), baseline = _capture(row)
        spans = []
        for turn, item in enumerate(turns):
            offsets = utf16_offsets(item["text"])
            spans.extend((turn, offsets[left], offsets[right])
                         for left in range(len(item["text"]))
                         for right in range(left + 1, min(len(item["text"]), left + width) + 1))
        edges = {edge for edge, _ in pairs(turns, candidates, context, spans, blocked={})}
        gold = expected_roles(indexed(row["gold"]["events"]))
        missing = gold - keys(baseline["argument_candidates"])
        reachable = {triple for triple in missing if (triple[0], triple[2]) in edges}
        totals.update(dialogues=1, spans=len(set(spans)), legal_edges=len(edges), missing=len(missing),
                      reachable=len(reachable))
        families[row["family"]].update(missing=len(missing), reachable=len(reachable))
    totals["families"] = len(families)
    totals["families_with_reachable"] = sum(bool(item["reachable"]) for item in families.values())
    return {"totals": dict(totals), "families": {k: dict(v) for k, v in sorted(families.items())}}


def _segment_mentions(turns: list[dict], model: SegmentModel) -> list[tuple[int, int, int]]:
    mentions = []
    for turn, item in enumerate(turns):
        offsets = utf16_offsets(item["text"])
        mentions.extend((turn, offsets[left], offsets[right])
                        for left, right in (entry["span"] for entry in model.propose(
                            item["text"], turn=turn, turn_count=len(turns))))
    return sorted(set(mentions))


def fit_role_head(rows: list[dict], model: SegmentModel) -> SparseHead:
    """Fit the shared role/null head on M1 legal edges, train only."""
    samples = []
    for row in rows:
        (turns, candidates, _arguments, context), _ = _capture(row)
        truth = expected_roles(indexed(row["gold"]["events"]))
        labels = {(predicate, span): role for predicate, role, span in truth}
        mentions = _segment_mentions(turns, model)
        for edge, features in pairs(turns, candidates, context, mentions):
            label = labels.get(edge, "none")
            samples.append((features, label))
    if not samples or not any(label != "none" for _, label in samples):
        raise ValueError("M1 role head has no positive examples")
    return SparseHead.fit(samples)


def infer_segment(row: dict, model: SegmentModel, head: SparseHead) -> tuple[dict, dict]:
    """Run one isolated M1 arm by injecting only pre-transfer candidates."""
    captured = []
    original = transfer57.refine

    def observe(turns, candidates, arguments, context, **kwargs):
        mentions = _segment_mentions(turns, model)
        offered = list(pairs(turns, candidates, context, mentions, blocked={}))
        if offered:
            refs, features = zip(*offered)
            present = keys(arguments)
            additions = []
            for (predicate, span), (role, confidence) in zip(refs, head.winners(features), strict=True):
                triple = predicate, role, span
                if role == "none" or triple in present:
                    continue
                present.add(triple)
                additions.append(dict(predicate=list(predicate), role=role, span=list(span),
                                      confidence=confidence, evidence=["m1:segment"]))
            captured.append(dict(mentions=mentions, offered=len(offered), additions=additions))
            return original(turns, candidates, arguments + additions, context, **kwargs)
        captured.append(dict(mentions=mentions, offered=0, additions=[]))
        return original(turns, candidates, arguments, context, **kwargs)

    with patch.object(transfer57, "refine", observe):
        result = decode_dialogue(row["turns"], route="s90-engine-modal")
    if len(captured) != 1 or result["diagnostics"].get("errors"):
        raise RuntimeError("M1 segment decode failed")
    return result, captured[0]


def evaluate_full(rows: list[dict], model: SegmentModel, head: SparseHead) -> dict:
    from s90_lanes.eval.api import score_all

    baseline, candidate, traces = [], [], []
    for row in rows:
        _, base = _capture(row)
        out, trace = infer_segment(row, model, head)
        baseline.append(base)
        candidate.append(out)
        traces.append(trace)
    base_metrics = score_all(rows, baseline)
    candidate_metrics = score_all(rows, candidate)
    by_family = {}
    for family in sorted({row["family"] for row in rows}):
        subset = [row for row in rows if row["family"] == family]
        indices = [i for i, row in enumerate(rows) if row["family"] == family]
        by_family[family] = {
            "baseline_role_f1": score_all(subset, [baseline[i] for i in indices])["role_f1"],
            "candidate_role_f1": score_all(subset, [candidate[i] for i in indices])["role_f1"],
        }
    added, lost, added_correct, lost_correct = 0, 0, 0, 0
    for row, old, new in zip(rows, baseline, candidate, strict=True):
        truth = expected_roles(indexed(row["gold"]["events"]))
        before, after = keys(old["triples"]), keys(new["triples"])
        added += len(after - before)
        lost += len(before - after)
        added_correct += len((after - before) & truth)
        lost_correct += len((before - after) & truth)
    return {"baseline": {k: base_metrics[k] for k in ("role_f1", "argument_oracle_coverage",
                                                       "historical_role_hit", "historical_role_predicted",
                                                       "strict_complete_event_accuracy")},
            "candidate": {k: candidate_metrics[k] for k in ("role_f1", "argument_oracle_coverage",
                                                              "historical_role_hit", "historical_role_predicted",
                                                              "strict_complete_event_accuracy")},
            "delta": {"role_f1": round(candidate_metrics["role_f1"] - base_metrics["role_f1"], 6),
                      "added": added, "lost": lost, "added_correct": added_correct,
                      "lost_correct": lost_correct},
            "families": by_family,
            "traces": traces}


def run() -> dict:
    train, dev, _ = inputs()
    model = fit_model(train)
    report = evaluate_dev(dev, model)
    report["upper_bound"] = evaluate_upper_bound(dev, model.width)
    head = fit_role_head(train, model)
    report["full_decode"] = evaluate_full(dev, model, head)
    report.update(schema="m1-segments.v1", mechanism_id=MECHANISM_ID,
                  train_rows=len(train), dev_rows=len(dev), top_k=TOP_K,
                  train_families=len({row["family"] for row in train}),
                  dev_families=len({row["family"] for row in dev}))
    return report


if __name__ == "__main__":
    import json
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True, indent=2))
