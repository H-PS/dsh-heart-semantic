"""Frozen, model-independent scoring for the S90 evaluation split."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping

from s90_integrated.schema import ROLES, validate_span, validate_turns

from .dataset import FLAGS

ATTRIBUTES = ("factuality", "memory_eligible", "source", *FLAGS)


def _ratio(hits, total):
    return round(hits / total, 6) if total else 0.0


def _span(value, turns):
    return tuple(validate_span(value, turns))


def _events(items, turns):
    indexed, triples = {}, set()
    for event in items:
        predicate = _span(event["predicate"], turns)
        if predicate in indexed:
            raise ValueError(f"duplicate event predicate {predicate}")
        indexed[predicate] = event
        for role, span in event.get("roles", {}).items():
            triples.add((predicate, role, _span(span, turns)))
        for argument in event.get("arguments", []):
            triples.add((predicate, argument["role"], _span(argument["span"], turns)))
    return indexed, triples


def _triples(items, turns):
    return {(_span(item["predicate"], turns), item["role"], _span(item["span"], turns)) for item in items}


def _candidates(items, turns):
    offered = set()
    for item in items:
        if isinstance(item, Mapping):
            item = item.get("predicate", item.get("span"))
        offered.add(_span(item, turns))
    return offered


def _iou_match(left, right):
    if left[0] != right[0]:
        return False
    common = min(left[2], right[2]) - max(left[1], right[1])
    union = max(left[2], right[2]) - min(left[1], right[1])
    return 2 * common >= union


def _loose_hits(expected, predicted):
    """Maximum one-to-one matching at IoU >= .5 within an exact predicate/label."""
    pools = defaultdict(list)
    for predicate, role, span in predicted:
        pools[predicate, role].append(span)
    matched = {}

    def augment(triple, seen):
        predicate, role, gold = triple
        for span in pools[predicate, role]:
            key = predicate, role, span
            if key in seen or not _iou_match(gold, span):
                continue
            seen.add(key)
            if key not in matched or augment(matched[key], seen):
                matched[key] = triple
                return True
        return False

    return sum(augment(triple, set()) for triple in expected)


def _count(counts, name, gold, predicted):
    counts[name + "_hit"] += len(gold & predicted)
    counts[name + "_gold"] += len(gold)
    counts[name + "_predicted"] += len(predicted)


def _prf(counts, name):
    hits, gold, predicted = (counts[f"{name}_{key}"] for key in ("hit", "gold", "predicted"))
    return dict(hit=hits, gold=gold, predicted=predicted, precision=_ratio(hits, predicted),
                recall=_ratio(hits, gold), f1=_ratio(2 * hits, gold + predicted))


def _attribute(event, field):
    if field == "factuality":
        return event.get(field, event.get("status"))
    if field == "quoted" and field not in event and event.get("source") == "reported":
        return True
    return event.get(field)


def _score_one(row, result, offered):
    turns = validate_turns(row["turns"])
    gold, expected = _events(row["gold"]["events"], turns)
    output, predicted = _events(result.get("events", []), turns)
    triples = _triples(result.get("triples", []), turns)
    if triples and predicted and triples != predicted:
        raise ValueError(f"{row['id']}: triples disagree with event arguments")
    predicted = triples or predicted
    pool = _triples(result.get("argument_candidates", []), turns)
    if any(role not in ROLES for _, role, _ in expected | predicted | pool):
        raise ValueError(f"{row['id']}: invalid role")
    proposals = _candidates(offered, turns) if offered is not None else set()
    counts = Counter(samples=1, turns=len(turns), refused=int(bool(gold) and not output),
                     positive=int(bool(gold)), negative=int(not gold),
                     negative_ok=int(not gold and not output and not predicted))
    _count(counts, "predicate", gold.keys(), output.keys())
    _count(counts, "candidate", gold.keys(), proposals)
    _count(counts, "role", expected, predicted)
    _count(counts, "argument_oracle", expected, pool)
    counts["loose_role_hit"] = _loose_hits(expected, predicted)
    counts["loose_role_gold"] = len(expected)
    counts["loose_role_predicted"] = len(predicted)
    for role in ROLES:
        _count(counts, role, {item for item in expected if item[1] == role},
               {item for item in predicted if item[1] == role})
    history = {item for item in expected if item[2][0] < item[0][0]}
    bound = {item for item in predicted if item[2][0] < item[0][0]}
    _count(counts, "historical_role", history, bound)
    counts["history_events"] = len({item[0] for item in history})
    counts["history_event_hit"] = len({item[0] for item in history & bound})
    for field in FLAGS:
        _count(counts, field, {key for key, event in gold.items() if _attribute(event, field) is True},
               {key for key, event in output.items() if _attribute(event, field) is True})
    for predicate, event in gold.items():
        found = output.get(predicate, {})
        truth_status = event.get("status", event.get("factuality"))
        if found and truth_status is not None:
            counts["matched_fact_total"] += 1
            counts["matched_fact_correct"] += int(found.get("status", found.get("factuality")) == truth_status)
        for field in ATTRIBUTES:
            truth, guess = _attribute(event, field), _attribute(found, field)
            if truth is None:
                continue
            counts[field + "_total"] += 1
            counts[field + "_present"] += int(guess is not None)
            counts[field + "_correct"] += int(type(guess) is type(truth) and truth == guess)
        if "source_span" in event:
            counts["source_span_total"] += 1
            counts["source_span_correct"] += int("source_span" in found and found["source_span"] is not None
                                                 and _span(found["source_span"], turns) == _span(event["source_span"], turns))
    missing = expected - predicted
    incomplete = {item[0] for item in missing}
    counts["complete"] = len((gold.keys() & output.keys()) - incomplete)
    wrong = {item[0] for item in predicted - expected}
    counts["strict_complete"] = len((gold.keys() & output.keys()) - incomplete - wrong)
    bad_turns = {key[0] for key in (gold.keys() ^ output.keys()) | incomplete | wrong}
    counts["turn_correct"] = len(turns) - len(bad_turns)
    for triple in missing:
        if offered is not None and triple[0] not in proposals:
            counts["no_candidate"] += 1
        elif triple[0] not in output:
            counts["not_selected"] += 1
        elif triple not in pool:
            counts["no_argument"] += 1
        else:
            counts["wrong_choice"] += 1
    return counts


def _summary(counts, has_candidates, has_arguments):
    metrics = {key: counts[key] for key in ("samples", "turns", "negative", "refused")}
    for name in ("predicate", "role", "loose_role", "historical_role", *FLAGS):
        metrics.update({f"{name}_{key}": value for key, value in _prf(counts, name).items()})
    candidate = _prf(counts, "candidate")
    for key in ("recall", "precision"):
        metrics["predicate_candidate_" + key] = candidate[key] if has_candidates else None
    metrics["predicate_candidates_gold"] = candidate["gold"]
    metrics["predicate_candidates_hit"] = candidate["hit"] if has_candidates else None
    metrics["candidate_pool_per_turn"] = _ratio(candidate["predicted"], counts["turns"]) if has_candidates else None
    oracle = _prf(counts, "argument_oracle")
    metrics["argument_oracle_gold"] = oracle["gold"]
    metrics["argument_oracle_hit"] = oracle["hit"] if has_arguments else None
    metrics["argument_oracle_coverage"] = oracle["recall"] if has_arguments else None
    metrics["history_events"] = counts["history_events"]
    metrics["history_event_hit"] = counts["history_event_hit"]
    metrics["historical_role_hit_rate"] = _ratio(counts["history_event_hit"], counts["history_events"])
    metrics["historical_wrong_reference_rate"] = _ratio(counts["historical_role_predicted"] - counts["historical_role_hit"],
                                                        counts["historical_role_predicted"])
    metrics["complete_event_accuracy"] = _ratio(counts["complete"], counts["predicate_gold"])
    metrics["strict_complete_event_accuracy"] = _ratio(counts["strict_complete"], counts["predicate_gold"])
    metrics["turn_accuracy"] = _ratio(counts["turn_correct"], counts["turns"])
    metrics["negative_accuracy"] = _ratio(counts["negative_ok"], counts["negative"])
    metrics["refusal_rate"] = _ratio(counts["refused"], counts["positive"])
    metrics["matched_status_accuracy"] = _ratio(counts["matched_fact_correct"], counts["matched_fact_total"])
    for field in (*ATTRIBUTES, "source_span"):
        total = counts[field + "_total"]
        metrics[field + "_accuracy"] = _ratio(counts[field + "_correct"], total) if total else None
        if field != "source_span":
            metrics[field + "_coverage"] = _ratio(counts[field + "_present"], total) if total else None
    metrics["role_misses"] = {key: counts[key] for key in ("no_candidate", "not_selected", "no_argument", "wrong_choice")}
    metrics["attribute_misses"] = {key: counts[key + "_total"] - counts[key + "_correct"]
                                   for key in ("factuality", "source", "memory_eligible")}
    metrics["by_role"] = {role: _prf(counts, role) for role in sorted(ROLES)}
    return metrics


def score_all(rows, results, candidates_by_id=None) -> dict:
    """Micro-average gold vs already-computed predictions, never invoking a predictor."""
    rows = list(rows)
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate row ids")
    if isinstance(results, Mapping):
        if results.keys() != set(ids):
            raise ValueError("result ids do not match rows")
        results = [results[identifier] for identifier in ids]
    else:
        results = list(results)
    if candidates_by_id is None and any("candidates" in result for result in results):
        candidates_by_id = {identifier: result.get("candidates", [])
                            for identifier, result in zip(ids, results, strict=True)}
    if candidates_by_id is not None and set(candidates_by_id) - set(ids):
        raise ValueError("unknown candidate ids")
    has_candidates = candidates_by_id is not None
    has_arguments = any("argument_candidates" in result for result in results)
    totals = Counter()
    domains = defaultdict(Counter)
    for row, result in zip(rows, results, strict=True):
        offered = candidates_by_id.get(row["id"], []) if has_candidates else None
        counts = _score_one(row, result, offered)
        totals.update(counts)
        domains[row.get("domain", "daily")].update(counts)
    metrics = _summary(totals, has_candidates, has_arguments)
    metrics["by_domain"] = {name: _summary(values, has_candidates, has_arguments)
                            for name, values in sorted(domains.items())}
    return metrics
