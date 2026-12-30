"""Pure local comparisons over completed, contract-checked S90 projections."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math

from s90_lanes.eval import api, recompute
from s90_lanes.eval.worker import check_projection

from . import breakdown


def fingerprint(value):
    """Stable short identifier for matching ordered inputs or projections."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()[:12]


def summarize_deltas(baseline, candidate):
    """Return signed differences, preserving unavailable measurements as null."""
    out = {}
    for key in sorted(set(baseline) | set(candidate)):
        b, c = baseline.get(key), candidate.get(key)
        for value in (b, c):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"invalid numeric metric: {key}")
        delta = None if b is None or c is None else round(c - b, 6)
        out[key] = dict(baseline=b, candidate=c, delta=delta)
    return out


def _trace(rows, outputs, metrics):
    """Separate candidate churn from selection and strict event changes."""
    fields = {"predicate": "predicate_candidates_hit", "argument": "argument_oracle_hit"}
    pools = {name: dict(sizes=[], sets=[], reachable=[]) for name, field in fields.items()
             if metrics[field] is not None}
    outcomes, strict, selections = [], [], []
    for row, output in zip(rows, outputs, strict=True):
        turns = row["turns"]
        candidates = api._candidates(output.get("candidates", []), turns)
        pool = api._triples(output.get("argument_candidates", []), turns)
        selected = {tuple(e["predicate"]) for e in output["events"]}
        bindings = recompute._bindings(output)
        predicates = sorted(tuple(e["predicate"]) for e in row["gold"]["events"])
        expected = recompute._bindings(row["gold"])
        selections.append(fingerprint([sorted(selected), sorted(bindings)]))
        for name, items, targets in (("predicate", candidates, predicates),
                                     ("argument", pool, sorted(expected))):
            if name in pools:
                pools[name]["sets"].append(fingerprint(sorted(items)))
                pools[name]["sizes"].append(len(items))
                pools[name]["reachable"].extend(t in items for t in targets)
        missing = {p for p, _, _ in expected - bindings}
        extra = {p for p, _, _ in bindings - expected}
        for p in predicates:
            if p not in selected:
                strict.append("not_selected")
            elif p in missing:
                strict.append("missing_and_extra" if p in extra else "missing")
            else:
                strict.append("extra" if p in extra else "hit")
        for triple in sorted(expected):
            if triple in bindings:
                outcomes.append("hit")
            elif "predicate" in pools and triple[0] not in candidates:
                outcomes.append("no_candidate")
            elif triple[0] not in selected:
                outcomes.append("not_selected")
            elif triple not in pool:
                outcomes.append("no_argument")
            else:
                outcomes.append("wrong_choice")

    if Counter(outcomes) != Counter(metrics["role_misses"], hit=metrics["role_hit"]):
        raise ValueError("paired outcomes disagree with frozen scorer")
    if (len(strict) != metrics["predicate_gold"] or
            api._ratio(strict.count("hit"), len(strict)) != metrics["strict_complete_event_accuracy"]):
        raise ValueError("strict events disagree with frozen scorer")
    for name, group in pools.items():
        if sum(group["reachable"]) != metrics[fields[name]]:
            raise ValueError(f"{name} opportunities disagree with frozen scorer")
    return dict(outcomes=outcomes, strict_outcomes=strict, selections=selections, pools=pools,
                pool_sizes={name: sum(pools[name]["sizes"]) if name in pools else None
                            for name in fields})


def _pool_changes(left, right):
    """Compare sets per dialogue and opportunity for each aligned gold item."""
    selection = [a != b for a, b in zip(left["selections"], right["selections"], strict=True)]
    result = dict(selection_changed=sum(selection))
    for name in ("predicate", "argument"):
        old, new = left["pools"].get(name), right["pools"].get(name)
        if old is None or new is None:
            result[name] = None
            continue
        different = [a != b for a, b in zip(old["sets"], new["sets"], strict=True)]
        pairs = list(zip(old["reachable"], new["reachable"], strict=True))
        result[name] = dict(
            changed=sum(different),
            changed_without_selection=sum(d and not s for d, s in zip(different, selection, strict=True)),
            equal_size_changes=sum(d and a == b for d, a, b in
                                   zip(different, old["sizes"], new["sizes"], strict=True)),
            size_delta=sum(new["sizes"]) - sum(old["sizes"]),
            gained=sum(not a and b for a, b in pairs), lost=sum(a and not b for a, b in pairs))
    return result


def _attribute_outcomes(rows, outputs, metrics):
    """Align each labelled field by dialogue and gold predicate, never output order."""
    fields = {field: [] for field in (*api.ATTRIBUTES, "source_span", "matched_status")}
    for row, output in zip(rows, outputs, strict=True):
        selected = {tuple(event["predicate"]): event for event in output["events"]}
        for event in sorted(row["gold"]["events"], key=lambda e: tuple(e["predicate"])):
            found = selected.get(tuple(event["predicate"]))
            for field, states in fields.items():
                if field == "matched_status":
                    # Unlike factuality, the scorer prioritizes status on matched predicates.
                    truth = event.get("status", event.get("factuality"))
                    guess = found.get("status", found.get("factuality")) if found else None
                else:
                    truth = api._attribute(event, field)
                    guess = api._attribute(found, field) if found is not None else None
                if truth is None:
                    continue
                if found is None:
                    states.append("no_predicate")
                elif guess is None:
                    states.append("missing")
                else:
                    if field == "source_span":
                        matches = api._span(guess, row["turns"]) == api._span(truth, row["turns"])
                    else:
                        matches = type(guess) is type(truth) and guess == truth
                    states.append("hit" if matches else "wrong")
    for field, states in fields.items():
        hits = states.count("hit")
        if field == "matched_status":
            accuracy = api._ratio(hits, len(states) - states.count("no_predicate"))
        else:
            accuracy = api._ratio(hits, len(states)) if states else None
        misses = metrics["attribute_misses"].get(field)
        if (accuracy != metrics[field + "_accuracy"]
                or (misses is not None and misses != len(states) - hits)):
            raise ValueError(f"{field}: paired outcomes disagree with frozen scorer")
    return fields


def assess(rows, outputs):
    """Use the frozen scorer and its independent recount. No prediction here."""
    rows, outputs = list(rows), list(outputs)
    if not rows or len(rows) != len(outputs):
        raise ValueError("expected one output per dialogue on a non-empty split")
    for output in outputs:
        check_projection(output)
    indexed = {row["id"]: output for row, output in zip(rows, outputs)}
    metrics = recompute.cross_check(rows, indexed)
    return dict(dialogues=fingerprint(rows), predictions=fingerprint(outputs), metrics=metrics,
                diagnostics=recompute.diagnostics(rows, indexed), **_trace(rows, outputs, metrics),
                attribute_outcomes=_attribute_outcomes(rows, outputs, metrics),
                **breakdown.collect(rows, outputs, metrics))


def _moves(before, after):
    moves = defaultdict(Counter)
    for old, new in zip(before, after, strict=True):
        moves[old][new] += 1
    return {old: dict(counts) for old, counts in moves.items()}


def _attribute_changes(before, after):
    """Separate event selection changes from corrections on shared predicates."""
    if before.keys() != after.keys():
        raise ValueError("inconsistent attribute fields")
    changes = {}
    for field, states in before.items():
        moves = _moves(states, after[field])
        shared = [(old, new, n) for old, counts in moves.items() for new, n in counts.items()
                  if "no_predicate" not in (old, new)]
        changes[field] = dict(labelled=len(states), moves=moves,
                              both_selected=sum(n for _, _, n in shared),
                              corrected=sum(n for old, new, n in shared if old != "hit" and new == "hit"),
                              regressed=sum(n for old, new, n in shared if old == "hit" and new != "hit"))
    return changes


def compare_scores(baseline, candidate):
    """Compare two runs on identical ordered dialogues, including role transitions."""
    if baseline["dialogues"] != candidate["dialogues"]:
        raise ValueError("cannot pair different evaluation inputs")

    def scalars(metrics):
        return {k: v for k, v in metrics.items() if not isinstance(v, dict)}

    left, right = baseline["metrics"], candidate["metrics"]
    diff = dict(metrics=summarize_deltas(scalars(left), scalars(right)),
                role_moves=_moves(baseline["outcomes"], candidate["outcomes"]),
                strict_moves=_moves(baseline["strict_outcomes"], candidate["strict_outcomes"]),
                pool_changes=_pool_changes(baseline, candidate),
                family_effect=breakdown.family_effect(baseline, candidate),
                grant_changes=breakdown.grant_changes(baseline["grants"], candidate["grants"]),
                attribute_changes=_attribute_changes(baseline["attribute_outcomes"],
                                                     candidate["attribute_outcomes"]))
    for key in ("false_positives", "source_spans", "eligibility"):
        diff[key] = summarize_deltas(baseline[key], candidate[key])
    # The recount emits sparse counters. An absent category here means zero.
    history = [Counter(arm["diagnostics"]["history"]) for arm in (baseline, candidate)]
    causes = history[0].keys() | history[1].keys()
    diff["history"] = summarize_deltas(*({k: counts[k] for k in causes} for counts in history))
    for key in ("role_misses", "attribute_misses"):
        diff[key] = summarize_deltas(left[key], right[key])
    for group, field in (("by_role", "f1"), ("by_domain", "role_f1")):
        diff[group] = summarize_deltas(*({k: v[field] for k, v in metrics[group].items()}
                                         for metrics in (left, right)))
    return diff
