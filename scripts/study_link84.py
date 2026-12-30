"""Offline dev-only revision and source-slot ablation. No consumer output."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import process_time_ns
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_lanes.argument import link, transfer57
from s90_lanes.eval import api
from s90_lanes.eval.dataset import DATA, read_rows, stats

FIELDS = ("role_hit", "role_predicted", "role_f1", "historical_role_hit", "historical_role_predicted",
          "argument_oracle_hit", "strict_complete_event_accuracy", "factuality_accuracy", "role_misses")
ARMS = ("base", "clock", "same_role", "clock_same_role", "clock_revised_role")
ROUTES = ("s90-engine", "s90-engine-modal")
REPORTS = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"


def restrict(pool, candidates, context, arm):
    """Test same-role support under local-only selection; one hop, no gold."""
    if arm not in ARMS:
        raise ValueError("unknown intervention")
    if arm in ("base", "clock"):
        return pool
    active = {tuple(item["span"]) for item in candidates if "fusion:alternative" not in item["evidence"]}
    revised = {item["predicate"][0] for item in context["revisions"]}
    local = defaultdict(list)
    for item in pool:
        predicate = tuple(item["predicate"])
        if predicate in active and predicate[0] == item["span"][0]:
            local[predicate].append(item)
    support = set()
    for predicate, group in local.items():
        chosen, _, _ = link.select_links(dict(predicate=list(predicate)), group)
        support.update((item["role"], tuple(item["span"])) for item in chosen)
    guarded = []
    for item in pool:
        origin = item["span"][0]
        if (origin < item["predicate"][0] and item["confidence"] > .5
                and (arm != "clock_revised_role" or origin in revised)
                and (item["role"], tuple(item["span"])) not in support):
            item = dict(item, confidence=.5)
        guarded.append(item)
    return guarded


def infer(turns, route, arm, trace=None):
    if route not in ROUTES or arm not in ARMS:
        raise ValueError("unknown route or intervention")
    module = transfer57 if route == "s90-engine-modal" else link
    original, deadlines = module.refine, link._deadlines
    clock = arm.startswith("clock")
    calls, flags = [], []

    def observed(clean, context, as_of):
        flags.append(as_of)
        return deadlines(clean, context, as_of)

    def measured(clean, candidates, arguments, context, **options):
        calls.append(True)
        if trace is not None:
            trace["input"] = deepcopy(candidates)
        pool = original(clean, candidates, arguments, context, as_of=clock, **options)
        guarded = restrict(pool, candidates, context, arm)
        if trace is not None:
            trace["pool"] = deepcopy(pool)
            trace["capped"] = sum(before != after for before, after in zip(pool, guarded, strict=True))
        return guarded

    # A single-process measurement only. The public application has no clock flag.
    with patch.object(module, "refine", measured), patch.object(link, "_deadlines", observed):
        result = decode_dialogue(turns, route=route)
    if calls != [True] or result["diagnostics"]["errors"]:
        raise RuntimeError("expected exactly one full decode")
    if not flags or any(flag is not clock for flag in flags):
        raise RuntimeError("history clock not applied")
    if trace is not None:
        trace.update(deadline_calls=len(flags), as_of_calls=sum(flags))
    return {key: result[key] for key in ("events", "triples", "argument_candidates", "candidates")}


def proposal_changes(before, after):
    """Joint decoding may rescore proposals, but must not replace or reorder them."""
    changed = 0
    for old, new in zip(before, after, strict=True):
        if old != new:
            if (old.keys() != new.keys() or "confidence" not in new
                    or dict(old, confidence=new["confidence"]) != new):
                raise ValueError("predicate proposals changed")
            changed += 1
    return changed


def keys(records):
    return {(tuple(item["predicate"]), item["role"], tuple(item["span"])) for item in records}


def history(triples):
    return {item for item in triples if item[2][0] < item[0][0]}


def indexed(events):
    return {tuple(event["predicate"]): event for event in events}


def expected_roles(events):
    return {(predicate, role, tuple(span)) for predicate, event in events.items()
            for role, span in event["roles"].items()}


def recount(rows, results, scores):
    """Count exact outcomes per dialogue independently of the frozen scorer."""
    totals = Counter()
    for row, result in zip(rows, results, strict=True):
        gold, actual = indexed(row["gold"]["events"]), indexed(result["events"])
        expected, predicted = expected_roles(gold), keys(result["triples"])
        wrong = {item[0] for item in expected ^ predicted}
        totals.update(predicate_gold=len(gold), role_gold=len(expected), role_predicted=len(predicted),
                      role_hit=len(expected & predicted), historical_role_gold=len(history(expected)),
                      historical_role_hit=len(history(expected & predicted)),
                      historical_role_predicted=len(history(predicted)),
                      argument_oracle_hit=len(expected & keys(result["argument_candidates"])),
                      strict_complete=len((gold.keys() & actual.keys()) - wrong),
                      factuality=sum(actual.get(pred, {}).get("factuality") == event["factuality"]
                                     for pred, event in gold.items()))
    for key, count in totals.items():
        if key in ("strict_complete", "factuality"):
            metric = "strict_complete_event_accuracy" if key == "strict_complete" else "factuality_accuracy"
            if not totals["predicate_gold"]:
                if count or scores[metric] not in (0, None):
                    raise ValueError(f"nonempty result without predicates: {metric}")
                continue
            if round(count / totals["predicate_gold"], 6) != scores[metric]:
                raise ValueError(f"independent mismatch: {metric}")
        elif count != scores[key]:
            raise ValueError(f"independent mismatch: {key}")
    totals["historical_false"] = totals["historical_role_predicted"] - totals["historical_role_hit"]
    totals["role_false"] = totals["role_predicted"] - totals["role_hit"]
    return totals


def delta(rows, baseline, results):
    def claims(records, field, value):
        return {pred for pred, event in records.items() if event.get(field) == value}

    counts = Counter()
    changed = Counter()
    additions = Counter()
    for row, old, new in zip(rows, baseline, results, strict=True):
        truth = indexed(row["gold"]["events"])
        gold = expected_roles(truth)
        counts["rescored_proposals"] += proposal_changes(old["candidates"], new["candidates"])
        before, after = keys(old["triples"]), keys(new["triples"])
        if before != after:
            changed[row["family"]] += 1
        for name, changes in (("added", after - before), ("lost", before - after)):
            counts[name + "_true"] += len(changes & gold)
            counts[name + "_false"] += len(changes - gold)
            counts[name + "_history_true"] += len(history(changes & gold))
            counts[name + "_history_false"] += len(history(changes - gold))
        previous, current = indexed(old["events"]), indexed(new["events"])
        for pred, role, span in history(after - before):
            target = truth.get(pred, {}).get("roles", {}).get(role)
            if pred not in truth:
                reason = "unmatched_predicate"
            elif target is None:
                reason = "extra_role"
            elif tuple(target) == span:
                reason = "correct"
            else:
                reason = "wrong_turn" if target[0] != span[0] else "wrong_span"
            additions[f"{role}:{reason}"] += 1
            counts["added_history_asserted"] += current[pred]["factuality"] == "asserted"
            counts["added_history_eligible"] += current[pred]["memory_eligible"] is True
        for field in ("factuality", "source", "memory_eligible"):
            old_values = {pred: event.get(field) for pred, event in previous.items()}
            new_values = {pred: event.get(field) for pred, event in current.items()}
            counts[field + "_changed_rows"] += old_values != new_values
        for pred, event in truth.items():
            was = previous.get(pred, {}).get("factuality") == event["factuality"]
            now = current.get(pred, {}).get("factuality") == event["factuality"]
            counts["fact_fixed"] += now and not was
            counts["fact_broken"] += was and not now
        for field, value in (("memory_eligible", True), ("factuality", "asserted")):
            original, updated = claims(previous, field, value), claims(current, field, value)
            valid = claims(truth, field, value)
            for name, changes in (("added_", updated - original), ("lost_", original - updated)):
                counts[name + field] += len(changes)
                counts[name + field + "_false"] += len(changes - valid)
    return dict(counts=counts, changed_families=changed, history_additions=additions)


def family_audit(rows, baseline, results):
    """Omit one dev family at a time without refitting. Aggregate exact counts."""
    if len(rows) != len(baseline) or len(rows) != len(results):
        raise ValueError("unaligned evaluation")
    by_family = defaultdict(list)
    for i, row in enumerate(rows):
        by_family[row["family"]].append(i)
    if len(by_family) < 2:
        raise ValueError("need at least two families")
    partial = {}
    for name, indices in sorted(by_family.items()):
        subset = [rows[i] for i in indices]
        partial[name] = []
        for outputs in (baseline, results):
            selected = [outputs[i] for i in indices]
            partial[name].append(recount(subset, selected, api.score_all(subset, selected)))

    def without(excluded, side):
        counts = sum((pair[side] for name, pair in partial.items() if name != excluded), Counter())
        denominator = counts["role_gold"] + counts["role_predicted"]
        return dict(role_f1=2 * counts["role_hit"] / denominator if denominator else 0.0,
                    history_hit=counts["historical_role_hit"], history_false=counts["historical_false"],
                    factuality_hits=counts["factuality"], complete_hits=counts["strict_complete"],
                    oracle_hits=counts["argument_oracle_hit"])

    omissions = {}
    for name in partial:
        previous, current = (without(name, side) for side in (0, 1))
        omissions[name] = {k: round(v - previous[k], 8) for k, v in current.items()}
    return dict(omit_delta=omissions, positive_folds=sum(x["role_f1"] > 0 for x in omissions.values()),
                history_nonworse=sum(x["history_hit"] >= 0 and x["history_false"] <= 0
                                     for x in omissions.values()))


def activity(traces, base, control):
    totals = Counter()
    for trace, original, unguarded in zip(traces, base, control, strict=True):
        if trace["input"] != original["input"]:
            raise ValueError("pre-refine candidates changed")
        if trace["pool"] != unguarded["pool"]:
            raise ValueError("pre-guard pool changed under the same clock")
        totals.update(refinements=1, deadline_calls=trace["deadline_calls"], as_of_calls=trace["as_of_calls"],
                      clock_pool_rows=trace["pool"] != original["pool"],
                      capped_rows=bool(trace["capped"]), capped_items=trace["capped"])
    return totals


def references(rows):
    prior = json.loads((REPORTS / "LINK84-prior-dev.json").read_bytes())
    saved = json.loads((REPORTS / "LINK84-ablation.json").read_bytes())
    protocol = dict(split="dev", split_sha256=sha256((DATA / "dev/rows.jsonl").read_bytes()).hexdigest(),
                    scorer_sha256=sha256(Path(api.__file__).read_bytes()).hexdigest(), counts=stats(rows))
    for key, value in protocol.items():
        if prior["protocol"][key] != value:
            raise ValueError(f"prior-dev protocol mismatch: {key}")
    engines = {item["route"]: item["metrics"] for item in prior["arms"]
               if item["route"] in ROUTES and item["status"] == "RUN"}
    if "s90-engine" not in engines:
        raise ValueError("missing prior-dev engine baseline")
    return protocol, engines, saved


def compare(current, expected, label):
    mismatches = sorted(key for key, value in current.items() if key not in expected or expected[key] != value)
    if mismatches:
        raise ValueError(f"{label} mismatch: {mismatches}")
    return len(current)


def run():
    rows = read_rows("dev")
    protocol, prior, saved = references(rows)
    report = {}
    for route in ROUTES:
        infer([dict(speaker="user", text="好。")], route, "base")
        report[route] = {}
        controls = {}
        for arm in ARMS:
            results, elapsed, traces = [], [], []
            for row in rows:
                trace = {}
                start = process_time_ns()
                results.append(infer(row["turns"], route, arm, trace))
                elapsed.append((process_time_ns() - start) / 1e6)
                traces.append(trace)
            if arm in ("base", "clock"):
                controls[arm] = results, traces
            baseline, base_traces = controls["base"]
            control, control_traces = controls["clock" if arm.startswith("clock") else "base"]
            scores = api.score_all(rows, results)
            entry = {key: scores[key] for key in FIELDS}
            entry["daily"] = scores["by_domain"]["daily"]["role_f1"]
            if arm in ("base", "clock"):
                entry["ablation_match"] = compare(entry, saved[arm][route], f"ablation {arm} {route}")
            if arm == "base" and route in prior:
                entry["prior_match"] = compare(scores, prior[route], f"prior-dev {route}")
            if arm in ("clock_same_role", "clock_revised_role"):
                entry["vs_clock"] = delta(rows, control, results)
            elapsed.sort()
            entry.update(family_review=family_audit(rows, baseline, results), independent=recount(rows, results, scores), paired=delta(rows, baseline, results),
                         activity=activity(traces, base_traces, control_traces),
                         historical_precision=scores["historical_role_precision"],
                         historical_recall=scores["historical_role_recall"],
                         cpu_ms=[round(elapsed[ceil(len(rows) * quantile) - 1], 4) for quantile in (.5, .95, .99)])
            report[route][arm] = entry
    return dict(split="dev", samples=len(rows), protocol=protocol, arms=report,
                saved_only=sorted(saved.keys() - set(ARMS)), prior_routes=sorted(prior),
                daily_counts=stats([row for row in rows if row["domain"] == "daily"]),
                calls=len(rows) * len(ARMS) * len(report), cpu_percentiles=[50, 95, 99],
                warmups=len(report), peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, generative_calls=0)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, ensure_ascii=False, indent=2))
