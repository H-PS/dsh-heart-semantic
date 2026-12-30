"""Paired B, history, proposition and combined public regression runs.

Use python3 -B -m s90_lanes.integration.history_eval.

All panels are exposed, synthetic diagnostics. In the crossturn controls only
declared bindings provide antecedents. Unlabelled zero slots have no span.
"""
import argparse
from collections import Counter
import json

from s90_lanes.crossturn.evaluate import DATA, materialise
from s90_lanes.eval.api import ATTRIBUTES, _attribute, _events, score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.run import DECODER, MODEL_B, infer
from s90_lanes.eval.worker import check_projection


PREDICTOR = "s90_lanes.integration:predict"
ARMS = (("external_b", DECODER, "external_b"),
        ("history_only", "s90_lanes.integration.history:predict", None),
        ("proposition_only", "s90_lanes.integration.proposition:decode", None),
        ("candidate", PREDICTOR, None))
PANELS = ("crossturn", "dev", "train", "devset", "transfer")


def _control(row):
    turns, events = materialise(row)
    spans = {(e["id"], a["role"]): a["span"] for e in events
             for a in e["arguments"] if "span" in a}
    bindings = {(b["event"], b["role"]): spans[tuple(b["to"].split(":"))]
                for b in row.get("expected_bindings", ())}
    gold = []
    for e in events:
        roles = {}
        for a in e["arguments"]:
            key = e["id"], a["role"]
            if key in bindings or key in spans:
                roles[a["role"]] = bindings.get(key, spans.get(key))
        gold.append(dict(predicate=e["predicate"], roles=roles))
    return dict(id=row["id"], domain=row["label"], turns=turns, gold=dict(events=gold))


def panel(name):
    if name == "crossturn":
        return [_control(row) for row in json.loads(DATA.read_text(encoding="utf-8"))]
    if name in ("dev", "train"):
        return read_rows(name)
    if name in ("devset", "transfer"):
        from s90_lanes.research.core import DATA_PATH, load_records, materialize_gold

        return [dict(id=r["id"], domain=name, turns=r["turns"], gold=dict(events=materialize_gold(r)))
                for r in load_records(DATA_PATH.with_name(name + ".jsonl"))]
    raise ValueError("expected a public regression panel")


def _metrics(m):
    fields = ("samples", "turns", "predicate_hit", "predicate_gold", "predicate_predicted",
              "predicate_candidate_recall", "argument_oracle_coverage", "historical_role_hit",
              "historical_role_predicted", "historical_role_gold", "historical_role_recall",
              "historical_role_precision", "role_precision", "role_recall", "role_f1",
              "strict_complete_event_accuracy", "refused", "refusal_rate", "role_misses",
              "matched_status_accuracy", "quoted_f1", "negated_f1", "hypothetical_f1",
              "source_span_accuracy", *(field + "_accuracy" for field in ATTRIBUTES))
    out = {k: m[k] for k in fields}
    out["historical_errors"] = m["historical_role_predicted"] - m["historical_role_hit"]
    if "daily" in m["by_domain"]:
        daily = m["by_domain"]["daily"]
        out["daily"] = {k: daily[k] for k in ("samples", "role_precision", "role_recall", "role_f1")}
    return out


def _breakdown(rows, baseline, outputs):
    """Explain changes and the ceiling with B predicates held fixed."""
    counts = Counter(gained=0, lost=0, absent_predicate=0, missing_argument=0, wrong_choice=0,
                     spurious_predicate=0, wrong_reference=0)
    attributes = {}
    for row, before, after in zip(rows, baseline, outputs, strict=True):
        turns = row["turns"]
        gold, expected = _events(row["gold"]["events"], turns)
        prior, old = _events(before["events"], turns)
        chosen, new = _events(after["events"], turns)
        for predicate, event in gold.items():
            for field in (*ATTRIBUTES, "source_span"):
                truth = _attribute(event, field)
                if truth is None:
                    continue
                if field not in attributes:
                    attributes[field] = Counter(total=0, absent_predicate=0, correct=0, incorrect=0, gained=0, lost=0)
                stats = attributes[field]
                stats["total"] += 1
                if predicate not in chosen:
                    stats["absent_predicate"] += 1
                    continue
                was = _attribute(prior[predicate], field)
                now = _attribute(chosen[predicate], field)
                correct = type(now) is type(truth) and now == truth
                previous = type(was) is type(truth) and was == truth
                stats["correct" if correct else "incorrect"] += 1
                stats["gained"] += correct and not previous
                stats["lost"] += previous and not correct
        pool = {(tuple(a["predicate"]), a["role"], tuple(a["span"])) for a in after["argument_candidates"]}
        for key in expected:
            if key[2][0] >= key[0][0]:
                continue
            if key in new:
                counts["gained"] += key not in old
            else:
                counts["lost"] += key in old
                if key[0] not in chosen:
                    counts["absent_predicate"] += 1
                else:
                    counts["wrong_choice" if key in pool else "missing_argument"] += 1
        for p, _, s in new - expected:
            if s[0] < p[0]:
                counts["wrong_reference" if p in gold else "spurious_predicate"] += 1
    return dict(counts), {field: dict(values) for field, values in attributes.items()}


def compare(name):
    rows = panel(name)
    report = dict(panel=name, model_bytes=MODEL_B.stat().st_size, independent_validation=False)
    baseline = None
    for label, predictor, route in ARMS:
        # The frozen worker receives only turns in a fresh process per arm.
        run = infer(rows, predictor, route)
        if run["status"] != "RUN" or run["performance"]["predictor_calls"] != len(rows):
            raise RuntimeError(f"{label} did not run on every dialogue")
        outputs = run["outputs"]
        for output in outputs:
            check_projection(output)
        if baseline is None:
            baseline = outputs
        for before, after in zip(baseline, outputs, strict=True):
            if (before["candidates"] != after["candidates"] or
                    [e["predicate"] for e in before["events"]] != [e["predicate"] for e in after["events"]]):
                raise ValueError("history arm changed B predicates")
        report[label] = _metrics(score_all(rows, outputs))
        report[label]["predictor"] = predictor
        report[label]["history_breakdown"], report[label]["attribute_breakdown"] = _breakdown(rows, baseline, outputs)
        report[label]["runtime"] = {k: run["performance"][k] for k in
                                    ("predictor_calls", "cpu_ms_p50", "cpu_ms_p95", "cpu_ms_p99",
                                     "cold_first_call_ms", "cpu_by_length", "peak_rss_bytes")}
    report["candidate_minus_b"] = {
        k: round(report["candidate"][k] - report["external_b"][k], 6)
        for k in ("historical_errors", "historical_role_hit", "role_precision", "role_f1", "refused")
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", action="append", choices=PANELS)
    for name in parser.parse_args().panel or PANELS:
        print(json.dumps(compare(name), ensure_ascii=False, allow_nan=False))
