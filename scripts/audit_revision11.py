"""Audit live dev links and optionally replay the archived revision-11 reference."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import subprocess
import sys

from scripts import audit_v3_scopes as scope
from scripts import eval_revision8 as frozen
from s90_lanes.eval.api import score_all
from s90_lanes.integration.api import analyze_dialogue


ENGINE = "364043efef32e042c69542eeee501713fa32dc56"
BASELINE = frozen.REPORT / "REVISION11-baseline.json"


def inputs():
    revision = frozen.load_cases(frozen.DATA.read_bytes())
    frozen.verify_seal(frozen.manifest(revision, frozen.ROOT), True)
    return scope.frozen_dev(), scope.frozen_probes(), scope.frozen_contrasts(), revision


def baseline():
    def run(*args):
        return json.loads(subprocess.check_output([sys.executable, "-B", *args], cwd=frozen.ROOT))

    scopes = run("-m", "scripts.audit_v3_scopes", "--details")
    revision = run("-m", "scripts.eval_revision8", "--engine", ENGINE)
    saved = json.loads(BASELINE.read_bytes())
    saved["revision8"]["performance"] = revision["performance"]
    if saved["engine"] != ENGINE or saved["revision8"] != revision:
        raise ValueError("frozen revision replay differs from saved baseline")
    return dict(reference=ENGINE, revision8_verified=True, current_scopes_equal=scopes == saved["scope"])


def ratio(hit, total):
    return round(hit / total, 6) if total else None


def triples(events):
    return {(key, arg["role"], tuple(arg["span"])) for key, event in events.items()
            for arg in event["arguments"]}


def count_links(counts, expected, predicted):
    counts.update(gold=len(expected), predicted=len(predicted), hit=len(expected & predicted))


def history_counts(expected, predicted):
    counts = Counter()
    count_links(counts, expected, predicted)
    for key in {item[0] for item in expected}:
        truth = {item for item in expected if item[0] == key}
        found = {item for item in predicted if item[0] == key}
        counts.update(events=1, any_hit=bool(truth & found), all_hit=truth <= found,
                      exact=truth == found, multi=len(truth) > 1,
                      partial=bool(truth & found) and not truth <= found)
    return counts


def reconcile(counts, official):
    for key, field in (("gold", "historical_role_gold"), ("predicted", "historical_role_predicted"),
                       ("hit", "historical_role_hit"), ("events", "history_events"),
                       ("any_hit", "history_event_hit")):
        if counts[key] != official[field]:
            raise ValueError(f"independent count disagrees: {field}")
    rates = dict(role_recall=ratio(counts["hit"], counts["gold"]),
                 role_precision=ratio(counts["hit"], counts["predicted"]),
                 event_any=ratio(counts["any_hit"], counts["events"]),
                 wrong_reference=ratio(counts["predicted"] - counts["hit"], counts["predicted"]))
    for key, field in (("role_recall", "historical_role_recall"), ("role_precision", "historical_role_precision"),
                       ("event_any", "historical_role_hit_rate"), ("wrong_reference", "historical_wrong_reference_rate")):
        if (rates[key] or 0) != official[field]:
            raise ValueError(f"independent rate disagrees: {field}")
    return dict(counts, **rates, all_roles_f1=official["role_f1"])


def audit_dev(rows):
    results = []
    totals, roles, speakers, attributes = (defaultdict(Counter) for _ in range(4))
    misses, wrong, risks = Counter(), Counter(), Counter()
    for row in rows:
        turns = row["turns"]
        clean = [dict(speaker=turn["speaker"], text=turn["text"]) for turn in turns]
        owner, peer = sorted({turn["speaker"] for turn in clean})
        result = analyze_dialogue(clean, dict(mode="candidate", self_speaker=owner))
        diag = result["diagnostics"]
        if (clean != turns or diag["selected"] != "candidate" or diag["errors"] or diag["input_mutations"]
                or diag["missing_modules"] or set(diag["stages"].values()) != {"RUN"}):
            raise ValueError("degraded candidate run")
        results.append(result)
        events = scope.indexed(result["events"])
        offered = {tuple(item["predicate"]) for item in result["candidates"]}
        other, views, candidates = scope.infer(turns, peer)
        if other != events or offered != candidates:
            raise ValueError("owner changed semantics")
        life = set()
        for speaker, keys in ((peer, views["life"]),
                              (owner, scope.indexed(result["consumer_views"]["life"]["events"]))):
            for key in keys:
                risks["wrong_owner"] += turns[key[0]]["speaker"] != speaker
                life.add(key)
        gold = scope.indexed(row["gold"]["events"])
        expected = {(key, role, tuple(span)) for key, event in gold.items()
                    for role, span in event["roles"].items() if span[0] < key[0]}
        predicted = {item for item in triples(events) if item[2][0] < item[0][0]}
        pool = {(tuple(item["predicate"]), item["role"], tuple(item["span"]))
                for item in result["argument_candidates"]}
        counts = history_counts(expected, predicted)
        counts.update(in_pool=len(expected & pool), selected_gold=sum(item[0] in events for item in expected),
                      reachable=sum(item[0] in events for item in expected & pool))
        for domain in ("overall", row["domain"]):
            totals[domain].update(counts)
        for item in expected | predicted:
            key, role, span = item
            cross = turns[key[0]]["speaker"] != turns[span[0]]["speaker"]
            side = "cross" if cross else "same"
            buckets = [roles[role], speakers[side]]
            if role in ("actor", "experiencer"):
                buckets.append(speakers[side + "_subject"])
            for bucket in buckets:
                bucket.update(gold=item in expected, predicted=item in predicted,
                              hit=item in expected & predicted, wrong_life=item not in expected and key in life)
            if item not in predicted:
                misses["no_candidate" if key not in offered else "rejected" if key not in events
                       else "no_argument" if item not in pool else "wrong_choice"] += 1
            elif item not in expected:
                actual = gold.get(key, {}).get("roles", {}).get(role)
                wrong["extra_predicate" if key not in gold else "absent_role" if not actual
                      else "local_gold" if actual[0] == key[0] else "wrong_span"] += 1
        for field in ("source", "source_span", "factuality", *scope.FLAGS.values(), "memory_eligible"):
            def labels(frames):
                return {(key, tuple(event[field]) if field == "source_span" else event[field])
                        for key, event in frames.items() if event.get(field)}

            count_links(attributes[field], labels(gold), labels(events))
        allowed = {key for key, event in gold.items() if event["memory_eligible"]}
        count_links(attributes["life"], allowed, life)
        risks.update(life_fp=len(life - allowed), extra_predicates=len(events.keys() - gold.keys()),
                     source_span_extra=sum("source_span" in event and "source_span" not in gold.get(key, {})
                                           for key, event in events.items()))
    official = score_all(rows, results)
    history = {name: reconcile(counts, official if name == "overall" else official["by_domain"][name])
               for name, counts in totals.items()}
    return dict(history=history, roles=roles, speakers=speakers, misses=misses, wrong=wrong,
                attributes=attributes, risks=risks, dialogues=len(rows), calls=2 * len(rows),
                families=len({row["family"] for row in rows}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-baseline", action="store_true")
    options = parser.parse_args()
    dev, *_ = inputs()
    report = dict(current_dev=audit_dev(dev))
    if options.verify_baseline:
        report["replay"] = baseline()
    print(json.dumps(report, sort_keys=True, indent=2))
