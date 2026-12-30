"""Measure paired gains and regressions on two verified S90 archives.

Outputs are aggregate counts. No model inference, per-example IDs or text.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from s90_lanes.eval.dataset import FLAGS, read_rows
from s90_lanes.eval.recompute import _bindings, read_predictions
from s90_lanes.eval.run import digest
from scripts import replay_s90
from scripts.audit_s90 import _risk_groups


def _history(slots):
    return {item for item in slots if item[2][0] < item[0][0]}


def _observed(row, result):
    gold = {tuple(event["predicate"]): event for event in row["gold"]["events"]}
    chosen = {tuple(event["predicate"]): event for event in result["events"]}
    truth = _bindings(row["gold"])
    offered = _bindings(result)
    hits, errors = truth & offered, offered - truth
    complete = (gold.keys() & chosen.keys()) - {slot[0] for slot in truth - offered}
    strict = complete - {slot[0] for slot in errors}
    permits = {pred for pred, event in chosen.items() if event.get("memory_eligible") is True}
    risk = {group: defaultdict(set) for group in ('any', *FLAGS)}
    for pred, event in gold.items():
        for group, field in _risk_groups({pred: event}, chosen):
            risk[group][field].add(pred)
    risks = {f"{group}_{field}": risk[group][field] for group in FLAGS
             for field in ("aligned", "exact_attribution", "false_assertions", "permits")}
    return dict(
        predicate_hits=gold.keys() & chosen.keys(), role_hits=hits, role_errors=errors,
        history_hits=_history(hits), history_errors=_history(errors),
        complete=complete, strict_complete=strict,
        risk_aligned=risk["any"]["aligned"], risk_exact=risk["any"]["exact_attribution"],
        risk_false_assertions=risk["any"]["false_assertions"], risk_permits=risk["any"]["permits"],
        permits_ineligible={pred for pred in permits if pred in gold and not gold[pred]["memory_eligible"]},
        permits_unaligned=permits - gold.keys(), **risks,
    )


def _compare(before, after):
    kept = len(before & after)
    return Counter(kept=kept, added=len(after) - kept, removed=len(before) - kept)


def _family_summary(groups):
    counts = Counter(improved=0, unchanged=0, regressed=0, empty=0)
    for group in groups.values():
        before, after = group["before"], group["after"]
        old_denom = group["gold"] + before + group["before_errors"]
        new_denom = group["gold"] + after + group["after_errors"]
        if not (old_denom or new_denom):
            counts["empty"] += 1
        elif not old_denom or not new_denom:
            counts["became_empty" if old_denom else "lost_empty"] += 1
        else:
            delta = after * old_denom - before * new_denom
            counts["improved" if delta > 0 else "regressed" if delta < 0 else "unchanged"] += 1
    return dict(counts)


def paired(rows, before, after):
    counts = defaultdict(Counter)
    families = defaultdict(lambda: defaultdict(Counter))
    ids = {row["id"] for row in rows}
    if not ids or len(ids) != len(rows) or before.keys() != ids or after.keys() != ids:
        raise ValueError("unpaired prediction IDs")
    for row in rows:
        prior = _observed(row, before[row["id"]])
        current = _observed(row, after[row["id"]])
        for metric in prior:
            counts[metric].update(_compare(prior[metric], current[metric]))
        for domain in ("all", row["domain"]):
            families[domain][row["family"]].update(
                gold=len(_bindings(row["gold"])), before=len(prior["role_hits"]),
                before_errors=len(prior["role_errors"]), after=len(current["role_hits"]),
                after_errors=len(current["role_errors"]))
    return dict(transitions=dict(counts),
                family_role_f1={name: _family_summary(groups) for name, groups in families.items()})


def _load(root, label, report):
    records = [item for item in report["arms"] if item["arm"] == label]
    if len(records) != 1 or records[0]["status"] != "VERIFIED":
        raise ValueError("unverified arm")
    record = records[0]
    path = root / "predictions" / (replay_s90.ARMS[label][0] + ".jsonl")
    if path.is_symlink() or path.parent.is_symlink() or digest(path) != record["predictions_sha256"]:
        raise ValueError("predictions changed after replay")
    outputs = read_predictions(path)
    if digest(path) != record["predictions_sha256"]:
        raise ValueError("predictions changed during comparison")
    return outputs


def compare(older, newer):
    baseline, current = replay_s90.audit(older), replay_s90.audit(newer)
    if baseline["protocol"] != current["protocol"]:
        raise ValueError("different scoring protocols")
    rows = read_rows("HOLDOUT")
    engine = _load(newer, "S90-engine", current)
    return dict(previous_report_sha256=baseline["report_sha256"],
                current_report_sha256=current["report_sha256"],
                previous_to_engine=paired(rows, _load(older, "S90-engine", baseline), engine),
                b_to_engine=paired(rows, _load(newer, "S89-B", current), engine))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("older", type=Path)
    parser.add_argument("newer", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.older, args.newer), sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        if str(exc) in {"frozen HOLDOUT SHA256 mismatch", "frozen input or scorer SHA mismatch"}:
            parser.error(str(exc))
        parser.error(f"paired audit failed ({type(exc).__name__})")
