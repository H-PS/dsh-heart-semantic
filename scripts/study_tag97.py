"""Single-process, train/dev-only trigger path study. No live serving or writes."""
from collections import Counter, defaultdict
from importlib.metadata import version
import json
from math import ceil
from resource import getrusage, RUSAGE_SELF
from time import process_time_ns
from unittest.mock import patch

from threadpoolctl import threadpool_limits

from baselines.s89_b import engine, lattice
from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import utf16_offsets
from s90_lanes.eval.api import score_all
from s90_lanes.eval.worker import project
from scripts.study_link84 import expected_roles, family_audit, history, indexed, keys, recount
from scripts.study_sources82 import inputs
from scripts.study_supply93 import digest, fingerprint
from scripts.tag97 import Chain, Intervals, chart

ARMS = ("B", "D_char", "D", "E")


def infer(turns, arm, model):
    """Replace only the path producer. The original frame layer receives predictions."""
    if arm not in ARMS or (model is None) != (arm == "B"):
        raise ValueError("unexpected experiment arm")
    trace, pending = [], []

    def propose(text, previous=None, explore=False):
        if pending or not explore or text != turns[len(trace)]["text"]:
            raise ValueError("unexpected call to trigger provider")
        original = lattice.propose(text, previous, explore=True)
        if arm == "B":
            pending.append(None)
            return original
        cues, paths = chart(text, original, model, arm)
        pending.append(paths)
        return cues

    def paths(text, cues, ranker):
        options = pending.pop()
        if options is None:
            options = lattice.paths(text, cues, ranker)
        trace.append(options)
        return options

    start = process_time_ns()
    with patch.object(engine, "propose", propose), patch.object(engine, "paths", paths):
        result = decode_dialogue(turns, route="s90-integrated")
    ms = (process_time_ns() - start) / 1e6
    if result["diagnostics"]["route"] != "external_b" or len(trace) != len(turns) or pending:
        raise ValueError("unverified frame path")
    first, offered = set(), set()
    for ti, options in enumerate(trace):
        offsets = utf16_offsets(turns[ti]["text"])
        first.update(cue.span(ti, offsets) for cue in options[0][1])
        offered.update(cue.span(ti, offsets) for _, path in options for cue in path)
    supplied = {tuple(c["predicate"]) for c in result["candidates"]}
    if (not indexed(result["events"]).keys() <= offered <= supplied
            or (arm != "B" and supplied != offered)):
        raise ValueError("candidate trace mismatch")
    return project(result), first, offered, ms


def differences(row, baseline, record):
    base, _, base_paths, _ = baseline
    result, first, paths, _ = record
    gold = indexed(row["gold"]["events"])
    targets = gold.keys()
    roles = expected_roles(gold)
    original, current = indexed(base["events"]), indexed(result["events"])
    old, new = keys(base["triples"]), keys(result["triples"])
    prior = {tuple(c["predicate"]) for c in base["candidates"]}
    offered = {tuple(c["predicate"]) for c in result["candidates"]}
    counts = Counter(first=len(first), first_hit=len(first & targets),
                     paths=len(paths), path_hit=len(paths & targets),
                     offered=len(offered), offered_hit=len(offered & targets),
                     baseline=len(prior), baseline_hit=len(prior & targets),
                     path_gain=len((paths - base_paths) & targets),
                     path_loss=len((base_paths - paths) & targets),
                     new_trigger=len((offered - prior) & targets),
                     lost_trigger=len((prior - offered) & targets),
                     novel_emitted=len((current.keys() - prior) & targets),
                     novel_role_hit=sum(p not in prior for p, _, _ in new & roles),
                     added_tp=len((new - old) & roles), lost_tp=len((old - new) & roles),
                     added_fp=len((new - old) - roles), lost_fp=len((old - new) - roles),
                     added_wrong_history=len(history(new - old) - roles),
                     lost_wrong_history=len(history(old - new) - roles))
    for p, role, span in history(new - old) - roles:
        if p not in gold:
            reason = "unmatched_predicate"
        elif role not in gold[p]["roles"]:
            reason = "absent_role"
        elif gold[p]["roles"][role][0] != span[0]:
            reason = "wrong_turn"
        else:
            reason = "wrong_span"
        counts["history_" + reason] += 1
    for p in current.keys() - original.keys():
        if current[p].get("factuality") == "asserted":
            if p not in gold:
                counts["asserted_unmatched"] += 1
            elif gold[p]["factuality"] != "asserted":
                counts["asserted_wrong_status"] += 1
    for field, value in (("factuality", "asserted"), ("source", "speaker")):
        def wrong(events):
            return {p for p, e in events.items()
                    if e.get(field) == value and gold.get(p, {}).get(field) != value}
        before, after = wrong(original), wrong(current)
        counts[field + "_wrong"] = len(after)
        counts[field + "_new_wrong"] = len(after - before)
        counts[field + "_removed_wrong"] = len(before - after)
    return counts


def paired(rows, baseline, records):
    families = defaultdict(Counter)
    for row, base, record in zip(rows, baseline, records, strict=True):
        families[row["family"]].update(differences(row, base, record))
    total = Counter()
    for counts in families.values():
        total.update(counts)
    omissions = {}
    for family, part in sorted(families.items()):
        c = total.copy()
        c.subtract(part)
        omissions[family] = dict(
            candidate_hits=c["offered_hit"] - c["baseline_hit"],
            precision_delta=round(c["offered_hit"] / max(1, c["offered"])
                                  - c["baseline_hit"] / max(1, c["baseline"]), 8),
            wrong_assertion_delta=c["factuality_new_wrong"] - c["factuality_removed_wrong"],
            wrong_speaker_delta=c["source_new_wrong"] - c["source_removed_wrong"])
    return dict(counts=total, omit_delta=omissions)


def evaluate(rows, models):
    records = {a: [] for a in ARMS}
    for i, row in enumerate(rows):
        shift = i % len(ARMS)
        for arm in ARMS[shift:] + ARMS[:shift]:
            records[arm].append(infer(row["turns"], arm, models[row["family"]][arm]))
    report = {}
    baseline = [x[0] for x in records["B"]]
    base_hits = score_hits(baseline, rows)
    for arm, data in records.items():
        results = [x[0] for x in data]
        metrics = score_all(rows, results)
        exact = recount(rows, results, metrics)
        trace = paired(rows, records["B"], data)
        c = trace["counts"]
        if (metrics["predicate_candidates_hit"] != c["offered_hit"]
                or metrics["role_hit"] - base_hits != c["added_tp"] - c["lost_tp"]
                or c["added_wrong_history"] != sum(v for k, v in c.items() if k.startswith("history_"))):
            raise ValueError("mismatched attribution")
        times = sorted(x[-1] for x in data)
        report[arm] = dict(metrics=metrics, exact=exact, trace=trace, digest=digest(results),
                           calls=len(times), cpu_dialogues_s=round(1000 * len(times) / sum(times), 3),
                           cpu_ms=[round(times[ceil(len(times) * q) - 1], 4) for q in (.5, .95, .99)])
        if arm != "B":
            report[arm]["families"] = family_audit(rows, baseline, results)
    return report


def score_hits(results, rows):
    return sum(len(keys(out["triples"]) & expected_roles(indexed(row["gold"]["events"])))
               for row, out in zip(rows, results, strict=True))


def fit(rows, cut):
    models = {"B": None}
    costs = {}
    for arm in ARMS[1:]:
        start = process_time_ns()
        model = (Intervals.fit(rows, cut) if arm == "E" else
                 Chain.fit(rows, cut if arm == "D" else None))
        elapsed = (process_time_ns() - start) / 1e6
        weights = (dict(fingerprint(model.head), width=model.width)
                   if arm == "E" else model.model_info)
        costs[arm] = dict(cpu_ms=round(elapsed, 4), weights=weights)
        models[arm] = model
    return models, costs


def run():
    train, dev, _ = inputs()
    families = sorted({r["family"] for r in train})
    start = process_time_ns()
    from jieba.posseg import cut
    import pycrfsuite  # Include loading the optional training extension in cold import time.
    list(cut(train[0]["turns"][0]["text"]))
    cold = (process_time_ns() - start) / 1e6
    folds, lookup = [], {}
    with threadpool_limits(limits=1):
        for offset in range(5):
            held = set(families[offset::4]) if offset < 4 else set()
            models, costs = fit([r for r in train if r["family"] not in held], cut)
            lookup.update(dict.fromkeys(held, models))
            folds.append(dict(held=sorted(held), costs=costs))
        for arm in ARMS:
            infer(train[0]["turns"], arm, models[arm])
        results = dict(train_oof=evaluate(train, lookup),
                       dev=evaluate(dev, dict.fromkeys((r["family"] for r in dev), models)))
    return dict(schema="tag97.v1", inputs=dict(train=digest(train), dev=digest(dev)),
                dependencies={name: version(name) for name in ("jieba", "python-crfsuite", "scikit-learn")},
                generation_calls=0, warmups=len(ARMS), cold_import_and_pos_cpu_ms=round(cold, 4),
                folds=folds, results=results, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, ensure_ascii=False))
