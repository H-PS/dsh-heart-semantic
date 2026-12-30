"""Locked M2-101 comparison. No CAL, old holdout or production registration."""
from time import perf_counter_ns, process_time_ns

START = perf_counter_ns()

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil
from resource import RUSAGE_SELF, getrusage

from threadpoolctl import threadpool_limits

from s90_integrated.decoder import decode_dialogue
from s90_lanes.eval.api import score_all
from scripts.m2_frames import fit_frames, joint_replay
from scripts.m2_frozen import REFERENCE, ROOT, freeze, inputs, proposals, replay
from scripts.m2_predicate import audit, chart, crossfit, prepare
from scripts.study_link84 import expected_roles, family_audit, history, indexed, keys, recount
from scripts.study_supply93 import digest

ARMS = ("B", "default", "pos", "predicate", "joint")
CHART = REFERENCE.with_name("M2-101-CHART.json")


def f1(counts):
    denom = counts["role_gold"] + counts["role_predicted"]
    return 2 * counts["role_hit"] / denom if denom else 0.


def compare(rows, parent, results, pools, paths):
    """All set differences are scene-local. A positive omission isn't a benefiting family."""
    totals = Counter()
    by_family = defaultdict(Counter)
    for r, a, b, path in zip(rows, parent, results, paths, strict=True):
        gold = indexed(r["gold"]["events"])
        target = expected_roles(gold)
        before, after = keys(a["triples"]), keys(b["triples"])
        old, new = indexed(a["events"]), indexed(b["events"])
        extra = pools[r["id"]].extras
        if a["candidates"] != b["candidates"] or not new.keys() <= path:
            raise ValueError("prediction outside frozen chart")
        ca, cb = keys(a["argument_candidates"]), keys(b["argument_candidates"])
        risks = Counter()
        for p, role, span in history(after - before):
            risks["added_history"] += 1
            risks["added_history_asserted"] += new[p]["factuality"] == "asserted"
            risks["added_history_eligibility_unknown"] += "memory_eligible" not in new[p]
        for p, event in old.items():
            if (event["factuality"] == "asserted" and gold.get(p, {}).get("factuality") != "asserted"
                    and new.get(p, {}).get("factuality") != "asserted"):
                risks["removed_false_assertion"] += 1
        for p, event in new.items():
            for field in ("source", "factuality"):
                if (event[field] != old.get(p, {}).get(field) and
                        event[field] != gold.get(p, {}).get(field)):
                    risks["added_wrong_" + field] += 1
                    if field == "factuality" and event[field] == "asserted":
                        risks["added_false_assertion"] += 1
                    if field == "source" and p in gold:
                        risks["added_wrong_matched_source"] += 1
        changes = Counter(
            extra=len(extra), correct=len(extra & gold.keys()), chart=len(extra & path),
            chart_hit=len(extra & path & gold.keys()), selected=len(extra & new.keys()),
            selected_hit=len(extra & new.keys() & gold.keys()),
            linked_hit=len({t[0] for t in target & after if t[0] in extra}),
            extra_role_hit=sum(t[0] in extra for t in target & after),
            gained_event=len((new.keys() - old.keys()) & gold.keys()),
            lost_event=len((old.keys() - new.keys()) & gold.keys()),
            added_pool_hit=len((cb - ca) & target), lost_pool_hit=len((ca - cb) & target),
            added_role_hit=len((after - before) & target), lost_role_hit=len((before - after) & target),
            added_role_false=len((after - before) - target), lost_role_false=len((before - after) - target),
            added_history_error=len(history(after - before) - target),
            lost_history_error=len(history(before - after) - target),
            role_gold=len(target), role_predicted=len(after), role_hit=len(after & target),
            prior_predicted=len(before), prior_hit=len(before & target))
        changes.update(risks)
        totals.update(changes)
        by_family[r["family"]].update(changes)
    changes = {}
    for key, c in by_family.items():
        prior = dict(c, role_predicted=c["prior_predicted"], role_hit=c["prior_hit"])
        changes[key] = round(f1(c) - f1(prior), 8)
    omissions = family_audit(rows, parent, results)
    return dict(counts=totals, by_family=dict(by_family), family_f1_change=changes,
                beneficiaries=sum(v > 0 for v in changes.values()), **omissions,
                min_omission=min(x["role_f1"] for x in omissions["omit_delta"].values()))


def summary(rows, results):
    scores = score_all(rows, results)
    exact = recount(rows, results, scores)
    if sum(scores["role_misses"].values()) != exact["role_gold"] - exact["role_hit"]:
        raise ValueError("FN decomposition failed")
    return dict(predictions=digest(results), metrics=scores, exact=exact)


def quantiles(values):
    ordered = sorted(values)
    return {str(q): round(ordered[ceil(len(ordered) * q / 100) - 1], 6) for q in (50, 95, 99)}


def benchmark(rows, proposer, model, head, pools, originals):
    """Include actual pos generation and its echo-driving B pass for the two learned arms."""
    results = defaultdict(list)
    measured = defaultdict(list)
    spans = defaultdict(list)
    paths = defaultdict(list)
    fixed = defaultdict(list)
    for index, row in enumerate(rows):
        turns = row["turns"]
        shift = index % len(ARMS)
        for name in ARMS[shift:] + ARMS[:shift]:
            start = process_time_ns()
            if name in ("default", "B"):
                result = decode_dialogue(turns, route="external_b" if name == "B" else "s90-integrated")
            else:
                pool, result = freeze(turns, proposer)
                parent = result
                if name != "pos":
                    begin = process_time_ns()
                    if name == "joint":
                        result, path = joint_replay(turns, pool, model, head)
                    else:
                        result, path = replay(turns, pool, model)
                    fixed[name].append((process_time_ns() - begin) / 1e6)
                    paths[name].append(path)
            measured[name].append((process_time_ns() - start) / 1e6)
            if name in ("pos", "predicate", "joint"):
                if pools[row["id"]] != pool or parent != originals[index]:
                    raise ValueError("online generation drift")
                if name == "pos":
                    begin = process_time_ns()
                    duplicate, path = replay(turns, pool)
                    fixed[name].append((process_time_ns() - begin) / 1e6)
                    if duplicate != result:
                        raise ValueError("original B scoring changed")
                    paths[name].append(path)
            spans[name].append(len(result["argument_candidates"]))
            results[name].append(result)
        if paths["joint"][-1] != paths["predicate"][-1] or paths["joint"][-1] != chart(turns, pool, model)[1]:
            raise ValueError("predicate ablation path drift")
    costs = {}
    for name in ARMS:
        samples = measured[name]
        costs[name] = dict(cpu_ms=quantiles(samples), dialogues_per_cpu_second=round(1000*len(rows)/sum(samples), 3),
                           argument_triples=quantiles(spans[name]), calls=len(samples),
                           fixed_replay_cpu_ms=quantiles(fixed[name]) if fixed[name] else None)
    return results, paths, costs


def evaluate(rows, pools, results, paths):
    entries = {name: summary(rows, results[name]) for name in ARMS}
    for a, b in zip(results["B"], results["default"], strict=True):
        if {k: v for k, v in a.items() if k != "diagnostics"} != {k: v for k, v in b.items() if k != "diagnostics"}:
            raise ValueError("B / default projection divergence")
    for a, b in zip(results["default"], results["pos"], strict=True):
        if any(a[k] != b[k] for k in ("events", "triples", "argument_candidates")):
            raise ValueError("pos no longer matches default output")
    for name in ("pos", "predicate", "joint"):
        entry = entries[name]
        paired = compare(rows, results["pos"], results[name], pools, paths[name])
        entry["vs_pos"] = paired
        c = paired["counts"]
        for key, name2 in (("role_hit", "role_hit"), ("argument_oracle_hit", "pool_hit")):
            if (entry["exact"][key] - entries["pos"]["exact"][key] !=
                    c["added_" + name2] - c["lost_" + name2]):
                raise ValueError("paired count drift")
        entry["primary_delta"] = {arm: round(f1(entry["exact"]) - f1(entries[arm]["exact"]), 8)
                                  for arm in ("pos", "default")}
    return entries


def run():
    from jieba.posseg import cut
    train, dev, _ = inputs()
    _, proposer = proposals(train, cut)
    freeze(train[0]["turns"], proposer)
    cold = (perf_counter_ns() - START) / 1e6
    pre = json.loads(CHART.read_bytes())
    if not pre["allow_frame_fit"] or pre["dev"]["counts"]["chart_hit"] < 1:
        raise ValueError("frame fit disabled")
    train_pool, _, dev_pool, parent = prepare(train, dev, cut)
    with threadpool_limits(limits=1):
        start = process_time_ns()
        grouped, model, fits = crossfit(train, cut)
        predicate_ms = (process_time_ns() - start) / 1e6
        if (fits != pre["fits"] or audit(train, train_pool, lambda r: grouped[r["family"]]) != pre["train_oof"]
                or audit(dev, dev_pool, lambda r: model) != pre["dev"]):
            raise ValueError("predicate gate drift")
        start = process_time_ns()
        head, info = fit_frames(train, train_pool, grouped)
        frame_ms = (process_time_ns() - start) / 1e6
        joint_replay(train[0]["turns"], train_pool[train[0]["id"]], model, head)
        results, paths, costs = benchmark(dev, proposer, model, head, dev_pool, parent)
    entries = evaluate(dev, dev_pool, results, paths)
    reference = json.loads(REFERENCE.read_bytes())["results"]["dev"]
    for key, arm in (("default", "B"), ("pos", "pos")):
        if entries[key]["predictions"] != reference[arm]["digest"] or entries[key]["metrics"] != reference[arm]["metrics"]:
            raise ValueError("reference output drift")
    code = ["scripts/m2_" + n + ".py" for n in ("frozen", "predicate", "frames")]
    code += ["scripts/study_m2_101.py", "baselines/s89_b/models/B.json", "s90_lanes/eval/api.py",
             "baselines/s89_b/engine.py", "baselines/s89_b/lattice.py", "s90_integrated/decoder.py"]
    return dict(schema="m2-101.study.v1", gate=digest(pre), training=info, dev=entries,
                files={p: sha256((ROOT / p).read_bytes()).hexdigest() for p in code},
                resources=dict(cold_to_first_pos_ms=round(cold, 3), predicate_fit_cpu_ms=round(predicate_ms, 3),
                               frame_fit_cpu_ms=round(frame_ms, 3), arms=costs, rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                               generation_calls=0, train_warmups=["pos", "joint"]))


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True, indent=2))
