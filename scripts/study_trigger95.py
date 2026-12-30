"""Paired train (four-fold) and dev trigger recall, chart and end-result probe."""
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
from scripts.study_link84 import expected_roles, family_audit, history, indexed, keys, recount
from scripts.study_sources82 import inputs
from scripts.study_supply93 import digest, fingerprint
from scripts.trigger95 import ARMS, Triggers


def infer(turns, model, arm):
    calls, charts = [], []

    def propose(text, previous=None, explore=False):
        if not explore or text != turns[len(calls)]["text"]:
            raise RuntimeError("unexpected B input")
        old = lattice.propose(text, previous, explore=explore)
        offered = model.supplement(text, old, arm)
        if not set(old) <= set(offered) or len(offered) > 40:
            raise RuntimeError("B source lost a proposal or exceeded its bound")
        calls.append(set(offered) - set(old))
        return offered

    def paths(text, cues, ranker):
        chart = lattice.paths(text, cues, ranker)
        charts.append((ranker, {cue for _, path in chart for cue in path}))
        return chart

    start = process_time_ns()
    with patch.object(engine, "propose", propose), patch.object(engine, "paths", paths):
        result = decode_dialogue(turns, route="s90-integrated")
    elapsed = (process_time_ns() - start) / 1e6
    if result["diagnostics"]["route"] != "external_b" or len(charts) != len(turns) or len(calls) != len(turns):
        raise RuntimeError("unexpected B decode")
    extra, explored, below_floor = set(), set(), set()
    for index, (new, (ranker, chart)) in enumerate(zip(calls, charts, strict=True)):
        text = turns[index]["text"]
        offsets = utf16_offsets(text)
        extra.update(cue.span(index, offsets) for cue in new)
        explored.update(cue.span(index, offsets) for cue in chart & new)
        below_floor.update(cue.span(index, offsets) for cue in new if ranker.predicate(text, cue) < -1)
    return result, extra, explored, below_floor, elapsed


def paired(rows, baseline, records):
    counts = Counter()
    by_family = defaultdict(Counter)
    for row, base, (result, extra, chart, rejected, _) in zip(rows, baseline, records, strict=True):
        gold = indexed(row["gold"]["events"])
        original, current = indexed(base["events"]), indexed(result["events"])
        prior = {tuple(item["predicate"]) for item in base["candidates"]}
        pool = {tuple(item["predicate"]) for item in result["candidates"]}
        if not chart <= extra <= pool or chart & rejected or not rejected <= extra:
            raise RuntimeError("unpublished chart proposal")
        before, after = keys(base["triples"]), keys(result["triples"])
        roles = expected_roles(gold)
        changes = Counter(extra=len(extra), extra_hit=len(extra & gold.keys()),
                          below_floor=len(rejected), below_floor_hit=len(rejected & gold.keys()),
                          path_pruned=len(extra - rejected - chart),
                          path_pruned_hit=len((extra - rejected - chart) & gold.keys()),
                          on_chart=len(chart), chart_hit=len(chart & gold.keys()),
                          emitted=len(extra & current.keys()), emitted_hit=len(extra & current.keys() & gold.keys()),
                          added=len(pool - prior), added_hit=len((pool - prior) & gold.keys()),
                          lost=len(prior - pool), lost_hit=len((prior - pool) & gold.keys()),
                          event_gained=len((current.keys() - original.keys()) & gold.keys()),
                          event_lost=len((original.keys() - current.keys()) & gold.keys()),
                          added_tp=len((after - before) & roles), lost_tp=len((before - after) & roles),
                          added_fp=len((after - before) - roles), lost_fp=len((before - after) - roles),
                          new_history_error=len(history(after - before) - roles),
                          new_assertion_error=sum(event["factuality"] == "asserted" and
                                                  original.get(key, {}).get("factuality") != "asserted" and
                                                  gold.get(key, {}).get("factuality") != "asserted"
                                                  for key, event in current.items()))
        counts.update(changes)
        by_family[row["family"]].update(changes)
    return dict(counts=counts, by_family=dict(by_family),
                omit_net_candidates={name: counts["added_hit"] - counts["lost_hit"] - values["added_hit"]
                                     + values["lost_hit"] for name, values in sorted(by_family.items())})


def evaluate(rows, models):
    records = {arm: [] for arm in ARMS}
    for index, row in enumerate(rows):
        model = models[row["family"]]
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            records[arm].append(infer(row["turns"], model, arm))
    report = {}
    baseline = [item[0] for item in records["B"]]
    for arm, data in records.items():
        results = [item[0] for item in data]
        metrics = score_all(rows, results)
        times = sorted(item[-1] for item in data)
        entry = dict(metrics=metrics, exact=recount(rows, results, metrics), calls=len(times),
                     digest=digest(results), cpu_ms=[round(times[ceil(len(times) * quantile) - 1], 4)
                                                     for quantile in (.5, .95, .99)],
                     cpu_dialogues_s=round(len(times) * 1000 / sum(times), 3))
        if arm != "B":
            entry.update(paired=paired(rows, baseline, data), families=family_audit(rows, baseline, results))
            counts = entry["paired"]["counts"]
            original = report["B"]["metrics"]
            if (metrics["predicate_candidates_hit"] - original["predicate_candidates_hit"]
                    != counts["added_hit"] - counts["lost_hit"] or
                    metrics["role_hit"] - original["role_hit"] != counts["added_tp"] - counts["lost_tp"]):
                raise RuntimeError("paired gains disagree with the frozen scorer")
        report[arm] = entry
    return report


def run():
    train, dev, _ = inputs()
    start = process_time_ns()
    from jieba.posseg import cut
    list(cut(train[0]["turns"][0]["text"]))
    cold = (process_time_ns() - start) / 1e6
    families = sorted({row["family"] for row in train})
    models, fits = {}, []
    with threadpool_limits(limits=1):
        for offset in range(5):
            held = set(families[offset::4]) if offset < 4 else set()
            start = process_time_ns()
            model = Triggers.fit([row for row in train if row["family"] not in held], cut)
            fits.append(dict(cpu_ms=round((process_time_ns() - start) / 1e6, 4), held=sorted(held),
                             width=model.width, char=fingerprint(model.char), tagged=fingerprint(model.tagged)))
            models.update(dict.fromkeys(held, model))
        for arm in ARMS:
            infer(train[0]["turns"], model, arm)
        results = dict(train_oof=evaluate(train, models),
                       dev=evaluate(dev, dict.fromkeys((row["family"] for row in dev), model)))
    return dict(schema="trigger95.v1", inputs=dict(train=digest(train), dev=digest(dev)),
                jieba=version("jieba"), sklearn=version("scikit-learn"), cold_pos_cpu_ms=round(cold, 4),
                fits=fits, generation_calls=0, warmups=len(ARMS), results=results,
                peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True, ensure_ascii=False))
