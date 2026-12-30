"""Compare local routes on public stage-0 fixtures, never the evaluation holdout."""
from __future__ import annotations

import argparse
from copy import deepcopy
from functools import partial
import json
from math import ceil
import resource
from time import perf_counter_ns, process_time_ns

from s90_integrated import score
from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import span_key, validate_result
from s90_lanes.integration import analyze_dialogue


_ROUTES = {
    "external_b": partial(decode_dialogue, route="external_b"),
    "s90-integrated": decode_dialogue,
    "s90-engine": partial(analyze_dialogue, config={"mode": "candidate"}),
    "s90-shadow": partial(analyze_dialogue, config={"mode": "shadow"}),
}
_PROBES = (
    ("assertion", "我买了花瓶。", 1, 2, "asserted", "speaker"),
    ("assertion", "𠮷🧑🏽‍💻我喜欢小花。", 10, 12, "asserted", "speaker"),
    ("negation", "我没有买花瓶。", 3, 4, "not_asserted", "speaker"),
    ("negation", "我不喜欢这本书。", 2, 4, "not_asserted", "speaker"),
    ("quotation", "小池说：“我喜欢这本书。”", 6, 8, "not_asserted", "reported"),
    ("quotation", "她说“我买了花瓶”。", 4, 5, "not_asserted", "reported"),
    ("hypothesis", "如果我买了花瓶，就放在窗边。", 3, 4, "not_asserted", "speaker"),
    ("hypothesis", "假如我喜欢这本书呢？", 3, 5, "not_asserted", "speaker"),
)
_LONG_DIALOGUE = [
    {"speaker": "user", "text": "𠮷🧑🏽‍💻我昨天买了花瓶。"},
    {"speaker": "peer", "text": "你更喜欢蓝色还是白色？"},
    {"speaker": "user", "text": "更正，我买的是茶壶，不是花瓶。"},
    {"speaker": "peer", "text": "收到，先不把花瓶记成事实。"},
    {"speaker": "user", "text": "我喜欢桂花茶。"},
    {"speaker": "peer", "text": "这是确定的喜好吗？"},
    {"speaker": "user", "text": "不，我还没决定。"},
    {"speaker": "peer", "text": "那先作为未决事项。"},
    {"speaker": "user", "text": "小池说：“我想去东京。”"},
    {"speaker": "peer", "text": "如果明天下雨呢？"},
    {"speaker": "user", "text": "取消去公园的计划。"},
    {"speaker": "peer", "text": "好的，取消状态要保留。"},
    {"speaker": "user", "text": "我改口，周末去书店。"},
    {"speaker": "peer", "text": "这个安排还没有确认吗？"},
    {"speaker": "user", "text": "对，可能买两本书。"},
    {"speaker": "peer", "text": "记作可能，不作已发生事实。"},
    {"speaker": "user", "text": "我喜欢猫。"},
    {"speaker": "peer", "text": "但你不养猫，对吗？"},
    {"speaker": "user", "text": "刚才说错了，我养的是鱼。"},
    {"speaker": "peer", "text": "明白，最后的纠正覆盖前面的养猫说法。"},
]


def _history(triples):
    return {triple for triple in triples if triple[2][0] < triple[0][0]}


def _extra_metrics(golds, results):
    history_hits = history_predicted = history_gold = exact = total = 0
    for gold, result in zip(golds, results, strict=True):
        expected = _history(score._gold_triples(gold))
        predicted = _history(score._predicted_triples(result))
        history_hits += len(expected & predicted)
        history_predicted += len(predicted)
        history_gold += len(expected)
        for reference in gold["events"]:
            total += 1
            matches = [frame for frame in result["events"]
                       if span_key(frame["predicate"]) == span_key(reference["predicate"])]
            if len(matches) != 1 or matches[0]["status"] != reference["status"]:
                continue
            exact += score._gold_triples({"events": matches}) == score._gold_triples({"events": [reference]})
    return dict(historical_hits=history_hits, historical_predicted=history_predicted,
                historical_gold=history_gold, historical_precision=(
                    round(history_hits / history_predicted, 6) if history_predicted else None),
                exact_event_hits=exact, event_gold=total,
                exact_event_accuracy=round(exact / total, 6) if total else None)


def _probe_scopes(decode):
    counts = {}
    for group, text, start, end, factuality, source in _PROBES:
        totals = counts.setdefault(group, dict(cases=0, matched=0, factuality=0, source=0))
        turns = [{"speaker": "user", "text": text}]
        result = decode(turns)
        matches = [frame for frame in result["events"] if span_key(frame["predicate"]) == (0, start, end)]
        totals["cases"] += 1
        if len(matches) == 1:
            totals["matched"] += 1
            totals["factuality"] += matches[0].get("factuality") == factuality
            totals["source"] += matches[0].get("source") == source
    return counts


def _percentiles(values):
    timings = sorted(values)
    return {f"p{level}": round(timings[ceil(len(timings) * level / 100) - 1] / 1e6, 4)
            for level in (50, 95, 99)}


def _measure(decode, dialogs, repeat):
    cpu, wall = [], []
    for _ in range(repeat):
        for turns in dialogs:
            start_cpu, start_wall = process_time_ns(), perf_counter_ns()
            output = decode(turns)
            wall.append(perf_counter_ns() - start_wall)
            cpu.append(process_time_ns() - start_cpu)
            if output["diagnostics"].get("selected") == "empty":
                raise RuntimeError("cannot time an unavailable decoder")
            del output
    return dict(samples=len(cpu), cpu_ms=_percentiles(cpu), wall_ms=_percentiles(wall),
                dialogs_per_second=round(len(wall) * 1e9 / sum(wall), 2))


def compare(route, repeat):
    if repeat < 1:
        raise ValueError("repeat must be positive")
    decode = _ROUTES[route]
    rows = score._load(score.INPUT)
    golds = score._load(score.GOLD)
    dialogs = [row["turns"] for row in rows]
    stress = deepcopy(_LONG_DIALOGUE)
    before = deepcopy((dialogs, stress))
    start = perf_counter_ns()
    results = [decode(dialogs[0])]
    cold_ms = round((perf_counter_ns() - start) / 1e6, 4)
    results.extend(decode(turns) for turns in dialogs[1:])
    for turns, result in zip(dialogs, results, strict=True):
        validate_result(result, turns)
    validate_result(decode(stress), stress)
    metrics = score._score(rows, golds, results)
    metrics.update(_extra_metrics(golds, results))
    selected = [result["diagnostics"].get("selected", route) for result in results]
    if "empty" in selected:
        raise RuntimeError("no stage-0 prediction available")
    scopes = _probe_scopes(decode)
    short = _measure(decode, dialogs, repeat)
    long = _measure(decode, [stress], repeat)
    if (dialogs, stress) != before:
        raise RuntimeError("input mutation during comparison")
    return dict(route=route, selected=selected, dataset="synthetic-stage0", metrics=metrics,
                scopes=scopes, first_wall_ms=cold_ms, two_turn=short, twenty_turn=long,
                peak_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=_ROUTES, required=True)
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()
    print(json.dumps(compare(args.route, args.repeat), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
