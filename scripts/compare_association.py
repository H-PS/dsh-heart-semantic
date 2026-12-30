"""Reproducible, synthetic-only comparison of read-only association consumers."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter_ns

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from s90_lanes.integration import association


@dataclass(frozen=True)
class Case:
    name: str
    group: str
    rows: list[dict]
    gold: tuple[str, ...] = ()
    budget: int = 256


def message(key, text=None, **fields):
    row = dict(scope="synthetic", speaker="self", id=key, version=1)
    if text is not None:
        row["text"] = text
    row.update(fields)
    return row


def cases():
    old = message("a", "我买了咖啡。", allow_context=True)
    now = message("n", "我喝了咖啡。")
    photo = message("a", "我用相机拍了照片。", allow_context=True)
    scene = message("n", "我用相机拍了风景。")
    parent = message("p", "我买了鲜花。")
    child = dict(old, reply_to=["p", 1])
    grandchild = message("g", "我也买了咖啡。", allow_context=True, reply_to=["a", 1])
    permitted = dict(parent, allow_context=True)
    withdrawn = message("p", version=2, withdrawn=True)
    history = [message(str(index), "嗯。", allow_context=True) for index in range(49)]
    yes = ("a:1",)
    return [
        Case("theme", "theme", [old, now], yes),
        Case("feeling", "theme", [old, dict(now, text="我喜欢咖啡。")], yes),
        Case("direct", "theme", [old, dict(now, reply_to=["a", 1])], yes),
        Case("movie", "theme", [dict(old, text="我看了电影。"), dict(now, text="我推荐电影。")], yes),
        Case("tool_reply", "relation", [dict(old, text="我买了相机。"),
                                        dict(scene, reply_to=["a", 1])], yes),
        Case("tool_no_reply", "relation", [dict(old, text="我买了相机。"), scene]),
        Case("photo", "method", [photo, scene], yes),
        Case("writing", "method", [dict(old, text="我用毛笔写了春联。"),
                                    dict(now, text="我用毛笔写了贺卡。")], yes),
        Case("different_action", "method", [photo, dict(scene, text="我用相机录了视频。")]),
        Case("different_tool", "method", [photo, dict(scene, text="我用手机拍了风景。")]),
        Case("distance8", "method", [photo, *history[:7], scene], yes),
        Case("distance9", "method", [photo, *history[:8], scene]),
        Case("time_match", "time", [dict(old, text="今天我买了咖啡。"),
                                   dict(now, text="今天我喝了咖啡。")], yes),
        Case("time_conflict", "time", [dict(old, text="昨天我买了咖啡。"),
                                      dict(now, text="今天我喝了咖啡。", reply_to=["a", 1])]),
        Case("near_word", "negative", [old, dict(now, text="我买了咖啡豆。")]),
        Case("new_topic", "negative", [old, dict(now, text="我看了电影。")]),
        Case("unresolved", "negative", [old, dict(now, text="我喝了它。")]),
        Case("no_event", "negative", [old, dict(now, text="嗯。")]),
        Case("question", "negative", [old, dict(now, text="我喝了咖啡吗？")]),
        Case("maybe", "negative", [old, dict(now, text="我可能喝了咖啡。")]),
        Case("denied", "isolation", [dict(old, allow_context=False), now]),
        Case("no_grant", "isolation", [message("a", old["text"]), now]),
        Case("peer", "isolation", [dict(old, speaker="peer"), now]),
        Case("peer_focus", "isolation", [old, dict(now, speaker="peer")]),
        Case("other_subject", "isolation", [dict(old, text="他买了咖啡。"), now]),
        Case("recipient", "isolation", [dict(old, text="我给他买了咖啡。"), now]),
        Case("quoted", "isolation", [dict(old, text="她说“我买了咖啡。”"), now]),
        Case("mixed", "isolation", [dict(old, text="我买了咖啡，他买了鲜花。"), now]),
        Case("negation", "isolation", [dict(old, text="我没买咖啡。"), now]),
        Case("mixed_focus", "isolation", [old, dict(now, text="我喝了咖啡，他也喝了。")]),
        Case("denied_parent", "isolation", [parent, child, now]),
        Case("peer_ancestor", "isolation", [dict(permitted, speaker="peer"), child, grandchild, now]),
        Case("denied_focus_parent", "isolation", [parent, old, dict(now, reply_to=["p", 1])]),
        Case("withdraw_chain", "isolation", [permitted, child, grandchild, withdrawn, child, now]),
        Case("edit_chain", "isolation", [permitted, child, grandchild,
                                         dict(permitted, version=2, text="我看了电影。"), now]),
        Case("edit_revoke", "isolation", [old, dict(old, version=2, allow_context=False), now]),
        Case("edit_replace", "revision", [dict(old, text="我买了果汁。"), dict(old, version=2), now],
             ("a:2",)),
        Case("redeliver", "revision", [old, old, now, now], yes),
        Case("authorized_chain", "revision", [permitted, child, now], yes),
        Case("window50", "long", [old, *history[:48], now], yes),
        Case("evicted", "long", [old, *history, now]),
        Case("parent_evicted", "isolation", [permitted, child, *history[:48], now]),
        Case("zero", "budget", [old, now], budget=0),
        Case("short", "budget", [dict(old, text="🎈我买了咖啡。"), now], budget=7),
        Case("exact", "budget", [dict(old, text="🎈我买了咖啡。"), now], yes, 8),
        Case("duplicate", "budget", [old, dict(old, id="b"), now], ("b:1",)),
        Case("echo", "budget", [old, dict(now, text=old["text"])]),
        Case("pack", "budget", [old, dict(old, id="b", text="我订了咖啡。"),
                                dict(old, id="c", text="🎈我带了咖啡。"), now], ("a:1", "b:1"), 12),
        Case("modal", "negative", [dict(old, text="我应该买咖啡。"), now]),
        Case("conditional", "negative", [old, dict(now, text="如果我喝了咖啡。")]),
        Case("plan", "negative", [old, dict(now, text="我准备喝咖啡。")]),
        Case("reported", "isolation", [dict(old, text="听说我买了咖啡。"), now]),
        Case("unparsed_tail", "isolation", [dict(old, text="我买了咖啡，他呢。"), now]),
        Case("unparsed_focus", "isolation", [old, dict(now, text="我喝了咖啡。她呢。")]),
        Case("self_correction", "negative", [dict(old, text="我买了咖啡。其实没有。"), now]),
        Case("two_events", "theme", [dict(old, text="我买了咖啡。我看了电影。"), now], yes),
        Case("two_focus", "theme", [old, message("b", "我看了电影。", allow_context=True),
                                    dict(now, text="我喝了咖啡。我也看了电影。")], ("a:1", "b:1")),
        Case("place_conflict", "relation", [dict(old, text="我在学校买了咖啡。"),
                                            dict(now, text="我在家喝了咖啡。", reply_to=["a", 1])]),
        Case("place_match", "relation", [dict(old, text="我在家买了咖啡。"),
                                         dict(now, text="我在家喝了咖啡。")], yes),
        Case("method_time", "time", [dict(photo, text="昨天我用相机拍了照片。"),
                                     dict(scene, text="今天我用相机拍了风景。")]),
        Case("method_unresolved", "method", [dict(photo, text="我用这个拍了照片。"),
                                             dict(scene, text="我用这个拍了风景。")]),
        Case("method_peer", "isolation", [dict(photo, speaker="peer"), scene]),
        Case("reply_only", "relation", [old, dict(scene, reply_to=["a", 1])]),
        Case("corrected_topic", "revision", [old, dict(old, version=2, text="我买了果汁。"), old, now]),
        Case("rebound_reply", "revision", [permitted, child, dict(permitted, version=2),
                                          dict(child, version=2, reply_to=["p", 2]), now], ("a:2",)),
        Case("withdraw_direct", "isolation", [old, message("a", version=2, withdrawn=True), old, now]),
        Case("focus_replaced", "revision", [old, now, dict(now, version=2, text="我喝了果汁。")]),
        Case("echo_punctuation", "budget", [old, dict(now, text=" 我买了咖啡！\n")]),
        Case("priority", "budget", [old, dict(old, id="b", text="我订了咖啡。"),
                                    dict(now, reply_to=["a", 1])], yes, 6),
        Case("cap", "budget", [old, dict(old, id="b", text="我订了咖啡。"),
                               dict(old, id="c", text="我带了咖啡。"),
                               dict(old, id="d", text="我也买了咖啡。"), now], ("b:1", "c:1", "d:1")),
        Case("detour", "long", [photo, *history[:4], message("p", "我看了电影。", allow_context=True),
                                scene], yes),
        Case("alternate", "long", [old, *[message(str(index), "我看了电影。", allow_context=True)
                                         for index in range(20)], now], yes),
    ]


def _stats(samples):
    ordered = sorted(samples)
    return {f"p{percentile}": round(ordered[ceil(len(ordered) * percentile / 100) - 1] / 1e6, 4)
            for percentile in (50, 95, 99)}


def _summarize(counts, failures, bases):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return dict(tp=tp, fp=fp, fn=fn, precision=round(tp / max(1, tp + fp), 4),
                recall=round(tp / max(1, tp + fn), 4), f1=round(2 * tp / max(1, 2 * tp + fp + fn), 4),
                exact=counts["exact"], rejected_negatives=counts["rejected"],
                empty_positives=counts["missed"], isolation_hits=counts["isolation"],
                used_utf16=counts["used"], bases=dict(bases), errors=failures)


def run(mode="candidate", repeat=3):
    suite = cases()
    arms = association.ARMS
    totals = {arm: Counter() for arm in arms}
    bases = {arm: Counter() for arm in arms}
    errors = {arm: [] for arm in arms}
    healthy = 0
    elapsed = []
    long_elapsed = []
    for iteration in range(repeat + 1):
        for case in suite:
            start = perf_counter_ns()
            result = association.compare_association(case.rows, scope="synthetic", self_speaker="self",
                                                     mode=mode, budget_utf16=case.budget)
            duration = perf_counter_ns() - start
            if not result["healthy"] or result["current"]["text"] != case.rows[-1]["text"]:
                raise RuntimeError(f"decoder or original-text failure: {case.name}")
            if iteration:
                elapsed.append(duration)
                if result["history_size"] >= 19:
                    long_elapsed.append(duration)
                continue
            if not healthy:
                first_call_ms = round(duration / 1e6, 4)
            healthy += 1
            expected = set(case.gold)
            for arm, output in result["arms"].items():
                actual = {f"{src['id']}:{src['version']}" for src in output["sources"]}
                sizes = sum(len(item["text"].encode("utf-16-le")) // 2 for item in output["context"])
                if not (sizes == output["used_utf16"] <= case.budget and
                        len(actual) == len(output["association"]) == len(output["context"]) <= 3):
                    raise RuntimeError(f"packing failure: {case.name}/{arm}")
                totals[arm].update(tp=len(actual & expected), fp=len(actual - expected),
                                   fn=len(expected - actual), exact=int(actual == expected),
                                   rejected=int(not expected and not actual), used=sizes,
                                   missed=int(bool(expected) and not actual),
                                   isolation=int(case.group == "isolation" and bool(actual)))
                bases[arm].update(link["basis"] for link in output["association"])
                if actual != expected:
                    errors[arm].append(case.name)
    try:
        import resource
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            peak_rss //= 1024
    except ImportError:
        peak_rss = None
    return dict(mode=mode, engine=result["engine"], cases=len(suite), healthy=healthy,
                positives=sum(bool(case.gold) for case in suite), gold=sum(len(case.gold) for case in suite),
                isolation=sum(case.group == "isolation" for case in suite),
                arms={arm: _summarize(totals[arm], errors[arm], bases[arm]) for arm in arms},
                first_call_ms=first_call_ms, measured=len(elapsed), warm_ms=_stats(elapsed),
                long_ms=_stats(long_elapsed), windows_per_second=round(len(elapsed) * 1e9 / sum(elapsed), 2),
                peak_rss_kib=peak_rss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "candidate"), default="candidate")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    print(json.dumps(run(args.mode, args.repeat), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
