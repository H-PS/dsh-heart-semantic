"""Paired development probes for the versioned personal projections, not semantic gold."""
import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path
import resource
from statistics import median, quantiles
from time import perf_counter_ns
from unittest.mock import patch

from s90_lanes.integration import discourse90
from s90_lanes.integration.report_journal import ReportSession


PAIRS = (
    ("delivery", True, "同事转发给我：", "同事给我寄了画。"),
    ("record", True, "室友刚发来一段话：", "室友刚发来一张图。"),
    ("credit", False, "刚刚那句话是室友说的。", "刚刚那句话是我说的。"),
    ("disavow", False, "上一句不是我的原话。", "上一句就是我的原话。"),
    ("correction", False, "刚才那句我讲错了。", "刚才那句我没讲错。"),
    ("quotation", False, "这句话是她的原话。", "她说：“这句话是她的原话。”"),
    ("repair", False, "我撤回上一句。", "如果我撤回上一句，你会怎么想？"),
    ("explicit", True, "他说：", "我自己说说我的事。"),
)


def cases():
    for family, forward, veto, keep in PAIRS:
        for allow, text in ((False, veto), (True, keep)):
            for target, predicate, emotion in (("我买了咖啡。", "买", False), ("我害怕了。", "害怕", True)):
                def entry(key, body):
                    return dict(id=key, scope="room", speaker="A", version=1, text=body, allow_context=True)

                rows = [entry("target", target), entry("control", text)]
                if forward:
                    rows.reverse()
                rows.extend([dict(id="control", scope="room", speaker="A", version=2, withdrawn=True),
                             entry("last", "我喝了咖啡。")])
                yield family, allow, predicate, emotion, rows


def measure(policy):
    groups = defaultdict(Counter)
    elapsed = []
    for family, allow, predicate, emotion, rows in cases():
        session = ReportSession(scope="room", self_speaker="A", modal_policy="clausal", ancestor_policy=policy)
        counts = groups[family]
        label = "allow" if allow else "deny"
        counts[label] += 1
        counts[label + "_emotion"] += int(emotion)
        prior = False
        for size in range(1, len(rows) + 1):
            started = perf_counter_ns()
            output = session.begin(rows[:size])
            elapsed.append((perf_counter_ns() - started) / 1e6)
            if size not in (2, 4):
                continue
            assert output["healthy"] and output["authorized"]
            assert output["pas"]["current"]["text"] == rows[size - 1]["text"]
            slot = output["sources"].index(dict(id="target", version=1, speaker="A"))
            span = [slot, 1, 1 + len(predicate)]
            views = output["consumer_views"]
            def present(stream):
                return any(event["predicate"] == span for event in stream)

            phase = "active" if size == 2 else "tail"
            seen = present(views["life"]["events"])
            counts[f"{label}_{phase}_life"] += seen
            counts[f"{label}_{phase}_evidence"] += present(views["core"]["personal_evidence"])
            if emotion:
                counts[f"{label}_{phase}_reports"] += present(views["emotion"]["self_reports"])
            if size == 4:
                counts[label + "_pas"] += any(item["turn"] == slot for item in output["pas"]["context"])
                counts[label + "_revived"] += seen and not prior
            prior = seen
    total = Counter()
    for counts in groups.values():
        total.update(counts)
    return dict(groups=groups, total=total,
                omit={name: {key: total[key] - counts[key] for key in total} for name, counts in groups.items()},
                calls=len(elapsed), p50_ms=median(elapsed), p95_ms=quantiles(elapsed, n=100)[94])


def ablate(name):
    if name not in ("forward", "backward"):
        return measure(name)
    reader = partial(discourse90.refine, forward=name == "forward", backward=name == "backward")
    with patch.object(discourse90, "refine", reader):
        return measure("provenance")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("policies", nargs="+", choices=("guarded", "revision", "forward", "backward", "provenance"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    results = {name: ablate(name) for name in args.policies}
    for name, result in results.items():
        print(name, result["total"], result["p50_ms"], result["p95_ms"])
        print({key: (counts["deny_tail_life"], counts["allow_tail_life"]) for key, counts in result["groups"].items()})
    if args.out:
        data = dict(arms=results, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, generation_calls=0)
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
