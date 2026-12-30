"""Open paired development controls for credits following text in a later delivery.

Run with python -B -m scripts.journal60. The target is the source message, which
remains visible in every case. No event text leaves the process.
"""
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from unittest.mock import patch

from scripts.audit_session59 import digest, revoke, row, totals, trial
from s90_lanes.integration import report_journal


def cases():
    for kind, text, width in (("drink", "我买了奶茶。", 1), ("fear", "我害怕了。", 2)):
        source = row("source", text)
        peer = row("peer", "嗯。", speaker="B")
        aside = row("aside", "路很滑。")
        now = row("now", "我喝了奶茶。")
        many = row("credit", "我弄丢了伞。以上几句都是他的原话。")
        other = row("credit", "我弄丢了伞。这是他的原话。")
        edit = row("credit", "晴天。", version=2)
        reply = dict(many, reply_to=["source", 1])
        for name, permitted, updates in (
            ("many", False, [many]),
            ("all", False, [row("credit", "🪁我很累。以上都是他的留言。")]),
            ("ornament", False, [row("credit", "🌧️。这是他的原话。")]),
            ("many-repeat", False, [many, source, many]),
            ("many-explicit", False, [peer, aside, reply]),
            ("many-aggregate", False, [aside, many]),
            ("many-next", False, [row("credit", many["text"] + "现在轮到我发言。")]),
            ("many-withdrawn", False, [many, revoke("credit")]),
            ("many-edited", False, [many, edit, many]),
            ("last", True, [other]),
            ("many-peer", True, [peer, many]),
            ("many-another", True, [aside, dict(many, reply_to=["aside", 1])]),
            ("many-speaking", True, [row("credit", "现在轮到我发言。" + many["text"])]),
            ("many-question", True, [row("credit", many["text"][:-1] + "？")]),
            ("many-internal", True, [row("credit", "她说：" + many["text"])]),
            ("many-quote", True, [row("credit", "“" + many["text"] + "”")]),
            ("many-stop", True, [row("credit", "引用结束。" + many["text"])]),
            ("many-paragraph", True, [row("credit", "写好了。\n\n" + many["text"])]),
            ("many-foreign", True, [dict(many, speaker="B")]),
            ("last-withdrawn", True, [other, revoke("credit")]),
        ):
            yield dict(name=name, kind=kind, permitted=permitted, rows=[source, *updates, now],
                       ref=["source", 1], span=[1, 1 + width])


def first(text, cues):
    cue = next((c for c in cues if c.kind != "blank"), None)
    return cue if cue and cue.kind in ("all", "many", "last") else None


def any_credit(text, cues):
    return next((c for c in cues if c.kind in ("all", "many", "last")), None)


def summarize(results, costs):
    misses = defaultdict(list)
    for r in results:
        for name, flag in r["decisions"].items():
            if flag != r["permitted"]:
                misses[name].append([r["name"], r["kind"]])
    return dict(totals=totals(results), misses=misses, calls=sum(r["calls"] for r in results),
                cpu_ms=[round(sorted(costs)[ceil(len(costs)*q)-1]/1e6, 3) for q in (.5, .95, .99)],
                per_s=round(1e9*len(costs)/sum(costs), 2))


def experiment():
    data = list(cases())
    stats = dict(inputs=digest(data), cases=len(data), generated=0,
                 ledger=sha256(Path(report_journal.__file__).read_bytes()).hexdigest())
    arms = [("first", first), ("any", any_credit), ("scope", report_journal._backward_caption)]
    for mode in ("live", "cold"):
        runs = defaultdict(list)
        for i, case in enumerate(data):
            pivot = i % len(arms)
            for name, policy in arms[pivot:] + arms[:pivot]:
                with patch.object(report_journal, "_backward_caption", policy):
                    runs[name].append(trial(case, mode))
        stats[mode] = {name: summarize(*zip(*items)) for name, items in runs.items()}
    if digest(data) != stats["inputs"]:
        raise ValueError("input mutated")
    return dict(stats, peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True, indent=2))
