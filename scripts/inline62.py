"""Open controls for inline reports. No external inputs or writes."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import resource
from time import process_time_ns

from s90_integrated.schema import utf16_length
from s90_lanes.integration import attribution38, views56


def cases():
    for head in ("🎐同事的原话是：", "转来的原句:", "朋友发来一句："):
        for group, own, prefix, suffix in (
            ("end", True, "我喜欢纸雕。", ""),
            ("line_ending", True, "我喜欢纸雕！", "\r\n"),
            ("joined", False, "我喜欢纸雕，", ""),
            ("nested", False, "我喜欢“纸雕”，", ""),
            ("nested_mark", False, "我喜欢「真的？」的结尾，", ""),
            ("explicit_end", False, "我喜欢纸雕。", "原文到此为止。"),
            ("aggregate", False, "我喜欢纸雕。", "以上都是朋友的原话。"),
            ("multiline", False, "我喜欢纸雕。\n", ""),
            ("return", True, "我喜欢纸雕。现在轮到我说，", ""),
            ("credit", False, "我喜欢纸雕。", "这是他的回复。"),
        ):
            for verb, end in (("害怕", "了。"), ("买", "了奶茶。")):
                start = utf16_length(head + prefix + "我")
                yield group, own, head + prefix + "我" + verb + end + suffix, [0, start, start + len(verb)]


def experiment():
    rows = list(cases())
    counters = {name: Counter() for name in ("scope", "life", "emotion")}
    costs, errors = [], Counter()
    selected = packed = 0
    for name, own, text, p in rows:
        inputs = [dict(id=str(i), version=1, text=t, allow_context=True, scope="local", speaker="A")
                  for i, t in enumerate((text, "我喝了奶茶。"))]
        start = process_time_ns()
        result = views56.build_journal(inputs, scope="local", self_speaker="A", compare=True)
        costs.append(process_time_ns() - start)
        if not result["healthy"] or not result["authorized"] or result["pas"]["current"]["text"] != inputs[1]["text"]:
            raise ValueError("degraded or altered input")
        views = result["consumer_views"]
        selected += any(e["predicate"] == p for e in views["core"]["events"])
        packed += any(a["context"] for a in (result["pas"], *result["arms"].values()))
        flags = dict(scope=not attribution38.in_report(p, [attribution38.report_ranges(text)]),
                     life=any(e["predicate"] == p for e in views["life"]["events"]))
        if p[2] - p[1] == 2:
            flags["emotion"] = any(e["predicate"] == p for e in views["emotion"]["self_reports"])
        for view, got in flags.items():
            counters[view][("t" if own == got else "f") + ("p" if got else "n")] += 1
            if got != own:
                errors[view + "/" + name] += 1
    return dict(counts=counters, errors=errors, selected=selected, any_context=packed, calls=len(costs),
                generated=0, cpu_ms=[round(sorted(costs)[ceil(len(costs)*q)-1]/1e6, 4) for q in (.5, .95, .99)],
                per_sec=round(len(costs)*1e9/sum(costs), 2), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                inputs=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                code=sha256(Path(attribution38.__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True, indent=2))
