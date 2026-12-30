"""Synthetic edit lifetimes through ReportSession, separate processes per arm."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes.integration import association, report_journal, shadow


def cases():
    # All contain an independently current, same-topic assertion. A first-person
    # semantic edit reduces eligibility; removing the control is not reassertion.
    for name, cue, retire in (
            ("relative", "我撤回上一句。", True), ("target", "我取消咖啡。", True),
            ("correction", "我说错了，我买了茶叶。", True),
            ("negation", "我没有取消咖啡。", False), ("quoted", "他说：“我取消咖啡。”", False),
            ("hypothetical", "如果取消咖啡，我会告诉你。", False),
            ("unrelated", "我买了茶杯。", False)):
        for change in ("withdraw", "amend", "expire"):
            yield f"{name}-{change}", cue, retire, change, 0
    for count in (20, 50):
        for cue, retire in (("我撤回上一句。", True), ("我买了茶杯。", False)):
            yield f"long-{count}-{int(retire)}", cue, retire, "withdraw", count - 4


def deliveries(cue, change, peers):
    def row(key, text):
        return dict(id=key, speaker="speaker", version=1, text=text, scope="room", allow_context=True)

    old = row("order", "🧊我订了咖啡。")
    control = row("cue", cue)
    if change == "expire":
        control["expires_at"] = 2
    rows = [old, control]
    if change == "withdraw":
        rows.append(dict(id="cue", speaker="speaker", scope="room", version=2, withdrawn=True))
    if change == "amend":
        rows.append(dict(control, version=2, text="嗯。"))
    rows.extend(dict(row(str(i), "嗯。"), speaker="peer") for i in range(peers))
    return [*rows, row("now", "我喝了咖啡。")]


def measure(policy):
    opts = dict(scope="room", self_speaker="speaker", modal_policy="clausal", ancestor_policy=policy)
    rows = {name: (retire, deliveries(cue, change, peers)) for name, cue, retire, change, peers in cases()}
    calls = 0
    decode = shadow.analyze_dialogue

    def counted(*args):
        nonlocal calls
        calls += 1
        return decode(*args)

    # Only the synthetic monotone clock and the call counter are injected.
    results, totals, cpu, wall = {}, Counter(), [], []
    now = 1
    with patch.object(association, "monotonic", side_effect=lambda: now), \
            patch.object(shadow, "analyze_dialogue", side_effect=counted):
        report_journal.ReportSession(**opts).begin(deliveries("我醒了。", "amend", 0)[:1])
        calls = 0
        for name, (retire, journal) in rows.items():
            session = report_journal.ReportSession(**opts)
            for i in range(1, len(journal) + 1):
                now = 1 if i <= 2 else 2
                start, clock = process_time_ns(), perf_counter_ns()
                out = session.begin(journal[:i], compare=True)
                wall.append(perf_counter_ns() - clock)
                cpu.append(process_time_ns() - start)
                if i == 2:
                    blob = session.checkpoint()
                    pin = sha256(blob).hexdigest()
                    prior = calls
                    restored = report_journal.ReportSession.restore(
                        journal[:i], **opts, checkpoint=blob, expected_sha256=pin)
                    if prior != calls or restored.checkpoint() != blob:
                        raise RuntimeError("non-identical recovery or unexpected inference")
                elif i > 2 and restored.begin(journal[:i], compare=True) != out:
                    raise RuntimeError("recovery drift")
            if not out["authorized"] or not out["healthy"] or out["pas"]["current"]["text"] != journal[-1]["text"]:
                raise RuntimeError("incomplete projection")
            views = out["consumer_views"]
            obs = dict(evidence=any(r["source"]["id"] == "order" for r in views["core"]["personal_evidence"]),
                       life=any(r["predicate"] == [0, 3, 4] for r in views["life"]["events"]),
                       current=any(r["source"]["id"] == "now" for r in views["core"]["personal_evidence"]))
            for key, channel in dict(pas=out["pas"], **out["arms"]).items():
                obs[key] = any(r["turn"] == 0 for r in channel["context"])
            group = "retire" if retire else "allow"
            totals[group] += 1
            for spec, selected in obs.items():
                totals[f"{group}_{spec}"] += int(selected)
            results[name] = dict(**obs, retire=retire, deliveries=len(journal), checkpoint_bytes=len(blob))

    def timing(samples):
        return {**{f"p{q}_ms": round(sorted(samples)[ceil(q * len(samples) / 100) - 1] / 1e6, 5)
                   for q in (50, 95, 99)}, "per_s": round(len(samples) * 1e9 / sum(samples), 3)}

    return dict(policy=policy, version=out["consumer_version"], totals=totals, scenarios=results,
                sha256=sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                live=len(cpu), restored=len(cpu)-2*len(rows), decoded=calls, generated=0,
                cpu=timing(cpu), wall=timing(wall), peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=("guarded", "revision"))
    result = measure(parser.parse_args().policy)
    result["script_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    print(json.dumps(result, sort_keys=True, indent=2))
