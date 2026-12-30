"""Synthetic FocusSession replay. Run in separate processes before and after a change."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes.integration import focus, shadow


def reference(key, version=1):
    return dict(scope="room", speaker="A", id=key, version=version)


def message(key, text, **fields):
    return dict(dict(reference(key), text=text), **fields)


def cases():
    for kind, text in (("relative", "我撤回上一句。"), ("target", "我取消咖啡。"),
                       ("replacement", "我说错了，我订了红茶。")):
        for issue in ("private", "expired", "withdrawn", "shared"):
            yield kind + "_" + issue, text, issue, True
    for kind, text in (("negation", "我没有取消咖啡。"), ("quote", "他说：“我取消咖啡。”"),
                       ("hypothesis", "如果取消咖啡，我会告诉你。"), ("other", "我买了茶杯。")):
        yield kind, text, "private", False


def replay(control, issue):
    now = 1
    session = focus.FocusSession(scope="room", self_speaker="A", mode="candidate", clock=lambda: now)
    rows = [message("order", "我订了咖啡。", allow_context=True, long_term_intent=True),
            message("change", control, allow_context=issue != "private")]
    if issue == "expired":
        rows[1]["expires_at"] = 2
    first = session.begin(rows)
    immediately = session.snapshot(first)
    if issue == "withdrawn":
        rows.append(dict(reference("change", 2), withdrawn=True))
        if session.begin(rows) is not None:
            raise RuntimeError("tombstone initiated reply")
    now = 3
    rows.append(message("new", " 🎈我喝了咖啡。\n"))
    root = session.begin(rows)
    if session.claim_recall(root):
        session.merge(root, [reference("order")])
    after = session.snapshot(root)
    if (not all(row["healthy"] and row["selected"] == "candidate" for row in (immediately, after))
            or after["pas"]["current"]["text"] != rows[-1]["text"] or session.snapshot(first) is not None):
        raise RuntimeError("unhealthy decode, changed original or stale callback")
    return dict(intent_now=0 in immediately["pco"]["intent_turns"], intent_next=0 in after["pco"]["intent_turns"],
                pas_next=any(item["turn"] == 0 for item in after["pas"]["context"]))


def run(repeats=5):
    scenarios = list(cases())
    decode = shadow.analyze_dialogue
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return decode(*args, **kwargs)

    result, samples = {}, []
    with patch.object(shadow, "analyze_dialogue", counted):
        replay("我买了茶杯。", "private")
        calls = 0
        cpu_start = process_time_ns()
        start = perf_counter_ns()
        for _ in range(repeats):
            for name, cue, issue, revised in scenarios:
                then = perf_counter_ns()
                actual = dict(revised=revised, **replay(cue, issue))
                samples.append((perf_counter_ns() - then) / 1e6)
                if result.setdefault(name, actual) != actual:
                    raise RuntimeError("nondeterministic result")
        elapsed = (perf_counter_ns() - start) / 1e9
        cpu = (process_time_ns() - cpu_start) / 1e6
    if calls != len(samples) * 2:
        raise RuntimeError("unexpected decode count")
    samples.sort()
    bad = Counter()
    for row in result.values():
        for key in ("intent_now", "intent_next", "pas_next"):
            prefix = "revived_" if row["revised"] else "lost_positive_"
            bad[prefix + key] += row[key] == row["revised"]
    return dict(scenarios=result, errors=bad, repeats=repeats, decoded=calls, generated=0,
                peak_kib=getrusage(RUSAGE_SELF).ru_maxrss, cpu_ms=round(cpu, 3),
                pairs_per_s=round(len(samples)/elapsed, 2),
                wall_ms={f"p{q}": round(samples[(q * len(samples)-1)//100], 3) for q in (50, 95, 99)},
                sha256={Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
                        for path in (focus.__file__, __file__)})


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
