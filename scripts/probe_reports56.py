"""Development probes for attribution across deliveries. Synthetic input only.

Measure the same marked utterance in Life, emotional self reports and PAS.
These cases are public paired controls, not an independent split or a host.
"""
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.integration import association, attribution38, shadow, views56


def scenarios():
    """Name, expected personal use, prefix, suffix. A tuple overrides speaker or grant."""
    peer = ("嗯。", "B", True)
    yield "heading/speech", False, ["同桌说："], []
    yield "heading/original", False, ["他的原话是："], []
    yield "heading/mail", False, ["来信："], []
    yield "quote/open", False, ["📨同桌说：“"], ["”"]
    yield "quote/nested", False, ["转述：“", "以下是原话：「"], ["」", "”"]
    yield "interruption/one", False, ["他说：“", peer], ["”"]
    yield "interruption/long", False, ["信里写着：「", *([peer] * 46)], ["」"]
    yield "interruption/other_quotes", False, ["来信：“", ("”", "B", True)], ["”"]
    yield "caption/one", False, [], ["这是他的原话。"]
    yield "caption/all", False, [], ["以上是她的留言。"]
    yield "caption/credit", False, [], ["——小章说"]
    yield "direct/base", True, [], []
    yield "direct/live", True, ["我来回答："], []
    yield "direct/completed", True, ["来信：我喝茶。"], []
    yield "direct/other", True, [("来信：", "B", True)], []
    yield "direct/closed", True, ["📨同桌说：“", "我回来了。”"], []
    yield "direct/denied", True, [], ["这不是他的原话。"]
    yield "direct/other_caption", True, [], [("这是他的原话。", "B", True)]
    # Indistinguishable for a consumer restricted to authorized texts.
    yield "gap/report", False, [("同桌说：", "A", False)], []
    yield "gap/direct", True, [("嗯。", "A", False)], []


def cases():
    for name, own, before, after in scenarios():
        for key, text, end in [("purchase", "我买了咖啡。", 2), ("fear", "我害怕了。", 3)]:
            messages = []
            for i, item in enumerate([*before, text, *after, "我喝了咖啡。"]):
                content, who, allow = (item, "A", True) if isinstance(item, str) else item
                messages.append(dict(scope="room", speaker=who, id=str(i), version=1, text=content,
                                     allow_context=allow))
            yield name, key, own, messages, [len(before), 1, end]


def projection(messages, predicate, kind, results):
    """No markup or expected decisions enter the decoder."""
    target = messages[predicate[0]]
    current = messages[-1]
    if any(not result["healthy"] or not result["authorized"] or result["selected"] != "candidate"
           for result in results.values()):
        raise ValueError("unexpected fallback or unavailable current turn")
    decision = {}
    for tag in ("shadow", "continuity"):
        result = results[tag]
        if (result["pas"]["current"] != dict(speaker=current["speaker"], text=current["text"])
                or result["sources"][predicate[0]]["id"] != target["id"]):
            raise ValueError("current utterance or coordinate mismatch")
        views = result["consumer_views"]
        for module, collection in (("life", "events"), ("emotion", "self_reports")):
            if module == "emotion" and kind != "fear":
                continue
            decision[tag + "/" + module] = any(
                event["predicate"] == predicate for event in views[module][collection])
        if kind == "purchase":
            decision[tag + "/pas"] = packed(result["pas"], predicate[0], target)
    if kind == "purchase":
        for arm, out in results["association"]["arms"].items():
            decision["association/" + arm] = packed(out, predicate[0], target)
    return decision


def packed(out, turn, target):
    if any((item["turn"] == turn) != (item["text"] == target["text"]) for item in out["context"]):
        raise ValueError("incorrect PAS source")
    return any(item["turn"] == turn for item in out["context"])


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def experiment():
    methods = dict(shadow=partial(shadow.build_shadow, mode="candidate"),
                   association=association.compare_association, continuity=views56.build_shadow)
    inputs = list(cases())
    pin = digest(inputs)
    times = {tag: [] for tag in methods}
    counts = Counter()
    measured = {}
    original = shadow.analyze_dialogue

    def counted(turns, config):
        counts[tag] += 1
        return original(turns, config)

    with patch.object(shadow, "analyze_dialogue", counted):
        for n, (name, key, own, messages, predicate) in enumerate(inputs):
            results = {}
            # Rotate entry order to share warm cache effects.
            order = list(methods)
            for tag in order[n % 3:] + order[:n % 3]:
                start = process_time_ns()
                results[tag] = methods[tag](messages, scope="room", self_speaker="A")
                times[tag].append((process_time_ns() - start) / 1e6)
            measured[name + "/" + key] = dict(own=own, **projection(messages, predicate, key, results))
    if digest(inputs) != pin or len(measured) != len(inputs):
        raise ValueError("mutated inputs or duplicate case")
    if any(counts[tag] != len(inputs) for tag in methods):
        raise ValueError("unexpected number of decoder calls")
    score = {}
    for result in measured.values():
        for field, got in result.items():
            if field != "own":
                outcome = ("tp" if result["own"] else "fp") if got else ("fn" if result["own"] else "tn")
                score.setdefault(field, Counter())[outcome] += 1
    latency = {tag: [round(sorted(values)[ceil(len(values) * q) - 1], 3) for q in (.5, .95, .99)]
               for tag, values in times.items()}
    pins = {Path(path).name: sha256(Path(path).read_bytes()).hexdigest()
            for path in (__file__, shadow.__file__, association.__file__, attribution38.__file__, views56.__file__)}
    return dict(rows=measured, inputs=pin, files=pins, scores=score, calls=counts,
                cpu_ms_p50_p95_p99=latency, peak_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                engine=results["continuity"]["engine_version"])


if __name__ == "__main__":
    print(json.dumps(experiment(), ensure_ascii=False, indent=2, sort_keys=True))
