"""Open Chinese negation contrasts for probe_negation59. Use a private process."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
import re

from scripts import probe_negation59 as probe
from s90_lanes.predicate.api import predict_consensus_candidates

# Stress the candidate with valid prepositional objects, competing propositions,
# cancellations and unknown constructions. The marked event is scored separately.
CASES = {
    "recipient": [
        ("并非我替他寄的信。", "寄", True),
        ("不是我替她们买的零食。", "买", True),
        ("不是我给你写的信。", "写", True),
        ("☕并不是我们为你做的饭。", "做", True),
        ("并非昨天我买的蛋糕。", "买", True),
        ("不是我们亲自寄出的。", "寄", True),
    ],
    "denial": [
        ("我没否认我买了花。", "买", False),
        ("我并不否认我喝了果汁。", "喝", False),
        ("我没有否认我买过冰茶。", "买", False),
        ("我从未否认我写了信。", "写", False),
        ("我否认我写过这封信。", "写", True),
        ("他否认他买了这个包。", "买", True),
    ],
    "second": [
        ("我买了衣服还能省钱才怪。", "买", False),
        ("我喝了茶能睡着才怪。", "喝", False),
        ("我买了咖啡会开心才怪。", "买", False),
        ("我买了书真开心才怪。", "买", False),
        ("我喝了茶睡得着才怪。", "喝", False),
        ("我买了药马上见效才怪。", "买", False),
        ("我喝了冰水肚子舒服才怪。", "喝", False),
        ("我喝了茶，能睡着才怪。", "喝", False),
    ],
    "tail": [
        ("我买了书才怪。", "买", True),
        ("我喝过冰水，才怪！", "喝", True),
        ("我买了生日蛋糕才怪。", "买", True),
        ("我买了奶茶，这话不对。", "买", True),
        ("我喝了茶才怪他。", "喝", False),
        ("我买了书，他开心才怪。", "买", False),
        ("我喝过柠檬茶才怪！", "喝", True),
        ("我买了新书才怪。", "买", True),
    ],
    "embedded": [
        ("我不是没买过橙子。", "买", False),
        ("并非我们没有买过花。", "买", False),
        ("不是我没给她买东西。", "买", False),
        ("不是只有她喝了水。", "喝", False),
        ("不是我一个人写的歌。", "写", False),
        ("我不是我妈说的那种人，我买了花。", "买", False),
        ("我从来没喝过橙汁。", "喝", True),
        ("不是我买的书，是她。", "买", True),
    ],
}
ARMS = ("base", "modifier", "bidirectional", "bounded", "short", "active", "any")
REFERENCE = probe.operators
PREP = re.compile(r"(?:[我你他她]们?|咱们)(?:给|替|为)[我你他她]们?")
CANCEL = re.compile(r"(?:没(?:有)?|不|未(?:曾)?)$")
ANOTHER = re.compile(r"[还会能得真]")


def resolve(arm, text, boundary, start, end, *, counts):
    """One intervention at the cue boundary. Preserve previously resolved operators."""
    spans = REFERENCE("bidirectional", text, boundary, start, end)
    if arm == "bidirectional" or probe.ORIGINAL(text, boundary, start, end):
        return spans
    if not spans:
        cues = list(probe.FOCUS.finditer(text, max(boundary, start - 16), start))
        if cues and PREP.fullmatch(text[cues[-1].end():start]):
            spans = [cues[-1].span()]
    if not spans:
        return []
    left, right = spans[0]
    if text[left:right] == "否认" and CANCEL.search(text[boundary:left]):
        return []
    if left >= end:
        between = text[end+1:left].rstrip(" ，,")
        if ANOTHER.search(between) or (arm == "short" and len(between) > 3):
            return []
        if arm in ("active", "any"):
            # Repeat local proposal generation to isolate costs. Only inspect
            # intervening candidates in this resolver's own bounded window.
            counts[arm] += 1
            proposals = predict_consensus_candidates([dict(speaker="user", text=text)])
            lo, hi = probe.utf16_length(text[:end + 1]), probe.utf16_length(text[:left])
            for candidate in proposals:
                _, begin, stop = candidate["span"]
                if lo <= begin < stop <= hi and (arm == "any" or "fusion:alternative" not in candidate["evidence"]):
                    return []
    return spans


def stress():
    for kind, examples in CASES.items():
        for i, (text, verb, negated) in enumerate(examples):
            start = probe.utf16_length(text[:text.index(verb)])
            yield dict(name=f"{kind}-{i}", group=kind, turns=[dict(text=text, speaker="user")],
                       predicate=[0, start, start + probe.utf16_length(verb)], negated=negated)


def compare(rows):
    counts = Counter()

    def operator(arm, *args):
        if arm in ("bounded", "short", "active", "any"):
            return resolve(arm, *args, counts=counts)
        return REFERENCE(arm, *args)

    with patch.object(probe, "operators", operator), patch.object(probe, "ARMS", ARMS):
        checksum, outputs, costs = probe.replay(rows)
    results = {}
    for arm, predictions in outputs.items():
        stats = Counter(rows=len(rows), negative=sum(x["negated"] for x in rows))
        failures = []
        for case, output, base in zip(rows, predictions, outputs["base"], strict=True):
            target = case["predicate"]
            stats["proposed"] += any(c["predicate"] == target for c in output["candidates"])
            added = {probe.digest(e) for e in output["events"] if e["memory_eligible"]}
            added -= {probe.digest(e) for e in base["events"] if e["memory_eligible"]}
            stats["new_writable"] += len(added)
            events = [e for e in output["events"] if e["predicate"] == target]
            if not events:
                failures.append([case["name"], "miss"])
                continue
            event, = events
            gold = case["negated"]
            if event["negated"] != gold:
                failures.append([case["name"], "fp" if event["negated"] else "fn"])
            stats.update(selected=1, tp=int(gold and event["negated"]), fp=int(not gold and event["negated"]),
                         negative_writable=int(gold and event["memory_eligible"]),
                         other_writable=int(not gold and event["memory_eligible"]))
            for span in event["attribution"]["evidence"]["negated"]:
                if not probe.surface(case["turns"], span):
                    raise ValueError("empty evidence")
        results[arm] = dict(stats=stats, costs=costs[arm], failures=failures, extra_proposals=counts[arm])
    return dict(inputs=checksum, results=results)


if __name__ == "__main__":
    for module, digest in (
        (probe.scope, "173e401702a37f3707a615617a33dcf3e40a8a949794822887ea14326c7486c8"),
        (probe, "8af3ff4791f6918ceaf470ab543cdee739d5701a53125505ec51113619c5d80f"),
    ):
        if probe.sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise RuntimeError("use the e6a27c8 experiment tree with this script")
    report = dict(probe=compare(list(probe.cases())), stress=compare(list(stress())),
                  rss_kib=probe.peak_rss_kib(), script=probe.sha256(Path(__file__).read_bytes()).hexdigest())
    print(json.dumps(report, sort_keys=True, indent=2))
