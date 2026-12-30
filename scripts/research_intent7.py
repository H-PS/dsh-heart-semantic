"""Read-only plan/completion ablations on train, dev and original contrasts.

Run python -B -m scripts.research_intent7.  Scores are projections of the
live candidate output.  No gold predicates enter inference or feature code.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
import resource
from statistics import median
from time import process_time_ns

from s90_integrated.schema import utf16_length
from s90_lanes.ranking import fit, probability
from scripts.audit_v3_scopes import indexed, infer
from scripts.research_frame_v3 import datasets, manifest


def fingerprint():
    root = Path(__file__).resolve().parents[1]
    files = manifest()
    for sub in ("crossturn", "joint"):
        for path in (root / "s90_lanes" / sub).glob("*.py"):
            files[str(path.relative_to(root))] = sha256(path.read_bytes()).hexdigest()
    for name in ("scripts/audit_v3_scopes.py", "scripts/research_intent7.py",
                 "baselines/s89_b/lexicon.txt", "s90_integrated/decoder.py",
                 "s90_lanes/research/decoding.py", "s90_lanes/predicate/rescore.py"):
        files[name] = sha256((root / name).read_bytes()).hexdigest()
    return sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def contrasts():
    """One annotated predicate per item. Score off-target admissions separately."""
    cases = (
        ("🎡我一会儿擦玻璃。", "擦", "possible"),
        ("🎡我刚才擦了玻璃。", "擦", "asserted"),
        ("我晚些时候缝围裙。", "缝", "possible"),
        ("我昨天缝过围裙。", "缝", "asserted"),
        ("我先削梨。", "削", "possible"),
        ("我先削了梨。", "削", "asserted"),
        ("那我替你抄谱子。", "抄", "possible"),
        ("我已经替你抄了谱子。", "抄", "asserted"),
        ("我帮你搬盆景。", "搬", "possible"),
        ("我帮你搬了盆景。", "搬", "asserted"),
        ("等会儿我取相册。", "取", "possible"),
        ("我等了三分钟。", "等", "asserted"),
        ("我还没还画册。", "还", "not_asserted"),
        ("我还了画册。", "还", "asserted"),
        ("我准备去贴窗花。", "贴", "possible"),
        ("我准备好了剪纸。", "准备", "asserted"),
        ("我经常给你捎咖啡。", "捎", "asserted"),
        ("我从小就爱画画。", "爱", "asserted"),
        ("我先排队，再买糖。", "买", "possible"),
        ("我先排了队，后来我买了糖。", "买", "asserted"),
        ("假如我替你浇花呢？", "浇", "not_asserted"),
        ("青檀说我明天帮你浇花。", "浇", "not_asserted"),
        ("我今天不替你浇花。", "浇", "not_asserted"),
        ("我给你浇过花吗？", "浇", "unknown"),
    )
    for index, (text, word, fact) in enumerate(cases):
        start = utf16_length(text[:text.rindex(word)])
        target = dict(predicate=[0, start, start + utf16_length(word)],
                      factuality=fact, memory_eligible=fact == "asserted")
        yield dict(id=f"contrast-{index}", turns=[dict(speaker="A", text=text)],
                   gold=dict(events=[target]))


CLAUSE = re.compile(r"[，,。！？!?；;：:\n]|但是|随后|后来")
FUTURE = re.compile(r"过会儿?|一会儿?|等会儿?|稍后|待会儿?|晚点|晚些时候|等下|将要|明[早晚天年]|下周")
ASPECT = re.compile(r"已经|刚才|刚刚|昨天|昨[夜晚]|上周|之前|去年|以前|曾经|经常|一直|从小|每[天周月年]")
INTENTION = re.compile(r"打算|准备|愿意|希望|计划|想要?|决定")
WEAK = re.compile(r"先|再|(?:替|帮|给)[你他她]|得|^那我")


def features(text, predicate):
    _, start, end = predicate
    raw = text.encode("utf-16-le")
    left = CLAUSE.split(raw[2 * max(0, start-48):2 * start].decode("utf-16-le", "ignore"))[-1]
    word = raw[2 * start:2 * end].decode("utf-16-le")
    right = CLAUSE.split(raw[2 * end:2 * (end+48)].decode("utf-16-le", "ignore"), 1)[0]
    modifier = any(match.start() <= len(left) < match.end() for match in
                   re.finditer(r"还没(?:有)?|" + FUTURE.pattern, left + word + right))
    return dict(first="我" in left, future=bool(FUTURE.search(left)),
                desire=bool(INTENTION.search(left)), weak=bool(WEAK.search(left)),
                prior=bool(ASPECT.search(left)), modifier=modifier,
                aspect=right.startswith(("了", "过", "完", "好")) or right.endswith("了"),
                proffer=right.startswith(("一下", "一点", "点儿", "点")),
                repeat=len(word) == 2 and word[0] == word[1])


ARMS = ("live", "linear", "guarded_linear", "no_aspect", "scope")


def predict(turns, events, arm, weights):
    if arm not in ARMS:
        raise ValueError("unsupported ablation")
    predictions = {}
    for key, event in events.items():
        fact = event["factuality"]
        if arm != "live" and fact == "asserted":
            cues = features(turns[key[0]]["text"], key)
            completed = cues["aspect"] or cues["prior"]
            weak = cues["first"] and (cues["weak"] or cues["proffer"] or cues["repeat"])
            if arm in ("linear", "guarded_linear"):
                tentative = probability(weights, cues) >= .5
                if arm == "guarded_linear":
                    tentative = tentative and not completed
            else:
                tentative = cues["future"] or cues["desire"] or (
                    weak and (arm == "no_aspect" or not completed))
            if cues["modifier"] and arm != "linear":
                fact = "unknown"
            elif tentative:
                fact = "possible"
        predictions[key] = (fact, event["memory_eligible"] and fact == "asserted")
    return predictions


def learn(training):
    start = process_time_ns()
    matrix, labels = [], []
    for row, events in training:
        truth = indexed(row["gold"]["events"])
        for key, event in events.items():
            if (event["factuality"] == "asserted" and key in truth
                    and truth[key]["factuality"] in ("possible", "asserted")):
                matrix.append(features(row["turns"][key[0]]["text"], key))
                labels.append(int(truth[key]["factuality"] == "possible"))
    positives = sum(labels)
    if not 0 < positives < len(labels):
        return None, dict(positive=positives, total=len(labels), status="NOT_RUN",
                          reason="need both classes among matched train assertions; replay caf7a8e")
    weights = fit(matrix, labels, (len(labels) - positives) / positives)
    return weights, dict(positive=positives, total=len(labels), bytes=len(json.dumps(weights).encode()),
                         cpu_ms=round((process_time_ns() - start) / 1e6, 3))


def evaluate(scenes, arm, weights):
    totals = Counter()
    cpu = []
    for row, events in scenes:
        timings = []
        for _ in range(7):
            start = process_time_ns()
            preds = predict(row["turns"], events, arm, weights)
            timings.append((process_time_ns() - start) / 1000)
        cpu.append(median(timings))
        gold = indexed(row["gold"]["events"])
        allowed = {key for key, event in gold.items() if event["memory_eligible"]}
        admitted = {key for key, (_, use) in preds.items() if use}
        totals.update(eligible_tp=len(allowed & admitted), eligible_fn=len(allowed - admitted),
                      eligible_off_target=len(admitted - gold.keys()),
                      eligible_forbidden=len((admitted & gold.keys()) - allowed),
                      forbidden_scene_leaks=len(admitted) if not allowed else 0,
                      matched=len(gold.keys() & preds.keys()), events=len(gold))
        for key, event in gold.items():
            label = event["factuality"]
            observed = preds.get(key, ("missing", False))[0]
            totals["correct"] += observed == label
            if label == "possible":
                totals["plans"] += 1
                totals["plans_correct"] += observed == label
            if label == "asserted":
                totals["asserted"] += 1
                totals["asserted_correct"] += observed == label
    cpu.sort()
    return dict(totals, cpu_us=[round(cpu[ceil(quantile * len(cpu))-1], 2) for quantile in (.5, .95, .99)])


def checks():
    """Check exact offsets, preservation of existing gates and score accounting."""
    for row in contrasts():
        text = row["turns"][0]["text"]
        key = tuple(row["gold"]["events"][0]["predicate"])
        for fact in ("not_asserted", "unknown", "possible", "asserted"):
            trial = {key: dict(factuality=fact, memory_eligible=False)}
            for arm in ARMS:
                classified, enabled = predict(row["turns"], trial, arm, {"bias": 0})[key]
                if enabled or (fact != "asserted" and classified != fact):
                    raise RuntimeError("changed protected event")
        if text.startswith("🎡") and features(text, key)["future"] != ("一会儿" in text):
            raise RuntimeError("bad surrogate boundary")
    row = next(contrasts())
    factual = dict(factuality="asserted", memory_eligible=True)
    sample = {tuple(row["gold"]["events"][0]["predicate"]): factual, (0, 3, 4): factual}
    result = evaluate([(row, sample)], "live", {})
    if (result["eligible_forbidden"], result["eligible_off_target"], result["forbidden_scene_leaks"]) != (1, 1, 2):
        raise RuntimeError("incorrect denominator")


def run():
    checks()
    initial = fingerprint()
    train, dev = datasets()
    examples = list(contrasts())
    seen = {turn["text"] for row in train + dev for turn in row["turns"]}
    if seen & {row["turns"][0]["text"] for row in examples}:
        raise ValueError("exact overlap with a contrast")

    def decode(rows):
        return [(row, infer(row["turns"], row["turns"][0]["speaker"])[0]) for row in rows]

    weights, stats = learn(decode(train))
    metrics = dict(fingerprint=initial, train=stats, calls=len(train) + len(dev) + len(examples))
    for name, rows in (("dev", dev), ("contrasts", examples)):
        scenes = decode(rows)
        metrics[name] = {arm: evaluate(scenes, arm, weights)
                         if weights is not None or arm not in ("linear", "guarded_linear")
                         else dict(status="NOT_RUN", reason=stats["reason"]) for arm in ARMS}
    if fingerprint() != initial:
        raise RuntimeError("inputs changed during the comparison")
    metrics["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return metrics


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
