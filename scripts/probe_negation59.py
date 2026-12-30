"""Dev-only comparison of local negative operators. Run in a private process.

All arms use the public candidate entry. Replace only the internal cue resolver
for one synchronous call at a time. No corrections to predictions after decode.
"""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
from time import process_time_ns
from unittest.mock import patch

from s90_integrated.schema import utf16_length, validate_result
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows, surface
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint import scope
from scripts.research_frame_v3 import check_route, peak_rss_kib


BASE = dict(mode="candidate", segment_consensus=True, state_subjects=True,
            subject_types=True, history_transfer="postposition")
ARMS = ("base", "window", "subject", "modifier", "bidirectional")
ORIGINAL = scope._negations
FOCUS = re.compile(r"并不是|并非|不是|否认")
SUBJECT = re.compile(r"(?:[我你他她]们?|咱们)")
# Focus the negative on a subject, optionally followed by a time or
# prepositional phrase. Neither 普通否定 nor a subject alone is sufficient.
BRIDGE = re.compile(r"(?:[我你他她]们?|咱们)(?:亲自|自己|刚刚?|昨天|今天|昨晚|刚才)?"
                    r"(?:[在给替为从把][\u3400-\u9fff]{1,6})?")
BLOCK = re.compile(r"不|没|未|而|又|再|就|才|却|然后|[他她我你]|[了过的]")
BACK = re.compile(r"[了过][\u3400-\u9fff]{0,8}?[，,]?\s*(?P<cue>才怪|这话不对|这事是假的)(?=$|[。！!；;])")


def operators(arm, text, boundary, start, end):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    original = ORIGINAL(text, boundary, start, end)
    # Existing polarity and cancellation take precedence. Never add an
    # operator to turn an old rejection into a new writable assertion.
    if original or arm == "base":
        return original
    focus = list(FOCUS.finditer(text, max(boundary, start - 16), start))
    if focus:
        cue = focus[-1]
        gap = text[cue.end():start]
        if arm == "window" or SUBJECT.fullmatch(gap):
            return [cue.span()]
        if arm != "subject" and BRIDGE.fullmatch(gap) and not BLOCK.search(gap[1:]):
            return [cue.span()]
    if arm == "bidirectional":
        tail = BACK.match(text, end)
        if tail and not BLOCK.search(text[end + 1:tail.start("cue")]):
            return [tail.span("cue")]
    return original


def cases():
    """Per target, mark the proposition, not the actual occurrence of a related event."""
    templates = {
        "focus": (
            ("不是我{v}的{n}。", True),
            ("又不是我{v}了{n}。", True),
            ("并非我{v}的{n}。", True),
            ("并不是我{v}的{n}，是他。", True),
            ("🧩我否认我{v}过{n}。", True),
        ),
        "distance": (
            ("不是我昨天{v}的{n}。", True),
            ("并非我亲自{v}的{n}。", True),
            ("并不是我在车站{v}的{n}。", True),
            ("不是我替他{v}的{n}。", True),
        ),
        "reversal": (
            ("我{v}了{n}才怪。", True),
            ("我{v}过{n}，才怪！", True),
            ("我{v}了{n}，这话不对。", True),
            ("我{v}了{n}，这事是假的。", True),
        ),
        "nested": (
            ("不是我没{v}过{n}。", False),
            ("并非我没有{v}过{n}。", False),
            ("我并非没有{v}过{n}。", False),
            ("我并没有{v}过{n}。", True),
            ("他讲完了，我还是没{v}{n}。", True),
        ),
        "pseudo": (
            ("并非只有我{v}了{n}。", False),
            ("不是只有我一个人{v}过{n}。", False),
            ("不是第一次了，我{v}过{n}。", False),
            ("并非我一个人{v}了{n}。", False),
            ("不是我不爱吃饭，我已经{v}了{n}。", False),
            ("不是他而是我{v}了{n}。", False),
            ("我{v}了{n}才怪他迟到。", False),
            ("我{v}了{n}，他高兴才怪。", False),
            ("我{v}了{n}还睡得着才怪。", False),
        ),
        "opaque": (
            ("我没专门跑去{v}{n}。", True),
            ("我何曾{v}过{n}。", True),
            ("这份{n}可不是当时的我{v}的。", True),
        ),
    }
    for group, patterns in templates.items():
        for i, (pattern, negative) in enumerate(patterns):
            for verb, noun in [("买", "咖啡"), ("喝", "果汁")]:
                text = pattern.format(v=verb, n=noun)
                start = utf16_length(text[:text.index(verb)])
                yield dict(group=group, name=f"{group}-{i}-{verb}", negated=negative,
                           turns=[dict(text=text, speaker="user")], predicate=[0, start, start+1])


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def decode(turns, arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    fn = ORIGINAL if arm == "base" else partial(operators, arm)
    with patch.object(scope, "_negations", fn):
        start = process_time_ns()
        out = analyze_dialogue(turns, BASE.copy())
        elapsed = process_time_ns() - start
    check_route(out)
    diag = out["diagnostics"]
    if (out["engine_version"] != "s90-engine/1.14.0"
            or diag["history_transfer"]["policy"] != BASE["history_transfer"]
            or any(diag[k]["status"] != "RUN" for k in ("state_subjects", "subject_types",
                                                       "history_transfer", "segment_consensus"))):
        raise ValueError("unexpected route")
    validate_result(out, turns)
    return out, elapsed


def replay(rows):
    fingerprint = digest(rows)
    by_arm = {arm: [] for arm in ARMS}
    times = defaultdict(list)
    for i, row in enumerate(rows):
        offset = i % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            result, elapsed = decode(row["turns"], arm)
            by_arm[arm].append(result)
            times[arm].append(elapsed)
    if fingerprint != digest(rows):
        raise ValueError("mutated inputs")
    costs = {arm: dict(calls=len(ts), per_s=round(len(ts)*1e9/sum(ts), 2),
                       ms=[round(sorted(ts)[ceil(len(ts)*q)-1]/1e6, 3) for q in (.5, .95, .99)])
             for arm, ts in times.items()}
    return fingerprint, by_arm, costs


def inspect(rows, outputs, baseline):
    groups = defaultdict(Counter)
    observations = {}
    for row, out, previous in zip(rows, outputs, baseline, strict=True):
        target = row["predicate"]
        matches = [e for e in out["events"] if e["predicate"] == target]
        if len(matches) > 1:
            raise ValueError("duplicate target")
        gold = row["negated"]
        expected = "not_asserted" if gold else "asserted"
        counts = groups[row["group"]]
        counts.update(rows=1, negatives=int(gold),
                      offered=int(any(p["predicate"] == target for p in out["candidates"])))
        before = {digest(e) for e in previous["events"] if e["memory_eligible"]}
        now = {digest(e) for e in out["events"] if e["memory_eligible"]}
        counts.update(added_writable=len(now - before), lost_writable=len(before - now))
        observations[row["name"]] = None
        if not matches:
            continue
        event = matches[0]
        cues = event["attribution"]["evidence"]["negated"]
        observations[row["name"]] = [event["negated"], event["factuality"], event["memory_eligible"],
                                     cues, [surface(row["turns"], s) for s in cues]]
        counts.update(selected=1, true_positive=int(event["negated"] and gold),
                      false_positive=int(event["negated"] and not gold),
                      correct=int(event["negated"] is gold and event["factuality"] == expected),
                      negative_asserted=int(gold and event["factuality"] == "asserted"),
                      negative_writable=int(gold and event["memory_eligible"]),
                      affirmative_writable=int(not gold and event["memory_eligible"]))
    total = Counter()
    for counts in groups.values():
        total.update(counts)
    return dict(total=total, groups=groups, observations=observations)


def experiment():
    rows = list(cases())
    fingerprint, results, costs = replay(rows)
    controls = {arm: inspect(rows, out, results["base"]) for arm, out in results.items()}
    dev = read_rows("dev")
    dev_digest, full, dev_costs = replay(dev)
    metrics = {}
    for arm, outputs in full.items():
        scored = score_all(dev, outputs)
        metrics[arm] = {k: scored[k] for k in (
            "predicate_candidate_recall", "argument_oracle_coverage", "role_f1", "historical_role_recall",
            "historical_role_precision", "negated_hit", "negated_gold", "negated_predicted", "negated_f1",
            "factuality_accuracy", "strict_complete_event_accuracy", "source_accuracy")}
        metrics[arm]["changed"] = sum(out["events"] != old["events"]
                                      for out, old in zip(outputs, full["base"], strict=True))
        metrics[arm]["events"] = digest([out["events"] for out in outputs])
    return dict(engine="s90-engine/1.14.0", config=BASE, probe=fingerprint, dev=dev_digest,
                script=sha256(Path(__file__).read_bytes()).hexdigest(), controls=controls, cpu=costs,
                dev_scores=metrics, dev_cpu=dev_costs, peak_kib=peak_rss_kib(), generated=0)


if __name__ == "__main__":
    print(json.dumps(experiment(), ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))
