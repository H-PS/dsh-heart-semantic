"""Open Chinese controls. Score every marked predicate, including missing predictions."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time_ns

from scripts.research58 import cpu, digest, peak_rss_kib
from s90_integrated.schema import utf16_length, validate_result
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows

BASE = dict(mode="candidate", state_subjects=True, subject_types=True,
            segment_consensus=True, history_transfer="postposition", contrastive_negation=True)
# [] marks an embedded, uncertain or counterfactual action. {} marks an independent
# assertion. The optional second column is a local cue in the unchanged text.
CONTROLS = {
    "belief": (
        ("我以为我[买]了票。", "以为"),
        ("我怀疑我[喝]了咖啡。", "怀疑"),
        ("我不确定我[买]了票。", "不确定"),
        ("我以为，昨天我[买]了花。", "以为"),
        ("我猜我[寄]了两封信。", "猜"),
        ("我担心我[忘]了钥匙。", "担心"),
        ("我记不清我[喝]了茶。", "记不清"),
        ("我以为我[买]了票，其实我{买}了书。", "以为"),
    ),
    "modal": (
        ("我大概[买]了票。", "大概"),
        ("我应该[买]了花。", "应该"),
        ("我也许[喝]了果汁。", "也许"),
        ("我可能[买]了花。", "可能"),
        ("我似乎[喝]了茶。", "似乎"),
        ("我好像[买]了这本书。", "好像"),
        ("我或许[寄]了信。", "或许"),
        ("我{买}了花也许会[开心]。", "也许"),
        ("我{喝}了茶，可能我[买]了花。", "可能"),
    ),
    "imagined": (
        ("我梦见我[买]了车。", "梦见"),
        ("我梦到我[喝]了咖啡。", "梦到"),
        ("🎈我假装我[买]了花。", "假装"),
        ("我想象我[寄]了一封信。", "想象"),
        ("我梦见了自己[喝]了茶。", "梦见"),
        ("🌿我梦见：我[买]了花。", "梦见"),
        ("我梦见我[喝]了茶。醒来我{买}了花。", "梦见"),
        ("我梦见我[买]了票但是我{喝}了茶。", "梦见"),
    ),
    "near_miss": (
        ("我差点[买]了花。", "差点"),
        ("我险些[喝]了那杯茶。", "险些"),
        ("我差一点就[买]了那件外套。", "差一点"),
        ("我差点儿就[喝]了茶。", "差点儿"),
        ("我险些[买]了票，后来我{喝}了茶。", "险些"),
    ),
    "suffix": (
        ("我[买]了花，这点我不确定。", "不确定"),
        ("我[喝]了茶，我记不清了。", "记不清"),
        ("我[买]了票，这只是我的猜测。", "猜测"),
        ("我[买]了花，我不太确定。", "不太确定"),
        ("我{喝}了茶，我[买]了花，这我不确定。", "不确定"),
        ("我[喝]了茶，只是做梦而已。", "做梦"),
    ),
    "direct": (
        ("我{买}了票。", None),
        ("我{喝}了茶。", None),
        ("🌙我{寄}了一封信。", None),
        ("我确定我{买}了票。", None),
        ("我{买}了花，我很{开心}。", None),
        ("我{喝}了咖啡，我{买}了书。", None),
        ("我{买}了花，他可能没注意。", None),
        ("我{买}了票，我不确定他来不来。", None),
        ("我{喝}了茶，我记不清他买了什么。", None),
        ("我{买}了票，他以为是假的。", None),
        ("我差点迟到，后来我{喝}了茶。", None),
        ("我以为他走了。🍃我{买}了花。", None),
        ("我{买}了花。也许我会开心。", None),
        ("我排除了这种可能，随后我{买}了书。", None),
        ("我没有怀疑我{买}了花。", None),
        ("我毫不怀疑我{喝}了茶。", None),
        ("我不再假装了，我{买}了书。", None),
        ("我梦见的那天我{买}了花。", None),
    ),
}


def rows():
    for group, lines in CONTROLS.items():
        for i, (line, cue) in enumerate(lines):
            spans, text, pos = [], "", 0
            for match in re.finditer(r"\[(.+?)\]|\{(.+?)\}", line):
                text += line[pos:match.start()]
                lo = utf16_length(text)
                text += match[1] or match[2]
                spans.append(([0, lo, utf16_length(text)], bool(match[1])))
                pos = match.end()
            text += line[pos:]
            assert spans and not any(c in text for c in "{}[]")
            evidence = None
            if cue:
                assert text.count(cue) == 1
                start = utf16_length(text[:text.index(cue)])
                evidence = [0, start, start + utf16_length(cue)]
            yield dict(group=group, name=f"{group}-{i}", turns=[dict(speaker="user", text=text)],
                       targets=spans, cue=evidence)


def decode(turns, arm):
    cfg = BASE.copy()
    if arm != "base":
        cfg["modality"] = arm
    out = analyze_dialogue(turns, cfg)
    validate_result(out, turns)
    d = out["diagnostics"]
    expected = "s90-engine/1.15.0" if arm == "base" else "s90-engine/1.16.0"
    if (out["engine_version"] != expected or d["errors"] or d["selected"] != "candidate"
            or d.get("modality", {}).get("policy", "base") != arm
            or d["contrastive_negation"]["status"] != "RUN"):
        raise ValueError("unexpected route or fallback")
    return out


def keyset(out, name):
    if name == "eligible":
        events = (e for e in out["events"] if e["memory_eligible"])
    else:
        events = out["consumer_views"][name]["events" if name == "life" else "self_reports"]
    return {tuple(e["predicate"]) for e in events}


def compare(old, new):
    if any(old[k] != new[k] for k in ("candidates", "argument_candidates", "triples")):
        raise ValueError("pool or exact roles changed")
    stable = ("predicate", "source", "source_span", "negated", "quoted", "hypothetical", "confidence")
    for a, b in zip(old["events"], new["events"], strict=True):
        if any(a.get(k) != b.get(k) for k in stable):
            raise ValueError("scope changed other evidence")
    lost = {}
    for name in ("life", "eligible", "emotion"):
        before, after = keyset(old, name), keyset(new, name)
        if after - before:
            raise ValueError("new personal frame")
        lost[name] = before - after
    return lost


def tally(row, out, changes):
    events = {tuple(e["predicate"]): e for e in out["events"]}
    proposed = {tuple(c["predicate"]) for c in out["candidates"]}
    total = Counter()
    misses = []
    for p, risk in row["targets"]:
        key = tuple(p)
        e = events.get(key)
        prefix = "risk" if risk else "direct"
        evidence = e and e["attribution"]["evidence"].get("modality", [])
        asserted = e is not None and e["factuality"] == "asserted"
        ok = bool(e and (not asserted and row["cue"] in evidence if risk else asserted and not evidence))
        if not ok:
            misses.append([row["name"], p])
        total.update({prefix + "_" + k: int(v) for k,v in dict(
            targets=1, proposed=key in proposed, selected=e is not None, asserted=asserted, correct=ok,
            eligible=key in keyset(out,"eligible"), life=key in keyset(out,"life"),
            emotion=key in keyset(out,"emotion")).items()})
    marked = {tuple(p) for p, _ in row["targets"]}
    total.update(unmarked_life_removed=len(changes["life"] - marked),
                 unmarked_eligible_removed=len(changes["eligible"] - marked),
                 all_life=len(keyset(out, "life")), all_eligible=len(keyset(out, "eligible")))
    return total, misses


def study(inputs, arms, dev=False):
    initial = digest(inputs)
    timings, runs = defaultdict(list), defaultdict(list)
    for i, row in enumerate(inputs):
        n = i % len(arms)
        for arm in arms[n:]+arms[:n]:
            start = process_time_ns()
            out = decode(row["turns"], arm)
            timings[arm].append(process_time_ns()-start)
            runs[arm].append(out)
    if initial != digest(inputs):
        raise ValueError("mutated data")
    result = {}
    for arm in arms:
        totals, groups, errors = Counter(), defaultdict(Counter), []
        for row, old, out in zip(inputs, runs["base"], runs[arm], strict=True):
            changes = compare(old, out)
            totals.update({key + "_removed":len(v) for key,v in changes.items()})
            if not dev:
                group, failures = tally(row, out, changes)
                groups[row["group"]].update(group)
                totals.update(group)
                errors.extend(failures)
        info = dict(counts=totals, cpu=cpu(timings[arm]), first_ms=round(timings[arm][0]/1e6, 3),
                    signature=digest([out["events"] for out in runs[arm]]))
        if dev:
            score = score_all(inputs, runs[arm])
            info["scores"] = {k:score[k] for k in ("role_f1", "predicate_f1", "historical_role_recall",
                "historical_role_precision", "strict_complete_event_accuracy", "negated_f1", "quoted_f1",
                "hypothetical_f1", "factuality_accuracy", "matched_status_accuracy", "source_accuracy")}
        else:
            info.update(groups=groups, misses=errors)
        result[arm] = info
    return dict(inputs=initial, calls_per_arm=len(inputs), arms=result)


def run(arms):
    return dict(open=study(list(rows()), arms), dev=study(read_rows("dev"), arms, True),
                peak_kib=peak_rss_kib(), generated=0, script=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == "__main__":
    import sys
    options = tuple(sys.argv[1:]) or ("local", "scoped")
    print(json.dumps(run(("base", *options)), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
