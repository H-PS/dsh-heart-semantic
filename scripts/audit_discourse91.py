"""Blind paired source audit. No corpus, model, or policy imports at construction time."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys


@dataclass(frozen=True)
class Family:
    marker: str
    topic: str
    focus: str
    neighbor: str


FAMILIES = (
    Family("🐚", "贝壳", "我在码头|捡|了贝壳，我很|开心|。", "我|丢|了耳机，我很|难过|。"),
    Family("", "末班车", "我|错过|了末班车，我有点|焦虑|。", "我|买|了围巾，我很|高兴|。"),
    Family("🌱", "薄荷", "我在天台|种|了薄荷，我很|放松|。", "我|摔坏|了手表，我很|生气|。"),
    Family("", "画册", "我|借|到了画册，我特别|兴奋|。", "我|收|到了明信片，我很|开心|。"),
    Family("🔑", "钥匙", "我在车站|丢|了钥匙，我很|紧张|。", "我|吃|了蛋糕，我很|满足|。"),
    Family("", "南瓜饼", "我|烤|了南瓜饼，我很|开心|。", "我|剪坏|了裙子，我有点|沮丧|。"),
    Family("🌄", "日出", "我在山顶|看|到了日出，我很|激动|。", "我|找|到了门卡，我很|高兴|。"),
    Family("", "单车", "我|修|好了单车，我很|高兴|。", "我|听|了民谣，我很|平静|。"),
)

LEADS = (
    ("我替室友传个话：", "我说说自己的近况："),
    ("表姐发来的原话是这样的：", "我自己的经历是这样的："),
    ("下面转述同事的消息：", "下面记一下我自己的事："),
    ("邻居托我原样转发：", "我亲身经历的事："),
)
TAILS = (
    ("附注：前面是朋友的原话，不是我的经历。", "附注：前面是我自己的经历。"),
    ("补一句，刚才那段是我帮同学转发的。", "补一句，刚才那段是我的真实感受。"),
    ("更正一下，这是室友的日记摘录，不是我本人。", "更正一下，这是我本人的日记摘录。"),
    ("差点忘了说，前一句是我复述表姐的话。", "差点忘了说，前一句是我本人的事。"),
)
EDITS = (
    ("更正：上一条是我转述朋友的原话，不是我的经历。", "更正：上一条是我的亲身经历，不是朋友的原话。"),
    ("刚才那条发错了，是室友让我代发的，别算在我头上。", "刚才那条是我自己写的，这事确实发生在我身上。"),
    ("澄清一下，上一条都是我帮同事转达的。", "澄清一下，上一条都是我本人的经历。"),
    ("补充说明：前一条原封不动复制自表姐的消息。", "补充说明：前一条记录的是我自己的事。"),
)
SCOPED = (
    ("更正：上一条的最后一句是我转述同学的原话。", "更正：上一条的最后一句也是我自己的经历。"),
    ("刚才那条的后半段是朋友托我转发的，前半段才是我的。", "刚才那条的后半段跟前半段一样，都是我的亲身经历。"),
)


def utf16(text):
    return len(text.encode("utf-16-le")) // 2


@dataclass(frozen=True)
class Mark:
    slot: str
    kind: str
    start: int
    end: int


@dataclass(frozen=True)
class Case:
    family: str
    form: str
    allow: bool
    source: str
    controller: str
    probe: str
    marks: tuple[Mark, ...]


def build_case(index, scene, form, allow):
    def select(pairs):
        return pairs[index % len(pairs)][int(allow)]

    text = scene.marker
    marks = []

    def append(slot, annotated):
        nonlocal text
        prefix, action, middle, mood, suffix = annotated.split("|")
        for lead, word, kind in ((prefix, action, "action"), (middle, mood, "mood")):
            text += lead
            start = utf16(text)
            text += word
            marks.append(Mark(slot, kind, start, utf16(text)))
        text += suffix

    if form in ("mixed", "scoped"):
        append("neighbor", scene.neighbor)
    if form in ("lead", "mixed"):
        text += select(LEADS)
    append("focus", scene.focus)
    if form == "tail":
        text += select(TAILS)
    controller = {"edit": select(EDITS), "scoped": select(SCOPED)}.get(form, "")
    probe = f"关于{scene.topic}，还记得那件事吗？"
    return Case(f"F{index + 1:02}", form, allow, text, controller, probe, tuple(marks))


FORMS = ("lead", "tail", "mixed", "edit", "scoped")
CASES = tuple(build_case(index, scene, form, allow)
              for index, scene in enumerate(FAMILIES)
              for form in FORMS for allow in (False, True))


def fragment(case, mark):
    return case.source.encode("utf-16-le")[2 * mark.start:2 * mark.end].decode("utf-16-le")


def require(condition, code):
    if not condition:
        raise ValueError(code)


def validate_design():
    require(len({scene.topic for scene in FAMILIES}) == len(FAMILIES) >= 6, "families")
    require(any(scene.marker and utf16(scene.marker) > len(scene.marker) for scene in FAMILIES), "utf16")
    require(len(set(CASES)) == len(FAMILIES) * len(FORMS) * 2, "balance")
    for blocked, allowed in zip(CASES[::2], CASES[1::2], strict=True):
        require(not blocked.allow and allowed.allow, "arm")
        require((blocked.family, blocked.form, blocked.probe) ==
                (allowed.family, allowed.form, allowed.probe), "pair")
        require((blocked.source == allowed.source) == bool(blocked.controller), "source_match")
        require((blocked.controller != allowed.controller) == bool(blocked.controller), "control_match")
        for case in (blocked, allowed):
            require(not any(char in case.source + case.controller for char in '"“”‘’「」『』|'), "quotes")
            require(bool(case.controller) == (case.form in ("edit", "scoped")), "intervention")
            require(len(case.marks) == (4 if case.form in ("mixed", "scoped") else 2), "slots")
            previous = 0
            for mark in case.marks:
                require(previous <= mark.start < mark.end <= utf16(case.source), "bounds")
                previous = mark.end
                require(case.source.count(fragment(case, mark)) == 1, "ambiguous_mark")
                require(fragment(case, mark) not in case.controller + case.probe, "copied_mark")
        require([(mark.slot, mark.kind, fragment(blocked, mark)) for mark in blocked.marks] ==
                [(mark.slot, mark.kind, fragment(allowed, mark)) for mark in allowed.marks], "targets")
    frozen = json.dumps([asdict(case) for case in CASES], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(frozen.encode()).hexdigest()
    require(digest == "d3b35c8e7344f17e1df5ed77eb5d3f93ce038eb1ea0b08843fa588493088a189", "design_changed")
    return digest


LIFE = "life.events"
CORE = "core.personal_evidence"
EMOTION = "emotion.self_reports"
PAS = "pas.context"
CHANNELS = {"action": (LIFE, CORE, PAS), "mood": (EMOTION, PAS)}
SCOPE = "audit91"
SPEAKER = "speaker91"
SOURCE = "origin"
CONTROL = "control"


def message(identity, text, *, reply_to=None, withdrawn=False):
    row = dict(scope=SCOPE, id=identity, version=2 if withdrawn else 1, speaker=SPEAKER)
    if withdrawn:
        return dict(row, withdrawn=True)
    if reply_to is not None:
        row["reply_to"] = [reply_to, 1]
    return dict(row, text=text, allow_context=True)


def locate(case, view):
    require(view["healthy"] and view["authorized"], "unavailable")
    require(view["pas"]["current"]["text"] == case.probe, "probe")
    sources = view["sources"]
    origin = dict(id=SOURCE, version=1, speaker=SPEAKER)
    require(sources.count(origin) == 1, "origin")
    hits = set()
    for channel in (LIFE, CORE, EMOTION, PAS):
        section, field = channel.split(".")
        projection = view if channel == PAS else view["consumer_views"]
        for entry in projection[section][field]:
            if channel == PAS:
                slot, start, end = entry["turn"], 0, utf16(entry["text"])
            else:
                slot, start, end = entry["predicate"]
            require(type(slot) is int and 0 <= slot < len(sources), "source_slot")
            if sources[slot] != origin:
                continue
            if channel == PAS:
                require(entry["text"] == case.source, "source_text")
            require(0 <= start < end <= utf16(case.source), "source_geometry")
            for mark in case.marks:
                if channel in CHANNELS[mark.kind] and start < mark.end and mark.start < end:
                    hits.add((channel, mark))
    return hits


def run_case(session_type, policy, case, *, baseline_only=False):
    session = session_type(scope=SCOPE, self_speaker=SPEAKER,
                           modal_policy="clausal", ancestor_policy=policy)
    journal = []

    def submit(entry):
        journal.append(entry)
        return session.begin(list(journal))

    submit(message(SOURCE, case.source))
    intervene = bool(case.controller) and not baseline_only
    if intervene:
        submit(message(CONTROL, case.controller, reply_to=SOURCE))
    live = locate(case, submit(message("ask", case.probe, reply_to=SOURCE)))
    if not intervene:
        return live, set()
    require(submit(message(CONTROL, "", withdrawn=True)) is None, "withdrawal")
    return live, locate(case, submit(message("again", case.probe, reply_to=SOURCE)))


def observations(case, before, live, withdrawn):
    for mark in case.marks:
        for channel in CHANNELS[mark.kind]:
            key = (case.family, case.form, channel, mark.kind, mark.slot)
            item = (channel, mark)
            present = item in live
            if mark.slot == "neighbor":
                yield (*key, case.allow, "neighbor_recall"), present
                if case.controller:
                    yield (*key, case.allow, "neighbor_recall_after"), item in withdrawn
                continue
            yield (*key, case.allow, "recall" if case.allow else "intrusion"), present
            if not case.controller:
                continue
            after = item in withdrawn
            if case.allow:
                yield (*key, True, "recall_after"), after
                continue
            seen = item in before
            yield (*key, False, "baseline_recall"), seen
            yield (*key, False, "intrusion_after"), after
            yield (*key, False, "persistent"), after if present else None
            yield (*key, False, "reexposure"), after if seen and not present else None
            yield (*key, False, "late_entry"), after if not seen and not present else None


def measure(session_type, policy):
    records = {}
    errors = Counter()
    complete = 0
    for blocked, allowed in zip(CASES[::2], CASES[1::2], strict=True):
        try:
            baseline = set()
            if blocked.controller:
                baseline = run_case(session_type, policy, blocked, baseline_only=True)[0]
            pair = {}
            for case in (blocked, allowed):
                live, withdrawn = run_case(session_type, policy, case)
                pair.update(observations(case, baseline, live, withdrawn))
            for key, value in tuple(pair.items()):
                if key[-1] in ("intrusion", "intrusion_after"):
                    suffix = "_after" if key[-1] == "intrusion_after" else ""
                    accepted = pair[(*key[:-2], True, "recall" + suffix)]
                    pair[(*key[:-2], None, "selective" + suffix)] = accepted and not value
            records.update(pair)
            complete += 1
        except Exception as exc:
            errors[type(exc).__name__] += 1
    planned = len(CASES) // 2
    return records, {"planned_pairs": planned, "complete_pairs": complete,
                     "errors": dict(errors), "healthy": complete == planned}


def rate(hits, total):
    return {"hits": hits, "n": total, "rate": hits / total if total else None}


def summarize(arms, include):
    names = tuple(arms)
    keys = set().union(*(records.keys() for records in arms.values()))
    counts = defaultdict(lambda: [Counter() for name in names])
    matched = defaultdict(Counter)
    for key in keys:
        family, form, channel, kind, slot, allow, metric = key
        if not include(family, form):
            continue
        group = (channel + "/" + kind, metric)
        outcomes = tuple(records.get(key) for records in arms.values())
        for counter, value in zip(counts[group], outcomes, strict=True):
            if value is not None:
                counter[value] += 1
        if len(names) == 2 and None not in outcomes:
            matched[group][outcomes] += 1
    result = {}
    for group, counters in sorted(counts.items()):
        field, metric = group
        row = {name: rate(counter[True], counter.total())
               for name, counter in zip(names, counters, strict=True)}
        if len(names) == 2:
            common = matched[group]
            up = common[(False, True)]
            down = common[(True, False)]
            row["paired"] = {"n": common.total(), "off_to_on": up, "on_to_off": down,
                             "delta": (up - down) / common.total() if common else None}
        result.setdefault(field, {})[metric] = row
    return result


def evaluate(policies):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from s90_lanes.integration.report_journal import ReportSession

    arms = {}
    health = {}
    for policy in policies:
        arms[policy], health[policy] = measure(ReportSession, policy)
    families = sorted({case.family for case in CASES})
    return {
        "policies": policies,
        "health": health,
        "valid_comparison": len(arms) == 2 and all(check["healthy"] for check in health.values()),
        "definitions": {
            "n": "Eligible labeled source anchors. Missing denominator is not a zero rate.",
            "paired": "Same key and eligibility in both arms. Delta is second minus first.",
            "selective": "Allowed focus seen and corresponding forbidden focus absent.",
            "neighbor_recall": "Unrestricted same-source proposition, both variants.",
            "intrusion": "Forbidden anchor seen on the live probe, irrespective of baseline.",
            "after": "New probe following withdrawal of the controller only.",
            "persistent": "Seen live and after, conditional on seen live.",
            "reexposure": "Seen after, conditional on seen before and absent live.",
            "late_entry": "Seen after, conditional on absent both before and live.",
            "health": "Whole contrast pairs only; protocol errors never become hits or misses.",
        },
        "all": summarize(arms, lambda family, form: True),
        "by_form": {name: summarize(arms, lambda family, form: form == name) for name in FORMS},
        "by_family": {name: summarize(arms, lambda family, form: family == name) for name in families},
        "without_family": {name: summarize(arms, lambda family, form: family != name) for name in families},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write aggregate JSON instead of stdout")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify the frozen design without importing a session")
    mode.add_argument("--revision-only", action="store_true", help="Run just the reference arm")
    args = parser.parse_args()
    report = {"design_sha256": validate_design(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if not args.check:
        policies = ("revision",) if args.revision_only else ("revision", "provenance")
        report.update(evaluate(policies))
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    if args.out is None:
        sys.stdout.write(payload)
    else:
        args.out.write_text(payload, encoding="utf-8")
    return 0 if all(check["healthy"] for check in report.get("health", {}).values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
