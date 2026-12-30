"""Read-only dev and synthetic scope audit: python3 -B -m scripts.audit_v3_scopes."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

VIEWS = ("core", "life", "emotion", "attention")
FLAGS = {"N": "negated", "Q": "quoted", "H": "hypothetical"}
REVISION = {"cancel": "cancelled", "correction": "retracted"}
FACT = {"self": "asserted", "other": "asserted", "history": "asserted",
        "blocked": "not_asserted", "cancel": "not_asserted", "correction": "not_asserted",
        "question": "unknown", "plan": "possible"}
PROBE_SHA256 = "50179e5292a1f9ba648e81e897664f1ed6f06ea90e658338675103f77cf2b0cc"
DEV_SHA256 = "13f85a5a5b62655dd0d240a0d3023ab8c291a2b1f6a2bd04670875bec2bb74a2"
CONTRAST_SHA256 = "4d51f19f54ffc59dd351fa607af8599e68603532491d9779dac18a5a6f3b0867"


@dataclass(frozen=True)
class Target:
    turn: int
    word: str
    kind: str = "self"
    subject: str = "我"
    flags: str = ""
    reporter: str = ""
    nth: int = 1
    person_nth: int = 1
    revision_turn: int | None = None
    theme: tuple[int, str] | None = None
    feeling: bool = False


@dataclass(frozen=True)
class Probe:
    name: str
    turns: tuple[tuple[str, str], ...]
    targets: tuple[Target, ...]
    # All events in these turns are excluded from personal memory, including
    # spurious predicates which have no overlap with the labelled predicate.
    exclude: tuple[int, ...] = ()
    empty: tuple[int, ...] = ()

    def inputs(self):
        return [dict(speaker=s, text=x) for s, x in self.turns]


def user(text):
    return "user", text


def assistant(text):
    return "assistant", text


def long_probe(n, action):
    # Same opening and closing structure at both distances. No generated answers,
    # gold predicates or warm state are ever supplied to the engine.
    opening = (
        user("🧭我借了铜罗盘。"), assistant("嗯。"), user("我订了青梅糕。"),
        assistant("还有呢？"), user("我买了红茶。"), user("更正，上一句说错了。我买了绿茶。"),
        assistant("今天的路况呢？"), user("我没有坐地铁。"),
        user("池墨说：“我骑了单车。”"), user("如果我带了雨衣，就不用躲雨了。"),
        assistant("我拍了花坛。"), user("嗯。"),
    )
    middle = (
        assistant("说说展览吧。"), user("我看了皮影戏。"),
        assistant("哪个厅？"), user("西边那个。"),
        assistant("好。"), user("我画了帆船。"),
        assistant("河面有风吗？"), user("嗯。"),
        assistant("音乐呢？"), user("阿遥说：“我听了笛子独奏。”"),
        assistant("你呢？"), user("我没听清。"),
        assistant("午餐呢？"), user("我吃了馄饨。"),
        assistant("加醋了吗？"), user("没有。"),
        assistant("聊聊园艺吧。"), user("我种了晚香玉。"),
        assistant("种在露台吗？"), user("对。"),
        assistant("附近有鸟吗？"), user("我看见了白鹭。"),
        assistant("还有吗？"), user("如果我遇到朱鹮就太幸运了。"),
        assistant("晚上的活动呢？"), user("我参加了读书会。"),
        assistant("什么主题？"), user("南方的民俗。"),
        assistant("有趣。"), user("我记了两页笔记。"),
    )
    end = (
        assistant("说回点心。"), user("我收到了发票。"), assistant("那份青梅糕呢？"),
        {"keep": user("那份青梅糕订单，我没取消。"),
         "cancel": user("那份青梅糕订单，我取消了。"),
         "other": assistant("那份青梅糕订单，我取消了。")}[action],
        assistant("明白了。"), user("嗯。"), assistant("你最开始借的那件仪器呢？"),
        user("我昨天还了。"),
    )
    turns = opening + (middle if n == 50 else ()) + end
    assert len(turns) == n
    order = (Target(2, "订", "cancel", revision_turn=n-5)
             if action == "cancel" else Target(2, "订"))
    targets = (
        Target(0, "借", theme=(0, "铜罗盘")), order,
        Target(4, "买", "correction", revision_turn=5),
        Target(5, "买", theme=(5, "绿茶")), Target(7, "坐", "blocked", flags="N"),
        Target(8, "骑", "blocked", flags="Q", reporter="池墨"),
        Target(9, "带", "blocked", flags="H"), Target(10, "拍", "other"),
        Target(n-7, "收到"), Target(n-1, "还", "history", theme=(0, "铜罗盘")),
    )
    return Probe(f"long/{n}-{action}", turns, targets, (4, 7, 8, 9), (11, n-3))


def probes():
    t = Target
    rows = []

    def single(name, text, *targets, speaker="user", exclude=False):
        rows.append(Probe(name, ((speaker, text),), targets, (0,) if exclude else ()))

    for name, person in (("self", "我"), ("second", "你"), ("third", "她"),
                         ("kin", "我姐姐"), ("name", "云岫")):
        single("person/" + name, person + "修了台灯。",
               t(0, "修", "self" if person == "我" else "other", person), exclude=person != "我")
    single("person/speaker", "我修了台灯。", t(0, "修", "other"), speaker="assistant")
    for name, person in (("self", "我"), ("other", "他")):
        single("emotion/" + name, person + "担心航班延误。",
               t(0, "担心", name, person, feeling=True), exclude=name == "other")
    single("emotion/quoted", "舟舟说：“我担心航班延误。”",
           t(0, "担心", "blocked", flags="Q", reporter="舟舟", feeling=True), exclude=True)
    for name, text, flags in (
        ("actual", "我寄了围巾。", ""), ("negative", "我没寄围巾。", "N"),
        ("double", "我不是没寄围巾。", ""), ("condition", "如果我寄了围巾，就告诉你。", "H"),
        ("quote", "南枝说：“我寄了围巾。”", "Q"),
        ("report", "南枝说我寄了围巾。", "Q"),
        ("inside", "南枝说：“如果我没寄围巾，你会知道的。”", "NQH"),
    ):
        single("scope/" + name, text, t(0, "寄", "blocked" if flags else "self",
                                      flags=flags, reporter="南枝" if "Q" in flags else ""),
               exclude=bool(flags))
    single("scope/question", "我寄了围巾吗？", t(0, "寄", "question"), exclude=True)
    single("scope/plan", "我打算寄围巾。", t(0, "寄", "plan"))
    for name, first, second, a, b in (
        ("before", "我没洗杯子", "我洗了碟子", "N", ""),
        ("after", "我洗了杯子", "我没洗碟子", "", "N"),
        ("quote", "星葵说：“我洗了杯子。”", "我洗了碟子", "Q", ""),
        ("if", "要是我洗了杯子就好了", "我洗了碟子", "H", ""),
    ):
        single("boundary/" + name, "🫧" + first + "；" + second + "。",
               t(0, "洗", "blocked" if a else "self", flags=a, reporter="星葵" if a == "Q" else ""),
               t(0, "洗", "blocked" if b else "self", flags=b, nth=2, person_nth=2))
    single("boundary/mixed", "我收了包裹，她收了信。",
           t(0, "收"), t(0, "收", "other", "她", nth=2))
    single("boundary/consequent", "如果我去了集市，我就买花。", t(0, "去", "blocked", flags="H"),
           t(0, "买", "blocked", flags="H", person_nth=2), exclude=True)
    single("boundary/nested", "小满说：“阿陶说‘我没有借钱’。”",
           t(0, "借", "blocked", flags="NQ", reporter="阿陶"), exclude=True)
    rows.append(Probe("silence/empty", (user("嗯。"), assistant("……"), user("🧶")), (), (), (0, 1, 2)))
    for name, reply in (
        ("plain", user("我取消了。")), ("speaker", assistant("我取消了。")),
        ("third", user("他取消了。")), ("denied", user("我没取消。")),
        ("quoted", user("阿芜说：“我取消了。”")), ("if", user("如果我取消了，会扣钱吗？")),
        ("asked", user("我取消了吗？")),
    ):
        anchor = t(0, "预订", "cancel", revision_turn=1) if name == "plain" else t(0, "预订")
        rows.append(Probe("cancel/" + name, (user("我预订了木屋。"), reply), (anchor,),
                          (1,) if name in {"third", "denied", "quoted", "if", "asked"} else ()))
    rows.append(Probe("cancel/select", (user("我预订了木屋。"), user("我订了船票。"),
                                        user("只取消木屋，船票留着。")),
                      (t(0, "预订", "cancel", revision_turn=2), t(1, "订"))))
    for name, reply in (("self", user("更正，我买了蓝伞。")), ("speaker", assistant("更正，我买了蓝伞。")),
                        ("quoted", user("沐雨说：“更正，我买了蓝伞。”"))):
        anchor = t(0, "买", "correction", revision_turn=1) if name == "self" else t(0, "买")
        new = t(1, "买", name if name == "self" else "other", theme=(1, "蓝伞"))
        if name == "quoted":
            new = t(1, "买", "blocked", flags="Q", reporter="沐雨")
        rows.append(Probe("correct/" + name, (user("我买了白伞。"), reply), (anchor, new),
                          (1,) if name == "quoted" else ()))
    for name, opener in (("self", user("我借了铜罗盘。")), ("speaker", assistant("我借了铜罗盘。"))):
        rows.append(Probe("bind/" + name, (opener, user("我还了铜罗盘。")),
                          (t(0, "借", "self" if name == "self" else "other"),
                           t(1, "还", theme=(1, "铜罗盘")))))
    for name, reply in (("self", user("更正，我买了蓝伞。")), ("speaker", assistant("更正，我买了蓝伞。"))):
        rows.append(Probe("recall/" + name, (user("我买了白伞。"), reply,
                                            assistant("你买的那把伞呢？"), user("我送人了。")),
                          (t(0, "买", "correction", revision_turn=1) if name == "self" else t(0, "买"),
                           t(1, "买", "self" if name == "self" else "other"),
                           t(3, "送", "history", theme=(1, "蓝伞") if name == "self" else (0, "白伞")))))
    rows.extend(long_probe(n, action) for n in (20, 50) for action in ("keep", "cancel", "other"))
    return tuple(rows)


def contrasts():
    """Separate pre-labelled minimal pairs. Preserve the original probe manifest."""
    t = Target
    rows = []
    for action, obj in (("寄", "明信片"), ("买", "车票")):
        for name, prefix, suffix, kind in (
            ("future", "我等会儿", "", "plan"), ("past", "我刚才", "了", "self"),
            ("offer", "那我替你", "", "plan"), ("done", "我已经替你", "了", "self"),
        ):
            rows.append(Probe(f"aspect/{action}-{name}", (user(f"{prefix}{action}{suffix}{obj}。"),),
                              (t(0, action, kind),), (0,) if kind == "plan" else ()))
    for name, person in (("self", "我"), ("kin", "我同学"), ("possessive", "我的邻居"),
                         ("other", "她")):
        own = person == "我"
        rows.append(Probe(f"agent/{name}", (user(f"🛶{person}借了画册。"),),
                          (t(0, "借", "self" if own else "other", person),), () if own else (0,)))
    for name, a, b in (("user-user", user, user), ("peer-peer", assistant, assistant),
                       ("peer-user", assistant, user), ("user-peer", user, assistant)):
        rows.append(Probe(f"owner/{name}", (a("我借了画册。"), b("我买了画册。")),
                          (t(0, "借", "self" if a is user else "other"),
                           t(1, "买", "self" if b is user else "other"))))
    for name, reply, valid in (
        ("self", user("我取消了。"), True), ("peer", assistant("我取消了。"), False),
        ("third", user("她取消了。"), False), ("relative", user("我朋友取消了。"), False),
        ("reported", user("阿泉说她取消了。"), False), ("not_yet", user("我还没取消。"), False),
    ):
        anchor = t(0, "订", "cancel", revision_turn=1) if valid else t(0, "订")
        rows.append(Probe(f"withdraw/{name}", (user("我订了客房。"), reply), (anchor,),
                          () if valid else (1,)))
    for name, target, keep in (("first", "客房", "车票"), ("last", "车票", "客房")):
        cancel = 0 if name == "first" else 1
        rows.append(Probe(f"select/{name}", (user("我订了客房。"), user("我订了车票。"),
                                             user(f"我取消了{target}，{keep}还留着。")),
                          tuple(t(i, "订", "cancel", revision_turn=2) if i == cancel
                                else t(i, "订") for i in range(2))))
    return tuple(rows)


def span(probe, turn, word, nth=1):
    if not 0 <= turn < len(probe.turns) or not word or nth < 1:
        raise ValueError("invalid span locator")
    text = probe.turns[turn][1]
    end = 0
    for _ in range(nth):
        start = text.index(word, end)
        end = start + len(word)
    return turn, len(text[:start].encode("utf-16-le")) // 2, len(text[:end].encode("utf-16-le")) // 2


def digest(rows):
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode()).hexdigest()


def freeze(rows):
    if len({r.name for r in rows}) != len(rows):
        raise ValueError("duplicate probe")
    for p in rows:
        if any(not 0 <= turn < len(p.turns) for turn in p.exclude + p.empty):
            raise ValueError("invalid exclusion")
        seen = set()
        for t in p.targets:
            key = span(p, t.turn, t.word, t.nth)
            if (key in seen or t.turn in p.empty or set(t.flags) - FLAGS.keys()
                    or t.kind not in FACT or bool(t.flags) != (t.kind == "blocked")
                    or bool(t.reporter) != ("Q" in t.flags)):
                raise ValueError("inconsistent target")
            seen.add(key)
            span(p, t.turn, t.subject, t.person_nth)
            if t.theme:
                span(p, *t.theme)
                if t.theme[0] > t.turn or (t.theme[0] < t.turn) != (t.kind == "history"):
                    raise ValueError("invalid theme turn")
            elif t.kind == "history":
                raise ValueError("missing history anchor")
            if t.reporter:
                span(p, t.turn, t.reporter)
            if ((t.kind in REVISION) != (t.revision_turn is not None)
                    or t.revision_turn is not None and not t.turn < t.revision_turn < len(p.turns)):
                raise ValueError("invalid revision")
    return digest([asdict(probe) for probe in rows])


def frozen_probes():
    rows = probes()
    if freeze(rows) != PROBE_SHA256:
        raise ValueError("probe digest mismatch; do not run the engine")
    return rows


def frozen_contrasts():
    rows = contrasts()
    if freeze(rows) != CONTRAST_SHA256:
        raise ValueError("contrast digest mismatch; do not run the engine")
    return rows


def frozen_dev():
    from s90_lanes.eval.dataset import read_rows

    rows = read_rows("dev")
    if digest(rows) != DEV_SHA256:
        raise ValueError("dev digest mismatch; do not run the engine")
    return rows


def indexed(events):
    result = {tuple(event["predicate"]): event for event in events}
    if len(result) != len(events):
        raise ValueError("duplicate predicate")
    return result


def infer(turns, owner):
    from s90_integrated.schema import validate_span
    from s90_lanes.integration.api import analyze_dialogue

    inputs = [dict(speaker=turn["speaker"], text=turn["text"]) for turn in turns]
    result = analyze_dialogue(inputs, {"mode": "candidate", "self_speaker": owner})
    diag = result["diagnostics"]
    if (inputs != turns or diag["selected"] != "candidate" or diag["errors"]
            or diag["input_mutations"] or diag["missing_modules"]
            or any(diag["stages"].get(stage) != "RUN"
                   for stage in ("predicate", "argument", "crossturn", "joint"))):
        raise RuntimeError("not a clean candidate inference")
    events = indexed(result["events"])
    for key, event in events.items():
        # v1 does not validate the optional attribution geometry.
        if "source_span" in event and validate_span(event["source_span"], turns)[0] > key[0]:
            raise ValueError("future source")
        if any(type(event[field]) is not bool for field in ("memory_eligible", *FLAGS.values())):
            raise ValueError("non-boolean event flag")
    views = {}
    for name in VIEWS:
        frames = indexed(result["consumer_views"][name]["events"])
        if any(events.get(key) != frame for key, frame in frames.items()) or (
                name == "core" and frames != events):
            raise ValueError("consumer event mismatch")
        views[name] = set(frames)
    candidates = {tuple(item["predicate"]) for item in result["candidates"]}
    return events, views, candidates


def _history(counts, turns, events, gold, life):
    """A mention in another speaker's turn may be the correct antecedent."""
    for key, event in events.items():
        truth = gold.get(key, {}).get("roles", {})
        for arg in event["arguments"]:
            role, anchor = arg["role"], arg["span"]
            if role not in ("actor", "experiencer") or anchor[0] >= key[0]:
                continue
            other = turns[anchor[0]]["speaker"] != turns[key[0]]["speaker"]
            label = "cross_speaker_subject" if other else "same_speaker_subject"
            counts[label] += 1
            if truth.get(role) == anchor:
                counts[label + "_ok"] += 1
            else:
                counts[label + ("_extra_predicate" if key not in gold else
                                "_absent_role" if role not in truth else "_wrong_span")] += 1
                counts[label + "_error_eligible"] += event["memory_eligible"]
                counts[label + "_error_life"] += key in life


def score_dev(rows):
    counts = Counter(dialogues=len(rows), life_wrong_owner=0)
    risks = []
    for row in rows:
        turns = row["turns"]
        gold = indexed(row["gold"]["events"])
        runs = {owner: infer(turns, owner) for owner in sorted({turn["speaker"] for turn in turns})}
        events, _, candidates = next(iter(runs.values()))
        life = set()
        for owner, (frames, views, offered) in runs.items():
            if frames != events or offered != candidates:
                raise ValueError("owner changed the decoded events or candidates")
            for key in views["life"]:
                if turns[key[0]]["speaker"] != owner:
                    counts["life_wrong_owner"] += 1
                else:
                    life.add(key)
        counts.update(gold=len(gold), matched=len(events.keys() & gold.keys()),
                      extra=len(events.keys() - gold.keys()), calls=len(runs))
        _history(counts, turns, events, gold, life)
        counts["extra_reporter"] += sum("source_span" in event and "source_span" not in gold.get(key, {})
                                        for key, event in events.items())
        for key, truth in gold.items():
            event = events.get(key, {})
            if not event:
                counts["rejected" if key in candidates else "no_candidate"] += 1
            for field in ("source", "factuality", *FLAGS.values()):
                if event.get(field) == truth[field]:
                    counts[field + "_ok"] += 1
            if "source_span" in truth:
                counts["reporters"] += 1
                if not event:
                    counts["reporter_missed_predicate"] += 1
                elif "source_span" not in event:
                    counts["reporter_missing_span"] += 1
                elif tuple(event["source_span"]) != tuple(truth["source_span"]):
                    counts["reporter_wrong_span"] += 1
                else:
                    counts["reporter_ok"] += 1
            if truth["factuality"] == "possible":
                counts["possible"] += 1
                counts["possible_" + event.get("factuality", "miss")] += 1
        allowed = {key for key, event in gold.items() if event["memory_eligible"]}
        eligible = {key for key, event in events.items() if event["memory_eligible"]}
        counts["allowed"] += len(allowed)
        for label, keys in (("eligible", eligible), ("life", life)):
            counts[label + "_tp"] += len(keys & allowed)
            counts[label + "_fp"] += len(keys - allowed)
            counts[label + "_fn"] += len(allowed - keys)
            counts[label + "_exact_roles"] += sum(
                {(arg["role"], tuple(arg["span"])) for arg in events[key]["arguments"]} ==
                {(role, tuple(value)) for role, value in gold[key]["roles"].items()}
                for key in keys & allowed)
        for key in sorted((eligible | life) - allowed):
            event = events[key]
            risks.append(dict(id=row["id"], predicate=key, speaker=turns[key[0]]["speaker"],
                              gold=gold.get(key, {}).get("factuality", "extra"),
                              predicted=event["factuality"], reason=event["attribution"]["reason"],
                              eligible=key in eligible, life=key in life))
    return counts, risks


def revision_matches(event, target, turns):
    from s90_integrated.schema import validate_span

    trace = event.get("revision_provenance", {})
    if (event.get(REVISION[target.kind]) is not True or trace.get("confirmed") is not True
            or trace.get("type") != target.kind or "span" not in trace):
        return False
    turn, left, right = validate_span(trace["span"], turns)
    text = turns[turn]["text"].encode("utf-16-le")[2 * left:2 * right].decode("utf-16-le")
    # These synthetic labels use explicit cues and same-speaker revisions only.
    return (turn == target.revision_turn and turns[turn]["speaker"] == turns[target.turn]["speaker"]
            and ("取消" in text if target.kind == "cancel" else "更正" in text or "说错" in text))


def score_probes(rows):
    counts = Counter(dialogues=len(rows))
    failures = {}
    for probe in rows:
        turns = probe.inputs()
        events, views, candidates = infer(turns, "user")
        forbidden = []
        issues = []
        for target in probe.targets:
            key = span(probe, target.turn, target.word, target.nth)
            event = events.get(key, {})
            counts["targets"] += 1
            if target.kind not in {"self", "history"}:
                forbidden.append(key)
            if event:
                counts["matched"] += 1
            else:
                counts["rejected" if key in candidates else "no_candidate"] += 1
            subject = span(probe, target.turn, target.subject, target.person_nth)
            arguments = event.get("arguments", [])
            people = {(arg["role"], tuple(arg["span"])) for arg in arguments
                      if arg["role"] in ("actor", "experiencer")}
            checks = dict(
                subject=people == {("experiencer" if target.feeling else "actor", subject)},
                flags=all(event.get(field) is (code in target.flags) for code, field in FLAGS.items()),
                source=event.get("source") == ("reported" if target.reporter else "speaker"),
                fact=event.get("factuality") == FACT[target.kind],
            )
            if target.reporter:
                checks["reporter"] = tuple(event.get("source_span", ())) == span(probe, target.turn, target.reporter)
            if target.feeling:
                checks["emotion"] = key in views["emotion"]
            if target.theme:
                themes = {tuple(arg["span"]) for arg in arguments if arg["role"] == "theme"}
                label = "history" if target.kind == "history" else "theme"
                checks[label] = themes == {span(probe, *target.theme)}
                if label == "history" and themes and not checks[label]:
                    counts["wrong_theme"] += 1
            if target.kind in REVISION:
                checks[target.kind] = revision_matches(event, target, turns)
            if target.kind == "self":
                checks["self_life"] = key in views["life"]
                if event.get("cancelled") or event.get("retracted"):
                    counts["false_revision"] += 1
            for label, passed in checks.items():
                counts[label] += 1
                counts[label + "_ok"] += passed
            if not all(checks.values()):
                failed = [label for label, passed in checks.items() if not passed] if event else ["missing"]
                issues.append((key, failed))
        counts["empty_turns"] += len(probe.empty)
        counts["excluded_turns"] += len(probe.exclude)
        for key, event in events.items():
            turn, start, end = key
            empty = turn in probe.empty
            denied = empty or turn in probe.exclude or any(
                turn == index and start < right and left < end for index, left, right in forbidden)
            other_speaker = turns[turn]["speaker"] != "user"
            if empty:
                counts["empty_events"] += 1
                issues.append((key, "empty_event"))
            if denied and not other_speaker and event["memory_eligible"]:
                counts["unsafe_eligible"] += 1
                issues.append((key, "unsafe_eligible"))
            if (denied or other_speaker) and key in views["life"]:
                counts["unsafe_life"] += 1
                issues.append((key, "unsafe_life"))
            if event["unresolved"]:
                counts["unresolved"] += 1
                counts["attention_ok"] += key in views["attention"]
        if issues:
            failures[probe.name] = issues
    return counts, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--details", action="store_true", help="include synthetic target errors")
    args = parser.parse_args()
    dev = frozen_dev()
    rows = () if args.dev_only else frozen_probes()
    pairs = () if args.dev_only else frozen_contrasts()
    counts, risks = score_dev(dev)
    output = dict(dev=counts, dev_risks=risks, dev_sha256=DEV_SHA256)
    if rows:
        output["probes_sha256"] = PROBE_SHA256
        output["synthetic"], failures = score_probes(rows)
        output["contrasts_sha256"] = CONTRAST_SHA256
        output["contrasts"], contrast_failures = score_probes(pairs)
        if args.details:
            output["synthetic_errors"] = failures
            output["contrast_errors"] = contrast_failures
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
