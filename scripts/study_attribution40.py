"""Paired single-message dev study. Run with python -B scripts/study_attribution40.py."""
from collections import Counter
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from importlib import import_module
from importlib.machinery import SourceFileLoader
import json
from math import ceil
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
BASE = "395c4d3dd65cbf9f4998d961b4548d6585846338"
MODULE = "s90_lanes/integration/attribution38.py"
WEIGHTS = {"s90_lanes/" + name + ".json" for name in (
    "competition", "segments", "role_rank", "argument/weights")}
REPEATS = 5

# Original dev. 【】delimit expected unmarked content, including its final
# line break when present. +/- mark Life eligibility of individual targets.
# Quoted speech is independently guarded in views and requires no extra mask.
DEV = {
    "front": (
        "邻居说：【我{−买}了窗帘。】",
        "我{+喜欢}旧唱片。\n馆长的回信如下：\n【我{−喜欢}磁带。】",
        "🦉队友写道：\r\n【  我{−紧张}了。\r\n】我{+买}了口琴。",
        "她转发：\n【我{−害怕}了。\n】\n我{+买}了耳塞。",
        "保安的语音内容如下：【我{−害怕}了。】",
        "小组长发来的消息：\n【我{−买}了粉笔。】",
        "学姐留言：\n【我{−喜欢}冰糕。\n我{−买}了两盒。】",
        "图书馆的通知写着：\n【我{−买}了新书。】",
    ),
    "tail": (
        "【我{−害怕}了。】——这是邻座的原话。",
        "【我{−买}了画架。\n】上面是美术老师的留言。",
        "我{+买}了明信片。【我{−喜欢}邮票。】——这句是室友的原话。",
        "我{+喜欢}郊游。\n\n【我{−买}了睡袋。\n】以上是队长的短信。\n我{+买}了锅。",
        "【我{−紧张}了。】——她说。",
        "【我{−害怕}了。】（摘自朋友的日记）",
        "【我{−买}了桌布。】——转自店主的来信。",
        "【我{−喜欢}这儿。\n我{−买}了房子。\n】以上都是邻居的留言。",
    ),
    "bridge": (
        "叔叔的回信如下：\n【下周见。\n\n我{−买}了围巾。\n】以上是回信全文。",
        "同桌写道：\r\n【　晚安。\r\n我{−害怕}了。\r\n】以上是她的原话。",
        "同学的原话是：\n【你先走。至于我，我{−紧张}了。\n】以上都是同学的原话。",
        "领队的邮件如下\n【我{−喜欢}沙漠。\n\n我{−买}了水壶。\n\n我{−害怕}了。\n】以上为邮件全文。\n我{+买}了地图。",
        "📬教练回复：\n【周日见。换我说，我{−喜欢}滑雪。\n】以上是教练的回复。",
        "柜员的留言如下：\n【  我{−买}了果汁。\n\n我{−买}了红茶。\n】以上是柜员的留言。\n我{+喜欢}白水。",
        "她的短信如下：\n【晚点到。\n\n我{−害怕}了。\n】以上是她的短信。\n他写道：\n【我{−买}了车票。\n】\n我{+喜欢}骑车。",
    ),
    "return": (
        "教练说：\n【比赛延期。\n】轮到我发言了，我{+买}了泳镜。",
        "他回答：\n【下周吧。\n】现在换我讲自己的事，我{+害怕}了。",
        "师傅写道：\n【我{−买}了胶水。\n】以上是他的原话。\n我{+买}了木板。",
        "学弟的留言：\n【我{−喜欢}投篮。\n】以上为学弟的留言。我{+喜欢}游泳。",
        "我现在发言：\n我{+紧张}了。",
        "轮到我回答：\n我{+买}了面包。",
        "我来回复：\n我{+喜欢}榛子。",
        "我当场答复：\n我{+害怕}了。",
        "班长的发言：\n【我{−喜欢}美术。\n】说回我，我{+喜欢}体育。",
    ),
    "guard": (
        "我{+喜欢}这幅画。——这不是画家的原话。",
        "我{+买}了字典。以上是我的感想。",
        "我{+买}了布。这是她的邮件吗？",
        "我{+紧张}了。她说的是别的事。",
        "我{+买}了玩具。\n她的原话是：“我{−喜欢}积木。”我{+喜欢}拼图。",
        "他写道：\n【我{−害怕}了。“以上是她的留言。”\n我{−买}了夜灯。\n】\n我{+喜欢}暖光。",
        "【> 我{−害怕}了。\n】我{+喜欢}黑夜。",
        "“她的回信如下：\n我{−喜欢}海风。”我{+喜欢}山林。",
        "今天的计划：\n我{+买}了铅笔。",
        "我转述朋友的发言：\n【我{−喜欢}种花。】",
        "我现在转发他的回复：\n【我{−买}了钢笔。】",
        "他告诉我：\n【我{−害怕}了。】",
    ),
    # Ambiguous intent, attribution without an explicit record, or a wrong
    # subject. Included even when outside the reach of a range-only change.
    "stress": (
        "邻座说：\n【周末见。\n\n我{−买}了鼓。】",
        "我{+买}了咖啡。\n【我{−害怕}了。\n】以上是客人的原话。",
        "【我{−买}了船票。】这是朋友昨晚跟我讲的。",
        "我的搭档{−害怕}了。",
        "我看见队友{−害怕}了。",
        "我听完解释，我{+害怕}了。",
        "她说：\n【我{−喜欢}雪。】我自己却{+喜欢}雨。",
        "我{+喜欢}露营。——这是我的原话。",
    ),
}


def examples(offsets):
    for group, samples in DEV.items():
        for i, sample in enumerate(samples, 1):
            spans, targets, text = [], [], ""
            for token in re.findall(r"\{[^}]+\}|.", sample, re.S):
                if token == "【":
                    start = len(text)
                elif token == "】":
                    spans.append((start, len(text)))
                elif token.startswith("{"):
                    pos = len(text)
                    text += token[2:-1]
                    targets.append((pos, len(text), token[1] == "+"))
                else:
                    text += token
            bounds = offsets(text)
            yield (group + str(i), text, [(bounds[a], bounds[b]) for a, b in spans],
                   [((0, bounds[a], bounds[b]), yes) for a, b, yes in targets])


@contextmanager
def pinned(base):
    """Import native modules from the fixed tree, without checking it out."""
    original = SourceFileLoader.get_code
    read = Path.read_text

    def blob(name):
        return subprocess.check_output(["git", "show", f"{BASE}:{name}"], cwd=ROOT)

    def code(loader, name):
        if name.split(".")[0] not in {"s90_lanes", "s90_integrated", "baselines"}:
            return original(loader, name)
        path = Path(loader.path).relative_to(ROOT).as_posix()
        data = Path(loader.path).read_bytes() if path == MODULE and not base else blob(path)
        return compile(data, loader.path, "exec", dont_inherit=True)

    weights = {ROOT / name: blob(name).decode() for name in WEIGHTS}

    def frozen(path, *args, **kwargs):
        if path in weights:
            return weights[path]
        return read(path, *args, **kwargs)

    sys.path.insert(0, str(ROOT))
    try:
        with patch.object(SourceFileLoader, "get_code", code), patch.object(Path, "read_text", frozen):
            yield
    finally:
        sys.path.pop(0)


def replay(views, frames, turns, ranges):
    personal = [e for e in frames if views._personal(e, turns, "user", [ranges])]
    echoes = {id(e) for e in views._object_echoes(frames, personal, turns)}
    return [e for e in personal if id(e) not in echoes]


def quantiles(samples):
    values = sorted(samples)
    return [round(values[ceil(q * len(values)) - 1] / 1000, 3) for q in (.5, .95, .99)]


def summarize(rows):
    counts = Counter()
    errors = {}
    for name, row in rows.items():
        for key in ("tp", "fp", "fn", "tn", "leaks", "missed", "exact", "extra", "missing"):
            counts[key] += row["scores"][key]
        if row["errors"]:
            errors[name] = row["errors"]
    for prefix, keys in (("life", ("tp", "fp", "fn")), ("range", ("exact", "extra", "missing"))):
        tp, fp, fn = (counts[k] for k in keys)
        counts[prefix + "_prf"] = [round(n / max(d, 1), 4) for n, d in
                                   ((tp, tp + fp), (tp, tp + fn), (2 * tp, 2 * tp + fp + fn))]
    return dict(counts=counts, errors=errors)


def score(frames, reports, targets, gold, emotions):
    predicates = {tuple(e["predicate"]) for e in frames}
    counts = Counter(exact=len(set(gold) & set(reports)), extra=len(set(reports) - set(gold)),
                     missing=len(set(gold) - set(reports)))
    errors = []
    for span, own in targets:
        predicted = span in predicates
        key = ("t" if predicted == own else "f") + ("p" if predicted else "n")
        counts[key] += 1
        if key in ("fp", "fn"):
            errors.append(f"{key}@{span[1]}")
            if span in emotions:
                counts["leaks" if predicted else "missed"] += 1
    return dict(scores=counts, errors=errors)


def study(base, before=None):
    from s90_integrated.schema import utf16_offsets
    from s90_lanes.integration import attribution38 as scope, views, analyze_dialogue

    # Keep git I/O for imports out of the measured first inference.
    for part in ("predicate.api", "predicate.fusion", "predicate.competition", "predicate.segments",
                 "argument.api", "argument.rank", "argument.link", "crossturn", "joint"):
        import_module("s90_lanes." + part)
    samples = list(examples(utf16_offsets))
    routes = {"native": scope.report_ranges, "none": lambda text: ()}
    if not base:
        routes.update(no_front=partial(scope._decode, front=False),
                      no_tail=partial(scope._decode, tail=False),
                      no_bridge=partial(scope._decode, bridge=False),
                      no_return=partial(scope._decode, recover=False))

    rows = {key: {} for key in routes}
    if before:
        rows["old"] = {}
    totals, masks, frozen = Counter(), {}, {}
    last = {}
    for i, (name, text, gold, targets) in enumerate(samples):
        turns = [dict(speaker="user", text=text)]
        start = perf_counter_ns()
        output = analyze_dialogue(turns, dict(mode="candidate"))
        if not i:
            first = (perf_counter_ns() - start) / 1e6
        diag = output["diagnostics"]
        assert diag["selected"] == "candidate" and not diag["errors"]
        assert set(diag["stages"].values()) == {"RUN"}
        native = output["consumer_views"]
        frames = native["core"]["events"]
        assert frames == output["events"]
        frozen[name] = [output[k] for k in ("candidates", "argument_candidates", "events")]
        last[name] = native["life"]["events"]
        totals.update(candidates=len(output["candidates"]), arguments=len(output["argument_candidates"]),
                      events=len(frames), targets=len(targets))
        for pool in ("candidates", "events"):
            present = {tuple(e["predicate"]) for e in output[pool]}
            totals["in_" + pool] += sum(span in present for span, _ in targets)
        emotions = {tuple(e["predicate"]) for e in native["emotion"]["events"]}
        current = {k: f(text) for k, f in routes.items()}
        masks[name] = current["native"]
        if before:
            current["old"] = tuple(map(tuple, before["masks"][name]))
        for k, mask in current.items():
            life = replay(views, frames, turns, mask)
            if k == "native":
                assert life == last[name]
                assert [e for e in life if e in native["emotion"]["events"]] == native["emotion"]["self_reports"]
            rows[k][name] = score(life, mask, targets, gold, emotions)

    digest = sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
    if before:
        assert digest == before["inputs_sha256"]
        assert summarize(rows["old"]) == before["arms"]["native"]
    times = []
    for _ in range(REPEATS):
        for name, text, _, _ in samples:
            turns = [dict(speaker="user", text=text)]
            start = perf_counter_ns()
            output = analyze_dialogue(turns, dict(mode="candidate"))
            times.append(perf_counter_ns() - start)
            assert output["consumer_views"]["life"]["events"] == last[name]
    cost = {}
    for k, f in routes.items():
        values = []
        for _ in range(40):
            for _, text, _, _ in samples:
                start = perf_counter_ns()
                f(text)
                values.append(perf_counter_ns() - start)
        cost[k] = quantiles(values)

    return dict(base=BASE, inputs_sha256=digest, totals=totals, messages=len(samples),
                arms={k: summarize(v) for k, v in rows.items()}, masks=masks,
                groups={group: {k: summarize({n: r for n, r in v.items() if n.startswith(group)})["counts"]
                                for k, v in rows.items()} for group in DEV},
                first_ms=round(first, 3), hot_us=quantiles(times), hot_calls=len(times),
                throughput=round(1e9 * len(times) / sum(times), 2), scope_us=cost,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Attribution replay requires active assertions")
    baseline = sys.argv[1:] == ["--base"]
    old = None if baseline else json.loads(subprocess.check_output(
        [sys.executable, "-B", __file__, "--base"], cwd=ROOT))
    with pinned(baseline):
        result = study(baseline, old)
    result["scope_sha256"] = sha256(subprocess.check_output(
        ["git", "show", f"{BASE}:{MODULE}"], cwd=ROOT) if baseline else (ROOT / MODULE).read_bytes()).hexdigest()
    result["script_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    if old:
        result["control"] = {k: old[k] for k in ("first_ms", "hot_us", "hot_calls", "throughput",
                                                 "scope_us", "rss_kib", "masks", "scope_sha256")}
    print(json.dumps(result, ensure_ascii=False, indent=2))
