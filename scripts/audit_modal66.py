"""Public cross-delivery controls. No held-out inputs, generated responses or writes."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch


POLICIES = ("off", "local", "journal")
ARMS = ("recall", "shadow", "bounded")
VERSIONS = dict(zip(POLICIES, (4, 5, 6)))
SCOPE = dict(scope="audit", self_speaker="user")
ROOT = Path(__file__).resolve().parents[1]


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def sources():
    files = [Path(__file__).resolve(), ROOT / "scripts/test_audit_modal66.py",
             ROOT / "baselines/s89_b/lexicon.txt", ROOT / "baselines/__init__.py"]
    for folder in ("s90_integrated", "s90_lanes", "s90_lanes/integration", "s90_lanes/affect",
                   "s90_lanes/predicate", "s90_lanes/argument", "s90_lanes/crossturn",
                   "s90_lanes/joint", "s90_lanes/predicate/data", "s90_lanes/research", "baselines/s89_b"):
        files.extend(p for p in (ROOT / folder).glob("*") if p.suffix in (".py", ".json")
                     and not p.name.startswith("test_"))
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


@dataclass(frozen=True)
class Case:
    name: str
    group: str
    rows: list[dict]
    target: int
    word: str
    # For an edge linking the annotated event, these are delivery indexes in rows.
    origin: int | None = None
    # A missing source may leave the replay-only projection more conservative.
    gap: bool = False


def message(i, text=None, **kw):
    row = dict(scope="audit", speaker="user", version=1, id=str(i))
    if text is not None:
        row.update(text=text, allow_context=True)
    return dict(row, **kw)


def corpus():
    # S/R/X/P reproduce the earlier audit. All other controls are also public.
    h, q, d, m, e, f = "我喝了咖啡。", "我又喝了咖啡。", "这点我不确定。", "我买了地图。", "我很失望。", "我以为："

    def case(name, group, texts, target=0, word="喝", origin=None, *, gap=False, **overrides):
        rows = [message(i, x) if isinstance(x, str) else x for i, x in enumerate(texts)]
        for key, changes in overrides.items():
            rows[int(key[1:])].update(changes)
        return Case(name, group, rows, target, word, origin, gap)

    def peers(n):
        return [message("peer" + str(i), "好。", speaker="peer") for i in range(n)]

    def withdraw(i):
        return message(i, withdrawn=True, version=2)

    cases = [
        case("S1", "same", ["我应该很失望。"], word="失望"),
        case("S2", "same", ["我猜我喝了咖啡。"]),
        case("S3", "same", ["我昨天应该买了钢笔。"], word="买"),
        case("S4", "same", ["我可能喝了咖啡。"]),
        case("S5", "same", ["我买了地图，这点我不确定。"], word="买"),
        case("R1", "same", ["不可能是我喝了咖啡。"]),
        case("R2", "same", ["不应该是我喝了咖啡。"]),
        case("R3", "same", ["我喝了咖啡。这个我不确定。"]),
        case("X1", "cross", [h, d, q], origin=1),
        case("X2", "cross", [f, h, q], 1, origin=0),
        case("X3", "cross", [h, m, d, q], origin=2, r2=dict(reply_to=["0", 1])),
        case("X4", "cross", [e, d, q], word="失望", origin=1),
        case("P1", "direct", [e], word="失望"),
        case("P2", "direct", [h, q]),
        case("P3", "direct", [h, "我不确定他来不来。", q]),
        case("P4", "direct", [h, "好久不见。", d, q], r1=dict(speaker="peer")),
        case("P5", "direct", [h, m, d, q], r2=dict(reply_to=["1", 1])),
        case("P6", "direct", [h, m, d, q]),
        case("first_sentence", "cross", [f, h + m, q], 1, origin=0),
        case("last_sentence", "cross", ["🎈" + m + h, d, q], origin=1),
        case("qualified", "cross", [h, "这件事我记不清了。", q], origin=1),
        case("emotion", "cross", ["我猜：", e, q], 1, "失望", 0),
        case("redelivery", "cross", [h, d, message(1, d), q], origin=1),
        case("dependent", "dependent", [m, h, d, q], 1,
             r1=dict(reply_to=["0", 1]), r2=dict(reply_to=["0", 1])),
        case("withdrawn", "lost", [h, d, withdraw(1), q], origin=1, gap=True),
        case("withdrawn_open", "lost", [f, h, withdraw(0), q], 1, origin=0, gap=True),
        case("edited", "lost", [h, d, message(1, "下周再聊。", version=2), q], origin=1, gap=True),
        case("expired", "lost", [h, d, q], origin=1, gap=True, r1=dict(expires_at=102)),
        case("expired_parent", "lost", [h, m, d, q], 1, "买", 2, gap=True,
             r0=dict(expires_at=103), r1=dict(reply_to=["0", 1])),
        case("reply_v2", "cross", [m, message(0, h, version=2), m, d, q],
             1, origin=3, gap=True, r3=dict(reply_to=["0", 2])),
        case("fresh_v2", "direct", [m, d, message(0, h, version=2), q], 2,
             gap=True, r1=dict(reply_to=["0", 1])),
        case("stop", "direct", [f, "实际上我喝了咖啡。", q], 1),
        case("own_clause", "direct", [h, "我以为他在家。", q]),
        case("quote", "direct", [h, "“这点我不确定。”", q]),
        case("other_sender", "direct", [h, d, q], r1=dict(speaker="peer")),
        case("other_intro", "direct", [f, h, q], 1, r0=dict(speaker="peer")),
        case("foreign_reply", "direct", [m, h, d, q], 1, gap=True,
             r0=dict(speaker="peer"), r2=dict(reply_to=["0", 1])),
        case("next_sentence", "direct", [f, m + h, q], 1),
        case("prev_sentence", "direct", [h + m, d, q]),
        case("20_adjacent", "cross", [*peers(17), h, d, q], 17, origin=18),
        case("50_reply", "cross", [h, *peers(47), d, q], origin=48, r48=dict(reply_to=["0", 1])),
        case("51_evicted", "lost", [f, h, *peers(48), q], 1, origin=0, gap=True),
        case("256_window", "cross", [*peers(253), h, d, q], 253, origin=254),
        # Cold controls with the same remaining text as an actual correction.
        case("withdrawn_chat", "direct", [h, "明天见。", withdraw(1), q], gap=True),
        case("withdrawn_chat_open", "direct", ["明天见。", h, withdraw(0), q], 1, gap=True),
        case("withdrawn_reply", "lost", [h, m, d, withdraw(2), q], origin=2, gap=True,
             r2=dict(reply_to=["0", 1])),
        case("withdrawn_chat_reply", "direct", [h, m, "明天见。", withdraw(2), q], gap=True,
             r2=dict(reply_to=["0", 1])),
        case("same_text_new_version", "direct", [h, d, message(0, h, version=2), q], 2,
             gap=True, r1=dict(reply_to=["0", 1])),
        case("expired_cue_parent", "lost", [m, f, h, q], 2, origin=1, gap=True,
             r0=dict(expires_at=103), r1=dict(reply_to=["0", 1])),
        case("explicit_not_next", "direct", [m, f, h, q], 2, r2=dict(reply_to=["0", 1])),
        case("question", "direct", [h, "这点我不确定？", q]),
        case("new_complement", "direct", [h, "这点我不确定：他来了没。", q]),
        case("quoted_lead", "direct", ["“我以为：”", h, q], 1),
        case("negated_lead", "direct", ["我并不怀疑：", h, q], 1),
        case("bare", "direct", [h, "我不确定。", q]),
        case("imagined", "cross", ["我梦见：", h, q], 1, origin=0),
        case("emoji_front", "cross", ["🌸我猜想：", h, q], 1, origin=0),
        case("emoji_back", "cross", [h, "🫧那件事我记不清了。", q], origin=1),
        case("after_interruption", "direct", [f, *peers(1), h, q], 2),
        case("once_only", "direct", [f, m, h, q], 2),
        # Exploratory paraphrases, scored separately from the original controls.
        case("weak_recall", "probe", [h, "这件事我没把握。", q], origin=1),
        case("late_doubt", "probe", [h, "那件事我到现在还是说不准。", q], origin=1),
        case("my_guess", "probe", [h, "这只是我的猜测。", q], origin=1),
        case("only_guessing", "probe", ["我只是猜想：", h, q], 1, origin=0),
        case("last_night", "probe", ["昨晚我梦到：", h, q], 1, origin=0),
        case("imagine", "probe", ["我当时想象：", h, q], 1, origin=0),
    ]
    return cases


def key(row):
    return row["id"], row["version"]


def length(text):
    return len(text.encode("utf-16-le")) // 2


def surface(row, span):
    _, start, end = span
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= length(row["text"]):
        raise ValueError("invalid evidence geometry")
    return row["text"].encode("utf-16-le")[2*start:2*end].decode("utf-16-le")


def expected_cue(row):
    for cue in ("以为", "不确定", "记不清", "猜想", "猜测", "猜", "梦见",
                "没把握", "说不准", "梦到", "想象"):
        if cue in row["text"]:
            return cue
    raise ValueError("unmarked cue")


def visible(rows):
    """Independent final source list, including holes for off-speaker or expired turns."""
    unique = {key(r): r for r in rows}
    latest = {r["id"]: r["version"] for r in unique.values()}
    live = {}
    for k, row in unique.items():
        if (k[1] == latest[k[0]] and not row.get("withdrawn")
                and ("reply_to" not in row or tuple(row["reply_to"]) in live)):
            live[k] = row
    window = list(live.values())[-50:]
    allowed = {}
    for i, row in enumerate(window):
        if (row["speaker"] == "user" and row.get("expires_at", 1e9) > 99 + len(rows)
                and ("reply_to" not in row or tuple(row["reply_to"]) in allowed)):
            allowed[key(row)] = i
    return [row if key(row) in allowed else None for row in window]


def inspect(c, out, policy):
    if (out["selected"] != "candidate" or not out["healthy"] or not out["authorized"] or out["errors"]
            or out["engine_version"] != ("s90-engine/1.12.0" if policy == "off" else "s90-engine/1.16.0")
            or out["consumer_version"] != f"report-continuity/{VERSIONS[policy]}"
            or out["pas"]["current"] != dict(text=c.rows[-1]["text"], speaker="user")
            or set(out["arms"]) != set(ARMS)):
        raise ValueError("invalid consumer configuration")
    window = visible(c.rows)
    refs = [dict(id=r["id"], version=r["version"], speaker="user") if r else None for r in window]
    if out["sources"] != refs:
        raise ValueError("wrong or stale source")
    t = c.rows[c.target]
    pos = next((i for i, r in enumerate(window) if r and key(r) == key(t)), None)

    def source(i):
        if type(i) is not int or not 0 <= i < len(window) or not window[i]:
            raise ValueError("hidden coordinate")
        return window[i]

    def target(event):
        span = event["predicate"]
        return surface(source(span[0]), span) == c.word and span[0] == pos

    v = out["consumer_views"]
    core = [e for e in v["core"]["events"] if target(e)]
    chosen = len(core) == 1
    life = any(target(e) for e in v["life"]["events"])
    own = any(target(e) for e in v["emotion"]["self_reports"])
    if len(core) > 1 or (own and not life) or (life and not chosen):
        raise ValueError("unbacked personal view")
    material = {}
    others = {name: [list(e["predicate"]) for e in events if not target(e)]
              for name, events in (("life", v["life"]["events"]), ("own", v["emotion"]["self_reports"]))}
    for name, arm in (("pas", out["pas"]), *out["arms"].items()):
        turns = [r["turn"] for r in arm["context"]]
        if (len(turns) > 3 or len(set(turns)) != len(turns) or len(window)-1 in turns
                or any(r["text"] != source(r["turn"])["text"] for r in arm["context"])
                or sum(length(r["text"]) for r in arm["context"]) != arm["used_utf16"]
                or arm["used_utf16"] > out["pas"]["budget_utf16"]
                or (name != "pas" and arm["sources"] != [refs[i] for i in turns])):
            raise ValueError("material provenance or budget drift")
        material[name] = pos is not None and pos in turns
        others[name] = [i for i in turns if i != pos]
    edges = []
    for edge in out["report_links"]:
        origin, content = edge["origin"], edge["content"]
        surface(source(content[0]), content)
        if origin is not None:
            surface(source(origin[0]), origin)
        if (content[0] == pos and chosen and content[1] <= core[0]["predicate"][1]
                and content[2] >= core[0]["predicate"][2]):
            matches = (c.origin is not None and origin is not None
                       and key(source(origin[0])) == key(c.rows[c.origin])
                       and edge["reason"] == ("modal_forward" if c.origin < c.target else "modal_backward")
                       and surface(source(origin[0]), origin) == expected_cue(c.rows[c.origin])
                       and surface(source(content[0]), content) == ("我喝了咖啡。" if c.word == "喝" else t["text"]))
            edges.append(dict(reason=edge["reason"], matches=matches, hidden=origin is None,
                              content=list(content), origin=list(origin) if origin else None))
    return dict(selected=chosen, visible=pos is not None, life=life, own=own, **material,
                eligible=chosen and core[0]["memory_eligible"], links=edges, core=digest(v["core"]),
                others=others)


def sample(c, policy, metrics):
    from s90_lanes.affect.session import LivingSession
    from s90_lanes.integration import association, shadow, views56

    rows = deepcopy(c.rows)
    options = dict(SCOPE, modal_policy=policy)
    n = 0
    decode = shadow.analyze_dialogue

    def traced(turns, config):
        nonlocal n
        n += 1
        return decode(turns, config)

    def timed(which, proc, *args, **kw):
        before = n
        start, cpu = time.perf_counter_ns(), time.process_time_ns()
        result = proc(*args, **kw)
        metrics[which].append([time.process_time_ns()-cpu, time.perf_counter_ns()-start, n-before])
        if n-before != int(result is not None):
            raise ValueError("unexpected inference count")
        return result

    journal = views56.ReportSession(**options)
    living = LivingSession(**options, agent="agent", zone="UTC")
    with (patch.object(association, "monotonic", lambda: clock),
          patch.object(shadow, "analyze_dialogue", traced)):
        clock = 99 + len(rows)
        cold = timed("cold", views56.build_journal, rows, compare=True, **options)
        for i in range(len(rows)):
            clock = 100+i
            prefix = rows[:i+1]
            live = timed("live", journal.begin, prefix, compare=True)
            paired = timed("living", living.begin, prefix, activities=[], now_utc=1769500000+i)
            if paired is not None:
                expected = dict(live, pas=dict(live["pas"], living=None))
                expected.pop("arms")
                if paired != expected:
                    raise ValueError("LivingSession drift")
            elif live is not None and key(rows[i]) not in {key(r) for r in rows[:i]}:
                raise ValueError("lost Life projection")
    if rows != c.rows:
        raise ValueError("input mutation")
    if not c.gap and cold != live:
        raise ValueError(f"cold and live mismatch for {c.name}")
    return dict(cold=inspect(c, cold, policy), live=inspect(c, live, policy))


FIELDS = ("life", "own", "pas", *ARMS)
PATHS = ("cold", "live", "living")


def counts(vals):
    return {k: sum(r[k] for r in vals) for k in ("visible", "selected", "eligible", *FIELDS)} | dict(
        n=len(vals), exact=sum(any(e["matches"] for e in r["links"]) for r in vals),
        hidden=sum(any(e["hidden"] for e in r["links"]) for r in vals))


def compare(u, v):
    # Count changes outside the single annotated predicate or message.
    diff = Counter()
    if u["core"] != v["core"] or u["visible"] != v["visible"]:
        raise ValueError("different underlying claims")
    for k in FIELDS:
        diff["removed_" + k] = int(u[k] and not v[k])
        diff["added_" + k] = int(v[k] and not u[k])
        left, right = (Counter(digest(x) for x in r["others"][k]) for r in (u, v))
        diff["extra_removed_" + k], diff["extra_added_" + k] = (left-right).total(), (right-left).total()
    return +diff


def summarize(runs):
    data = corpus()
    if set(runs) != {c.name for c in data} or len(runs) != len(data):
        raise ValueError("missing or duplicate cases")
    summaries = {}
    for path in ("cold", "live"):
        delta, groups = {}, {}
        for c in data:
            vals = runs[c.name]
            left, right = vals["local"][path], vals["journal"][path]
            change = compare(left, right)
            if change:
                delta[c.name] = dict(change)
            for policy in POLICIES:
                row = vals[policy][path]
                for group in (c.group, "all"):
                    groups.setdefault(group, {}).setdefault(policy, []).append(row)
        summaries[path] = dict(groups={name: {p: counts(v) for p, v in arms.items()}
                                        for name, arms in groups.items()}, changes=delta)
    return summaries


def latency(values):
    result = dict(n=len(values), calls=sum(v[2] for v in values))
    for i, name in enumerate(("cpu", "wall")):
        sorted_ns = sorted(v[i] for v in values)
        result[name+"_ms"] = [round(sorted_ns[ceil(q*len(values))-1]/1e6, 3) for q in (.5, .95, .99)]
        result[name+"_rate"] = round(len(values)*1e9/sum(sorted_ns), 2)
    return result


DEST = ROOT / "reports/s90-final/v3/MODAL66-AUDIT"
PIN = DEST.with_suffix(".freeze.json")
OUTPUT = DEST.with_suffix(".json")


def save(path, record):
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def freeze():
    return dict(files=sources(), corpus=digest([asdict(c) for c in corpus()]), python=sys.version,
                cases=len(corpus()), policies=list(POLICIES))


def run(pin):
    if freeze() != pin:
        raise ValueError("stale pin")
    metrics = {p: {m: [] for m in PATHS} for p in POLICIES}
    runs = {}
    # One unmeasured warm-up of each route, including model initialization.
    for p in POLICIES:
        sample(corpus()[0], p, {m: [] for m in PATHS})
    for i, c in enumerate(corpus()):
        j = i % len(POLICIES)
        runs[c.name] = {p: sample(c, p, metrics[p]) for p in POLICIES[j:] + POLICIES[:j]}
    if freeze() != pin:
        raise ValueError("inputs changed during audit")
    costs = {p: {m: latency(metrics[p][m]) for m in PATHS} for p in POLICIES}
    return dict(pin=digest(pin), runs=runs, summary=summarize(runs), timing=costs,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def verify(pin, results):
    # Archived runtime may have evolved. Require the same scorer and controls.
    if (results["pin"] != digest(pin) or pin["corpus"] != digest([asdict(c) for c in corpus()])
            or pin["files"]["scripts/audit_modal66.py"] != sha256(Path(__file__).read_bytes()).hexdigest()
            or digest(summarize(results["runs"])) != digest(results["summary"])):
        raise ValueError("archived observation mismatch")
    return digest(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "run", "verify"))
    op = parser.parse_args().operation
    if op == "freeze":
        save(PIN, freeze())
    pin = json.loads(PIN.read_text())
    if op == "freeze":
        print(digest(pin))
    else:
        if op == "run":
            save(OUTPUT, run(pin))
        print(verify(pin, json.loads(OUTPUT.read_text())))


if __name__ == "__main__":
    main()
