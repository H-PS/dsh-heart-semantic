"""Public metamorphic controls for cross-message restriction and release."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts import audit_modal66 as a
from s90_lanes.affect.session import LivingSession
from s90_lanes.integration import association, views56, shadow

FACT, NEXT = "我喝了咖啡。", "我又喝了咖啡。"
BACK, LEAD = "这点我不确定。", "我以为："
DIR = a.ROOT / "reports/s90-final/v3"


@dataclass(frozen=True)
class Trial:
    name: str
    group: str
    rows: list
    restrict: bool
    version: int = 1


def trials():
    def row(name, text, **kw):
        return a.message(name, text, **kw)

    def case(name, group, seq, restrict=True, v=1):
        return Trial(name, group, [*seq, row("end", NEXT)], restrict, v)

    target, cue = row("t", FACT), row("c", LEAD)
    for name, left, right in (
        ("plain", LEAD, ""), ("indent", LEAD, "　"), ("lf", LEAD, "\n"),
        ("paragraph", LEAD, "\n\n"), ("crlf", LEAD, " \r\n  "),
        ("unicode", LEAD, "\u2028\u2029"), ("emoji", LEAD + "😀", ""),
        ("emoji_line", LEAD + "\n🫧", ""), ("joined", "🎈我梦见：\n👩‍👧", "\n"),
        ("plain_back", "", BACK), ("bubble_back", "", "🫧" + BACK),
        ("not_credit", "", BACK + "这不是她的原话。"),
    ):
        seq = [row("c", left), row("t", right + FACT)] if left else [target, row("c", right)]
        yield case(name, "bound", seq)
    for name, back in (("signed", BACK + "——小秋说"), ("attributed", BACK + "这是她的原话。"),
                       ("signed_emoji", "🫧" + BACK + "——小秋说"), ("quoted", "“" + BACK + "”"),
                       ("question", "这点我不确定？"), ("another", "这点我不确定：雨何时停。")):
        yield case(name, "direct", [target, row("c", back)], False)
    for name, lead in (("completed", "我以为天晴了。😀"), ("quote", "“我以为：”😀"),
                       ("cancelled", "我并不怀疑：😀"), ("other", "我猜：路通了。"),
                       ("quoted_body", "我以为：“我走了。”"), ("speaker", "她说：我以为：😀")):
        yield case(name, "direct", [row("c", lead), row("t", "\n"+FACT)], False)
    for tag, body in (("plain", FACT), ("lf", "\n"+FACT)):
        t = row("t", body)
        for kind, seq in (
            ("withdraw", [cue, t, a.message("c", withdrawn=True, version=2)]),
            ("edit", [cue, t, row("c", "明天见。", version=2)]),
            ("expiry", [dict(cue, expires_at=102), t]),
            ("evict", [cue, t, *[row(i, "嗯。", speaker="peer") for i in range(48)]]),
        ):
            yield case(tag + "_" + kind, "lost", seq)
        yield case(tag + "_dup", "redelivery", [cue, cue, t, t, cue])
        yield case(tag + "_peer", "direct", [cue, row("p", "好。", speaker="peer"), t], False)
        yield case(tag + "_fresh", "fresh", [cue, t, dict(t, version=2), t], False, v=2)
        yield case(tag + "_reply", "bound", [cue, dict(t, reply_to=["c", 1])])
    yield case("late_reply", "bound", [target, *[row(i, "嗯。", speaker="peer") for i in range(47)],
                                        row("c", BACK, reply_to=["t", 1])])
    yield case("late_signature", "direct", [target, *[row(i, "嗯。", speaker="peer") for i in range(17)],
                                            row("c", BACK+"——小秋说", reply_to=["t", 1])], False)


INHERITED = DIR / "MODAL68-inherited.json"
REFERENCE = "3d76b2c3c4368528821c053cc8c264989cfff414008aa3f2ed3869079e56e06a"
VERSIONS = dict(local=5, journal=6, passage=7)
FIELDS = ("life", "pas", *a.ARMS)


def check_window(rows, out, policy):
    if (not out["healthy"] or not out["authorized"] or out["errors"]
            or out["selected"] != "candidate" or out["engine_version"] != "s90-engine/1.16.0"
            or out["consumer_version"] != f"report-continuity/{VERSIONS[policy]}"
            or out["pas"]["current"] != dict(text=rows[-1]["text"], speaker="user")
            or set(out["arms"]) != set(a.ARMS)):
        raise ValueError("missing projection or current text")
    visible = a.visible(rows)
    wanted = [dict(id=r["id"], version=r["version"], speaker=r["speaker"]) if r else None for r in visible]
    if out["sources"] != wanted:
        raise ValueError("source drift")

    def source(i):
        if type(i) is not int or not 0 <= i < len(visible) or visible[i] is None:
            raise ValueError("hidden coordinate")
        return visible[i]

    for name, view in (("pas", out["pas"]), *out["arms"].items()):
        turns = [r["turn"] for r in view["context"]]
        if (len(turns) > 3 or len(set(turns)) != len(turns) or len(visible) - 1 in turns
                or any(item["text"] != source(item["turn"])["text"] for item in view["context"])
                or sum(a.length(item["text"]) for item in view["context"]) != view["used_utf16"]
                or view["used_utf16"] > out["pas"]["budget_utf16"]
                or name != "pas" and view["sources"] != [wanted[i] for i in turns]):
            raise ValueError("changed material or provenance")
    for edge in out["report_links"]:
        for span in (edge["origin"], edge["content"]):
            if span is not None:
                a.surface(source(span[0]), span)
    return visible


def inspect(trial, rows, out, policy):
    visible = check_window(rows, out, policy)
    idx = next((i for i, r in enumerate(visible) if r and a.key(r) == ("t", trial.version)), None)
    if idx is None:
        return None

    def target(e):
        p = e["predicate"]
        return p[0] == idx and a.surface(visible[idx], p) == "喝"

    views = out["consumer_views"]
    chosen = [e for e in views["core"]["events"] if target(e)]
    if len(chosen) != 1:
        raise ValueError("target unavailable")
    _, start, end = chosen[0]["predicate"]
    links = []
    for edge in out["report_links"]:
        p, src = edge["content"], edge["origin"]
        if p[0] != idx or p[1] > start or p[2] < end:
            continue
        if src is not None:
            reason = "modal_forward" if src[0] < idx else "modal_backward"
            if (a.key(visible[src[0]]) != ("c", 1) or edge["reason"] != reason
                    or a.surface(visible[src[0]], src) != a.expected_cue(visible[src[0]])
                    or a.surface(visible[idx], p) != FACT):
                raise ValueError("unexpected modal origin or range")
        elif edge["reason"] not in ("prior_restriction", "continuity_unknown"):
            raise ValueError("missing origin")
        links.append(dict(edge))
    status = dict(life=any(target(e) for e in views["life"]["events"]),
                  links=links, core=a.digest(views["core"]))
    for name, view in (("pas", out["pas"]), *out["arms"].items()):
        status[name] = any(item["turn"] == idx for item in view["context"])
    return status


def run_case(trial, policy, metrics=None):
    opts = dict(a.SCOPE, modal_policy=policy)
    stream = views56.ReportSession(**opts)
    paired = LivingSession(**opts, agent="helper", zone="UTC")
    steps = []
    seen = set()
    rows = deepcopy(trial.rows)
    calls = 0
    decode = shadow.analyze_dialogue

    def count(*args, **kw):
        nonlocal calls
        calls += 1
        return decode(*args, **kw)

    def timed(path, func, *args, **kwargs):
        start, wall, before = process_time_ns(), perf_counter_ns(), calls
        result = func(*args, **kwargs)
        duration = [process_time_ns() - start, perf_counter_ns() - wall, calls - before]
        if duration[2] != int(result is not None):
            raise ValueError("unexpected inference count")
        if metrics is not None:
            metrics[path].append(duration)
        return result

    with (patch.object(association, "monotonic", lambda: 99+i),
          patch.object(shadow, "analyze_dialogue", count)):
        for i in range(1, len(rows)+1):
            prefix = rows[:i]
            raw = timed("live", stream.begin, prefix, compare=True)
            life = timed("living", paired.begin, prefix, activities=[], now_utc=1900000000+i)
            key = a.key(prefix[-1])
            if key in seen:
                if life is not None or raw != previous:
                    raise ValueError("non-idempotent redelivery")
                # An old duplicate reprojects the last unique turn, never the
                # duplicate as a new user message. The fixture has no expiring
                # grants on duplicate turns, so unchanged output is required.
                continue
            if raw is not None:
                expected = dict(raw, pas=dict(raw["pas"], living=None))
                expected.pop("arms")
                if life != expected:
                    raise ValueError("personal consumers diverged")
            elif life is not None or (prefix[-1]["speaker"] == "user" and not prefix[-1].get("withdrawn")):
                raise ValueError("missing or unexpected Life reply")
            seen.add(key)
            previous = raw
            if raw is not None and (step := inspect(trial, prefix, raw, policy)) is not None:
                steps.append(dict(index=i, **step))
        cold = timed("cold", views56.build_journal, rows, compare=True, **opts)
        if trial.group not in ("lost", "fresh") and cold != raw:
            raise ValueError("live and cold differ without a gap")
        if rows != trial.rows:
            raise ValueError("input changed")
        return dict(steps=steps, cold=inspect(trial, rows, cold, policy))


def schedule(t):
    """Expected observations from independent visibility and redelivery rules."""
    seen = set()
    for i, row in enumerate(t.rows, 1):
        if a.key(row) in seen:
            continue
        seen.add(a.key(row))
        if (row["speaker"] == "user" and not row.get("withdrawn")
                and any(r and a.key(r) == ("t", t.version) for r in a.visible(t.rows[:i]))):
            yield i


def summarize(data, policies=("local", "journal")):
    result = {}
    cases = list(trials())
    if set(data) != {t.name for t in cases} or len(data) != len(cases):
        raise ValueError("missing or duplicate case")
    for t in cases:
        if set(data[t.name]) != set(policies):
            raise ValueError("incomplete comparison")
        indices = list(schedule(t))
        original = None
        for policy in policies:
            obs = data[t.name][policy]
            if (not indices or indices[-1] != len(t.rows) or not obs["cold"]
                    or [s["index"] for s in obs["steps"]] != indices):
                raise ValueError("incomplete observation")
            claims = [s["core"] for s in obs["steps"]] + [obs["cold"]["core"]]
            if original is not None and claims != original:
                raise ValueError("same-engine claims changed")
            original = claims
            for path, row in (("cold", obs["cold"]), ("live", obs["steps"][-1])):
                counts = result.setdefault(path, {}).setdefault(policy, {}).setdefault(t.group, Counter())
                counts["n"] += 1
                for k in FIELDS:
                    counts[k] += int(row[k])
                counts["hidden"] += any(e["origin"] is None for e in row["links"])
                counts["linked"] += any(e["origin"] is not None for e in row["links"])
    return result


def audit(data):
    """Count all observed exposures at or after arrival of the relevant cue."""
    result = {}
    for t in trials():
        cue = next(i for i, row in enumerate(t.rows, 1) if a.key(row) == ("c", 1))
        for p, obs in data[t.name].items():
            counts = result.setdefault(p, {}).setdefault("risk" if t.restrict else "direct", Counter())
            for row in obs["steps"]:
                if row["index"] < cue:
                    continue
                counts["n"] += 1
                for k in FIELDS:
                    counts[k] += int(row[k])
    return result


def archived():
    record = json.loads(INHERITED.read_bytes())
    if (a.digest(record) != REFERENCE
            or record["corpus"] != a.digest([asdict(c) for c in trials()])
            or record["summary"] != summarize(record["runs"])):
        raise ValueError("inherited replay mismatch")
    return record


def run(policies=("local", "journal")):
    prior = archived()
    files = a.sources()
    metrics = {p: {m: [] for m in a.PATHS} for p in policies}
    corpus = list(trials())
    data = {}
    for p in policies:
        run_case(corpus[0], p)
    for i, t in enumerate(corpus):
        j = i % len(policies)
        data[t.name] = {p: run_case(t, p, metrics[p]) for p in policies[j:] + policies[:j]}
    if files != a.sources():
        raise ValueError("tree changed during comparison")
    old = {name: {p: row[p] for p in ("local", "journal")} for name, row in data.items()}
    if a.digest(old) != a.digest(prior["runs"]):
        raise ValueError("inherited claims, links or consumer exposure changed")
    costs = {p: {m: a.latency(metrics[p][m]) for m in a.PATHS} for p in policies}
    return dict(files=files, audit_sha256=a.sha256(Path(__file__).read_bytes()).hexdigest(),
                corpus=prior["corpus"], runs=data, summary=summarize(data, policies),
                post_cue=audit(data), timing=costs, python=sys.version, generated=0,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "baseline", "compare"))
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.mode == "verify":
        result = archived()
        print(a.digest(result["runs"]), audit(result["runs"]))
    else:
        result = run(tuple(VERSIONS) if args.mode == "compare" else ("local", "journal"))
        if args.save:
            name = "comparison" if args.mode == "compare" else "replay"
            a.save(DIR / ("MODAL68-" + name + ".json"), result)
        print(json.dumps({k: result[k] for k in ("summary", "post_cue", "timing")}, indent=2))
