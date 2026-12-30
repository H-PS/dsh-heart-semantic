"""Open development controls for personal views. Run as python -B -m scripts.audit_session59."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.integration import association, report_journal, report_scope, shadow, views56

OPTIONS = dict(scope="parcel", self_speaker="A")
ARMS = ("pas", "recall", "shadow", "bounded")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def row(key, body, version=1, **opts):
    return dict(id=key, scope="parcel", version=version, speaker="A", allow_context=True,
                text=body) | opts


def revoke(key):
    return dict(id=key, scope="parcel", version=2, speaker="A", withdrawn=True)


def cases():
    for kind, text, verb in (("drink", "我买了奶茶。", "买"), ("fear", "我害怕了。", "害怕")):
        target = row("source", text)
        caption = row("caption", "这是他的留言。")
        neutral = row("caption", "午安。")
        another = row("aside", "路很滑。")
        peer = dict(another, speaker="B", id="peer")
        end = row("now", "我喝了奶茶。")

        def make(name, permitted, items, *, version=1):
            r = next(x for x in items if x["id"] == "source" and x["version"] == version)
            start = len(r["text"].partition(verb)[0].encode("utf-16-le")) // 2
            return dict(name=name, kind=kind, permitted=permitted, rows=items+[end],
                        ref=["source", version], span=[start, start+len(verb)])

        for label, suffix in (("plain", ""), ("lf", "\n\n"), ("crlf", "\r\n\r\n"),
                              ("ideographic", "\n　"), ("line", "\u2028\u2029"),
                              ("dots", "……"), ("emoji", "🌼")):
            item = dict(target, text=text+suffix)
            yield make(label+"-live", True, [item, neutral])
            yield make(label+"-reported", False, [item, caption])
        yield make("inner-quote", False, [dict(target, text="她喊“别动”，"+text), caption])
        yield make("old-tail-after-edit", False, [dict(target, text=text+"\n \n"), caption,
                                                   dict(neutral, version=2)])
        yield make("lost-caption", False, [target, caption, revoke("caption")])
        yield make("edited-credit", False, [target, caption, dict(neutral, version=2)])
        yield make("redelivered", False, [target, caption, target, caption])
        yield make("redelivered-after-edit", True, [target, caption, dict(target, version=2),
                                                    target, caption], version=2)
        yield make("no-target", False, [target, revoke("source"), target])
        yield make("neutral-lost", True, [target, neutral, revoke("caption")])
        yield make("gap-reported", False, [target, dict(caption, allow_context=False)])
        yield make("gap-benign", True, [target, dict(neutral, allow_context=False)])
        yield make("peer", True, [target, peer, caption])
        yield make("nested-reply", False, [target, peer, another, dict(caption, reply_to=["source", 1])])
        yield make("other-source", True, [target, another, dict(caption, reply_to=["aside", 1])])
        yield make("many", False, [target, another, dict(caption, text="以上几句都是他的原话。")])
        yield make("many-reply", True, [target, another, dict(caption, text="以上几句都是他的原话。",
                                                             reply_to=["aside", 1])])
        for count in (20, 50, 249):
            peers = [dict(peer, id=f"p{i}") for i in range(count)]
            opened = [row("quote", "他的便条：「"), *peers]
            yield make(f"open-{count}", False, [*opened, target])
            closed = [*opened, row("stop", "」")]
            yield make(f"closed-{count}", True, [*closed, target])
            yield make(f"revoked-close-{count}", False, [*closed, target, revoke("stop")])


def trial(case, mode):
    rows = deepcopy(case["rows"])
    decode = shadow.analyze_dialogue
    count = 0

    def instrument(*args, **kwargs):
        nonlocal count
        count += 1
        return decode(*args, **kwargs)

    with patch.object(shadow, "analyze_dialogue", instrument):
        start = process_time_ns()
        if mode == "live":
            session = report_journal.ReportSession(**OPTIONS)
            for i in range(1, len(rows)+1):
                out = session.begin(rows[:i], compare=True)
        elif mode == "cold":
            out = views56.build_journal(rows, **OPTIONS, compare=True)
        else:
            raise ValueError(mode)
        cost = process_time_ns()-start
    if rows != case["rows"] or not out["healthy"] or not out["authorized"] or out["selected"] != "candidate":
        raise ValueError("changed inputs or failed route")
    if out["pas"]["current"] != dict(speaker="A", text=rows[-1]["text"]):
        raise ValueError("changed current")
    if set(out["arms"]) != set(ARMS[1:]):
        raise ValueError("missing comparison")
    versions = {(r["id"], r["version"]): r for r in rows}
    latest = {}
    for key, version in versions:
        latest[key] = max(latest.get(key, 0), version)
    refs = []
    for item in out["sources"]:
        ref = (item["id"], item["version"]) if item else None
        if ref:
            record = versions[ref]
            if (latest[ref[0]] != ref[1] or record.get("withdrawn") or record["speaker"] != "A"
                    or not record["allow_context"] or item["speaker"] != "A"):
                raise ValueError("invalid source")
        refs.append(ref)
    target = tuple(case["ref"])
    def appears(events):
        return any(refs[e["predicate"][0]] == target and e["predicate"][1:] == case["span"]
                   for e in events)
    views = out["consumer_views"]
    final = dict(life=appears(views["life"]["events"]))
    if case["kind"] == "fear":
        final["emotion"] = appears(views["emotion"]["self_reports"])
    for arm, material in {"pas": out["pas"], **out["arms"]}.items():
        indices = [m["turn"] for m in material["context"]]
        if any(m["text"] != versions[refs[m["turn"]]]["text"] for m in material["context"]):
            raise ValueError("wrong material")
        if arm != "pas" and material["sources"] != [out["sources"][i] for i in indices]:
            raise ValueError("wrong arm source")
        if case["kind"] == "drink" and case["name"] != "inner-quote":
            final[arm] = any(refs[i] == target for i in indices)
    return dict(name=case["name"], kind=case["kind"], permitted=case["permitted"], decisions=final,
                links=out["report_links"], calls=count, version=out["engine_version"]), cost


def totals(records):
    stats = {}
    for row_ in records:
        for label, hit in row_["decisions"].items():
            tag = ("tp" if hit else "fn") if row_["permitted"] else ("fp" if hit else "tn")
            stats.setdefault(label, Counter())[tag] += 1
    return stats


def experiment():
    data = list(cases())
    files = [Path(__file__), *(Path(m.__file__) for m in (association, shadow, report_journal, report_scope, views56))]
    def inventory():
        return {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    original = inventory()
    result = dict(inputs=digest(data), files=original, modes={})
    for mode in ("live", "cold"):
        records, ticks = zip(*(trial(case, mode) for case in data))
        costs = [round(sorted(ticks)[ceil(q*len(ticks))-1]/1e6, 3) for q in (.5,.95,.99)]
        result["modes"][mode] = dict(projections=records, totals=totals(records), cpu_ms=costs,
                                     per_s=round(len(ticks)*1e9/sum(ticks), 3),
                                     calls=sum(r["calls"] for r in records), generated=0)
    if inventory() != original:
        raise ValueError("source changed")
    return result | dict(peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(experiment(), sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2))
