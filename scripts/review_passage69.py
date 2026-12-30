"""Paired, public development review of message-level personal material controls."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts.audit_modal66 import ROOT, digest, latency, length, save, sources, surface

DIR = ROOT / "reports/s90-final/v3"
CONTROLS = DIR / "PASSAGE69-controls.json"
CONTROL_SHA = "e4e1724884bbbf45b1880b5be52117f7f930ea3037bb1d5bf9be9e51558466b8"
PIN = DIR / "PASSAGE69-freeze.json"
OUTPUT = DIR / "PASSAGE69-results.json"
POLICY = dict(local=5, journal=6, passage=7)
FIELDS = ("life", "pas", "recall", "shadow", "bounded")
PATHS = ("live", "cold")
HIDDEN_REASONS = ("prior_restriction", "continuity_unknown", "caption_unavailable")
KW = dict(scope="passage69", self_speaker="user", budget_utf16=256)


def check(test, error):
    if not test:
        raise ValueError(error)


def controls():
    raw = CONTROLS.read_bytes()
    check(sha256(raw).hexdigest() == CONTROL_SHA, "development controls changed")
    document = json.loads(raw)
    check(document["arms"] == list(POLICY), "policy mismatch")
    return document


def pin():
    controls()
    return dict(files=sources(), python=sys.version, controls=CONTROL_SHA,
                reviewer=sha256(Path(__file__).read_bytes()).hexdigest(),
                tests=sha256((ROOT / "scripts/test_review_passage69.py").read_bytes()).hexdigest())


def visible(rows):
    """Reconstruct official positions independently for these short unique journals."""
    versions = {r["id"]: r["version"] for r in rows}
    known, allowed, result = set(), set(), []
    for row in rows:
        key = row["id"], row["version"]
        parent = tuple(row.get("reply_to", ()))
        if (key[1] != versions[key[0]] or row.get("withdrawn")
                or parent and parent not in known):
            continue
        known.add(key)
        if (row["speaker"] == "user" and row["allow_context"]
                and row.get("expires_at", 1000) > 99 + len(rows)
                and (not parent or parent in allowed)):
            allowed.add(key)
            result.append(row)
        else:
            result.append(None)
    check(len(result) <= 50, "unexpected window truncation")
    return result


def target(case, window):
    matches = [(i, r) for i, r in enumerate(window)
               if r and (r["id"], r["version"]) == ("t", case["target_version"])]
    check(len(matches) == 1, "missing versioned target")
    i, row = matches[0]
    text = row["text"]
    word = case["word"]
    check(text.count(case["clause"]) == 1 and text.count(word) == 1, "ambiguous anchor")
    start = length(text[:text.index(word)])
    return [i, start, start + length(word)]


def link_status(case, window, edge):
    """Recompute the label from the pinned public journal even on offline replay."""
    def read(span):
        i = span[0]
        check(type(i) is int and 0 <= i < len(window) and window[i], "hidden source")
        return surface(window[i], span)

    wanted = target(case, window)
    span, src = edge["content"], edge["origin"]
    content = read(span)
    check(span[0] == wanted[0] and span[1] <= wanted[1] and wanted[2] <= span[2],
          "target outside evidence")
    if src is None:
        check(edge["reason"] in HIDDEN_REASONS, "unattributed restriction")
        return "hidden"
    cue = read(src)
    row = window[src[0]]
    direction = "modal_forward" if src[0] < span[0] else "modal_backward"
    exact = (row["id"] == "c" and row["version"] == 1 and case["cue"] == cue
             and case["clause"] in content and edge["reason"] == direction)
    return "matched" if exact else "other"


def inspect(case, out, policy):
    rows = case["rows"]
    window = visible(rows)
    refs = [{k: r[k] for k in ("id", "version", "speaker")} if r else None for r in window]
    check(out["selected"] == "candidate" and out["healthy"] and out["authorized"] and not out["errors"]
          and out["scope"] == KW["scope"] and out["engine_version"] == "s90-engine/1.16.0"
          and out["consumer_version"] == f"report-continuity/{POLICY[policy]}"
          and digest(out["sources"]) == digest(refs) and set(out["arms"]) == set(FIELDS[2:])
          and out["pas"]["current"] == dict(speaker="user", text=rows[-1]["text"])
          and out["pas"]["budget_utf16"] == KW["budget_utf16"], "route, message or identity drift")
    wanted = target(case, window)

    def source(i):
        check(type(i) is int and 0 <= i < len(window) and window[i], "hidden source")
        return window[i]

    def read(span):
        return surface(source(span[0]), span)

    def selected(events):
        found = []
        for event in events:
            read(event["predicate"])
            for arg in event["arguments"]:
                read(arg["span"])
            if event["predicate"] == wanted:
                found.append(event)
        check(len(found) <= 1, "duplicate predicate")
        return found

    views = out["consumer_views"]
    claims = selected(views["core"]["events"])
    life = selected(views["life"]["events"])
    check(not life or claims, "personal event lacks underlying claim")
    check(not claims or type(claims[0]["memory_eligible"]) is bool, "non-boolean claim")
    obs = dict(core=digest(views["core"]), selected=bool(claims), life=bool(life),
               eligible=bool(claims and claims[0]["memory_eligible"]), links=[])
    for edge in out["report_links"]:
        span, src = edge["content"], edge["origin"]
        read(span)
        if src is None:
            check(edge["reason"] in HIDDEN_REASONS, "unattributed restriction")
        else:
            read(src)
        if span[0] == wanted[0] and span[1] <= wanted[1] and wanted[2] <= span[2]:
            obs["links"].append(dict(edge, status=link_status(case, window, edge)))
    for name, arm in (("pas", out["pas"]), *out["arms"].items()):
        links = out["association"] if name == "pas" else arm["association"]
        turns = [m["turn"] for m in arm["context"]]
        check(len(set(turns)) == len(turns) == len(links) <= 3
              and len(window)-1 not in turns
              and all(m["text"] == source(m["turn"])["text"] for m in arm["context"])
              and type(arm["used_utf16"]) is int
              and sum(length(m["text"]) for m in arm["context"]) == arm["used_utf16"]
              and arm["used_utf16"] <= KW["budget_utf16"]
              and (name == "pas" or digest(arm["sources"]) == digest([refs[i] for i in turns])),
              "material or cost drift")
        for i, link in zip(turns, links):
            if name == "recall":
                check(link["basis"] == "lexical", "unexpected recall")
            else:
                check(link["earlier"][0] == i and link["now"][0] == len(window)-1
                      and read(link["earlier"]) == read(link["now"]), "association source drift")
        obs[name] = wanted[0] in turns
    return obs


def sample(case, policy, metrics):
    from s90_lanes.integration import association, shadow, views56

    rows = deepcopy(case["rows"])
    options = dict(KW, modal_policy=policy)
    session = views56.ReportSession(**options)
    with (patch.object(association, "monotonic", lambda: 99 + i),
          patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode):
        def timed(path, method, prefix, **kwargs):
            before, cpu, wall = decode.call_count, process_time_ns(), perf_counter_ns()
            out = method(prefix, compare=True, **kwargs)
            cost = process_time_ns() - cpu, perf_counter_ns() - wall, decode.call_count - before
            check(cost[2] == int(out is not None), "non-shared inference")
            metrics[path].append(cost)
            return out

        for i in range(1, len(rows)+1):
            current = rows[i-1]
            live = timed("live", session.begin, rows[:i])
            check((live is None) == (current["speaker"] != "user" or current.get("withdrawn", False)),
                  "missing delivery or unsolicited control")
        cold = timed("cold", views56.build_journal, rows, **options)
    check(rows == case["rows"], "journal mutated")
    check(live == cold or any(r["version"] > 1 or "expires_at" in r for r in rows), "unexplained replay drift")
    return dict(live=inspect(case, live, policy), cold=inspect(case, cold, policy))


def summarize(runs):
    document = controls()
    check(runs.keys() == document["cases"].keys(), "incomplete sample")
    stats = {}
    for name, case in document["cases"].items():
        window = visible(case["rows"])
        group = case["group"]
        goal = document["expectations"][group]
        check(set(runs[name]) == set(POLICY), "missing policy")
        for policy, results in runs[name].items():
            check(set(results) == set(PATHS), "missing path")
            for path, row in results.items():
                ref = runs[name]["local"][path]
                check(all(link_status(case, window, e) == e["status"] for e in row["links"]),
                      "evidence label drift")
                check(row["selected"] or not (row["life"] or row["eligible"]), "missing claim")
                check(row["core"] == ref["core"] and row["selected"] == ref["selected"]
                      and row["eligible"] == ref["eligible"], "same-engine claims changed")
                dst = stats.setdefault(path, {}).setdefault(policy, {})
                for label in (group, "all"):
                    counts = dst.setdefault(label, Counter())
                    counts["n"] += 1
                    for key in ("selected", "eligible", *FIELDS):
                        check(type(row[key]) is bool, "non-boolean outcome")
                        counts[key] += row[key]
                    for key in ("covered", "hidden", "matched"):
                        counts[key] += any(key == "covered" or e["status"] == key for e in row["links"])
                    if goal["diagnostic"] == "uncovered":
                        counts["unexpected_cover"] += bool(row["links"])
                    elif goal["diagnostic"] == "covered":
                        counts["expected_link"] += 1
                        counts["expected_match"] += any(e["status"] == "matched" for e in row["links"])
                    for key in FIELDS:
                        allowed = goal["allow_life"] if key == "life" else goal["allow_material"]
                        if allowed:
                            counts[key+"_available"] += ref[key]
                            counts[key+"_removed"] += ref[key] and not row[key]
                        else:
                            counts[key+"_risk"] += 1
                            counts[key+"_exposed"] += row[key]
    return stats


def run(frozen):
    check(pin() == frozen, "engine or review protocol changed before measurement")
    runs = {}
    metrics = {p: {m: [] for m in PATHS} for p in POLICY}
    cases = controls()["cases"]
    policies = list(POLICY)
    for p in policies:
        sample(next(iter(cases.values())), p, {m: [] for m in PATHS})
    for i, (name, case) in enumerate(cases.items()):
        j = i % len(policies)
        runs[name] = {p: sample(case, p, metrics[p]) for p in policies[j:] + policies[:j]}
    check(pin() == frozen, "engine or review protocol changed during measurement")
    timing = {p: {k: latency(v) for k, v in m.items()} for p, m in metrics.items()}
    return dict(pin=digest(frozen), runs=runs, summary=summarize(runs), timing=timing,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, generated=0)


def verify(frozen, record):
    check(frozen["controls"] == CONTROL_SHA and frozen["reviewer"] == sha256(Path(__file__).read_bytes()).hexdigest()
          and frozen["tests"] == sha256((ROOT / "scripts/test_review_passage69.py").read_bytes()).hexdigest()
          and frozen["files"]["scripts/audit_modal66.py"] == sha256((ROOT / "scripts/audit_modal66.py").read_bytes()).hexdigest()
          and record["pin"] == digest(frozen)
          and digest(summarize(record["runs"])) == digest(record["summary"]),
          "review inputs or summaries changed")
    cases = controls()["cases"]
    deliveries = [row for case in cases.values() for row in case["rows"]]
    calls = sum(r["speaker"] == "user" and not r.get("withdrawn") for r in deliveries)
    for policy in POLICY:
        for path, expected in (("live", (len(deliveries), calls)), ("cold", (len(cases), len(cases)))):
            profile = record["timing"][policy][path]
            check((profile["n"], profile["calls"]) == expected, "delivery or inference count drift")
    check(record["generated"] == 0, "unexpected generation")
    return digest(record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("freeze", "run", "verify"))
    op = parser.parse_args().operation
    if op == "freeze":
        save(PIN, pin())
    frozen = json.loads(PIN.read_bytes())
    if op == "freeze":
        print(digest(frozen))
        return
    if op == "run":
        save(OUTPUT, run(frozen))
    print(verify(frozen, json.loads(OUTPUT.read_bytes())))


if __name__ == "__main__":
    main()
