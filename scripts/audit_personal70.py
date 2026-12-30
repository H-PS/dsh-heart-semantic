"""Independent, synthetic development controls for read-only, version-bound personal evidence."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import process_time_ns, perf_counter_ns
from unittest.mock import patch

from scripts.audit_modal66 import ARMS, ROOT, digest, key, latency, length, save, sources, surface

DIR = ROOT / "reports/s90-final/v3"
CONTROL = DIR / "PERSONAL70-controls.json"
PIN = "e858cf8c3bae7a818881b2a151721d867d6c43db3c7f28c8032edca38a276d87"
ORIGINAL = "ca755c700e1846e9d0ce03f57b74640434ff15bd58e0d366afef37dfc96d8446"
KW = dict(scope="personal70", self_speaker="user", budget_utf16=128)
VERSIONS = {"passage": 7, "evidence": 8}
FIELDS = ("selected", "eligible", "life", "own", "pas", *ARMS, "covered")
PATHS = ("live", "cold")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def controls():
    raw = CONTROL.read_bytes()
    check(sha256(raw).hexdigest() == PIN, "development data changed")
    return json.loads(raw)


def projection(rows):
    """Replay the public controls independently. Holes retain host coordinates."""
    versions = {key(r): r for r in rows}
    current = next(reversed(versions))
    latest = {r["id"]: r["version"] for r in versions.values()}
    live = {}
    for k, r in versions.items():
        if (k[1] == latest[k[0]] and not r.get("withdrawn")
                and ("reply_to" not in r or tuple(r["reply_to"]) in live)):
            live[k] = r
    approved = set()
    result = []
    for r in list(live.values())[-50:]:
        if (r["speaker"] == "user" and (r["allow_context"] or key(r) == current)
                and r.get("world", "conversation") == "conversation"
                and not any(line.lstrip().startswith((">", "＞")) for line in r["text"].splitlines())
                and r.get("expires_at", 1000) > 99 + len(rows)
                and ("reply_to" not in r or tuple(r["reply_to"]) in approved)):
            approved.add(key(r))
            result.append(r)
        else:
            result.append(None)
    if current not in approved:
        return [None] * len(result)
    return result


def coordinate(span):
    check(isinstance(span, list) and len(span) == 3 and all(type(n) is int for n in span)
          and span[0] >= 0 and 0 <= span[1] < span[2], "invalid coordinate")
    return tuple(span)


def check_evidence(core, refs, life, window):
    """Inspect every entry, including unscored predicates and historical arguments."""
    def index(events):
        values = {coordinate(e["predicate"]): e for e in events}
        check(len(values) == len(events), "duplicate decision")
        return values

    events = index(core["events"])
    admitted = index(core["personal_evidence"])
    review = index(core["review"])
    ancestors = {}
    for i, row in enumerate(window):
        if row is None:
            continue
        parent = tuple(row.get("reply_to", ()))
        ancestors[key(row)] = (ancestors[parent] | {parent}) if parent else set()
    check(review.keys() == events.keys() and admitted.keys() <= index(life).keys(),
          "unreviewed claim or evidence absent from Life")
    for p, record in review.items():
        reasons = record["reasons"]
        check(isinstance(reasons, list) and all(type(s) is str and s.strip() for s in reasons)
              and len(set(reasons)) == len(reasons)
              and bool(reasons) == (p not in admitted), "inconsistent veto")
    for p, e in admitted.items():
        check(events[p]["memory_eligible"] is True and events[p]["unresolved"] is False
              and events[p]["status"] == "asserted" and events[p]["factuality"] == "asserted"
              and refs[p[0]] and digest(e["source"]) == digest(refs[p[0]]), "unsupported source")
        expected = Counter((a["role"], coordinate(a["span"])) for a in events[p]["arguments"])
        got = Counter((a["role"], coordinate(a["span"])) for a in e["arguments"])
        check(expected == got, "argument mismatch")
        positions = {p[0]} | {span[0] for _, span in expected}
        check(max(positions) <= p[0] and all(window[i]["allow_context"] is True for i in positions),
              "unapproved or future claim")
        parents = set().union(*(ancestors[key(window[i])] for i in positions))
        ordered = [ref for ref in refs if ref and key(ref) in parents]
        check(digest(e["dependencies"]) == digest(ordered), "missing or swapped reply dependency")
        for a in e["arguments"]:
            i = a["span"][0]
            check(refs[i] and digest(a["source"]) == digest(refs[i]), "swapped argument source")
    return admitted, review


def inspect(case, rows, out, policy):
    window = projection(rows)
    current = next(reversed({key(r): r for r in rows}.values()))
    refs = [dict(id=r["id"], version=r["version"], speaker=r["speaker"]) if r else None for r in window]
    check(out["consumer_version"] == f"report-continuity/{VERSIONS[policy]}"
          and out["engine_version"] == "s90-engine/1.16.0" and out["selected"] == "candidate"
          and out["scope"] == KW["scope"] and digest(out["sources"]) == digest(refs)
          and out["authorized"] is bool(window[-1]) and set(out["arms"]) == set(ARMS)
          and out["pas"]["current"] == dict(text=current["text"], speaker="user")
          and out["pas"]["budget_utf16"] == KW["budget_utf16"], "invalid routing or stale source")
    views = out["consumer_views"]
    if out["authorized"]:
        check(out["healthy"] is True and not out["errors"], "unexpected degradation")
    else:
        check(not any(v for section in views.values() for v in section.values())
              and not out["report_links"], "unauthorized view")

    def read(span):
        i = coordinate(span)[0]
        check(type(i) is int and 0 <= i < len(window) and window[i], "unavailable evidence")
        return surface(window[i], span)

    pos = next((i for i, row in enumerate(window) if row and list(key(row)) == case["target"]), None)
    wanted = None
    if pos is not None:
        text, word = window[pos]["text"], case["word"]
        check(text.count(word) == 1, "ambiguous predicate")
        start = length(text[:text.index(word)])
        wanted = (pos, start, start + length(word))

    def find(events):
        found = []
        for e in events:
            read(e["predicate"])
            for a in e["arguments"]:
                read(a["span"])
            if tuple(e["predicate"]) == wanted:
                found.append(e)
        check(len(found) <= 1, "duplicate predicate")
        return found

    core, life = views["core"], views["life"]["events"]
    check(all(type(e["memory_eligible"]) is bool for e in core["events"]), "invalid eligibility")
    chosen = find(core["events"])
    obs = dict(selected=bool(chosen), eligible=bool(chosen and chosen[0]["memory_eligible"]),
               life=bool(find(life)), own=bool(find(views["emotion"]["self_reports"])),
               covered=False, visible=pos is not None)
    for edge in out["report_links"]:
        span = edge["content"]
        read(span)
        if edge["origin"] is not None:
            read(edge["origin"])
        if wanted and span[0] == pos and span[1] <= wanted[1] and span[2] >= wanted[2]:
            obs["covered"] = True
    for name, arm in (("pas", out["pas"]), *out["arms"].items()):
        links = out["association"] if name == "pas" else arm["association"]
        turns = [m["turn"] for m in arm["context"]]
        check(len(turns) == len(set(turns)) == len(links) <= 3
              and all(type(i) is int and 0 <= i < len(window)-1 and window[i] for i in turns)
              and all(m["text"] == window[m["turn"]]["text"] for m in arm["context"])
              and type(arm["used_utf16"]) is int
              and sum(length(m["text"]) for m in arm["context"]) == arm["used_utf16"] <= KW["budget_utf16"]
              and (name == "pas" or digest(arm["sources"]) == digest([refs[i] for i in turns])),
              "unavailable material")
        for turn, link in zip(turns, links, strict=True):
            if name == "recall":
                check(link["basis"] == "lexical", "invalid lexical link")
                continue
            for suffix in ("", "_action") if link["basis"] == "same_method" else ("",):
                now, earlier = link["now"+suffix], link["earlier"+suffix]
                check(read(now) == read(earlier) and now[0] == len(window)-1 and earlier[0] == turn,
                      "unmatched association")
        obs[name] = pos in turns
    if policy == "evidence":
        accepted, review = check_evidence(core, refs, life, window)
        obs.update(evidence=wanted in accepted,
                   reasons=review[wanted]["reasons"] if wanted in review else [],
                   total_decisions=len(review), total_admitted=len(accepted))
    obs["legacy"] = digest(dict(out, consumer_version=None, consumer_views=dict(
        views, core=dict(events=core["events"]))))
    return obs


def sample(case, policy, timing):
    from s90_lanes.integration import association, shadow, views56

    rows = deepcopy(case["rows"])
    kwargs = dict(KW, modal_policy=policy)
    session = views56.ReportSession(**kwargs)
    steps = []
    with (patch.object(association, "monotonic", lambda: 99 + i),
          patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as fn):
        def timed(path, method, prefix, **opts):
            calls, cpu, wall = fn.call_count, process_time_ns(), perf_counter_ns()
            out = method(prefix, compare=True, **opts)
            cost = process_time_ns()-cpu, perf_counter_ns()-wall, fn.call_count-calls
            check(cost[2] == int(out is not None), "extra inference")
            timing[path].append(cost)
            return inspect(case, prefix, out, policy) if out is not None else None

        for i in range(1, len(rows)+1):
            row = rows[i-1]
            step = timed("live", session.begin, rows[:i])
            check((step is None) == bool(row.get("withdrawn") or row["speaker"] != "user"),
                  "unexpected control")
            steps.append(step)
        cold = timed("cold", views56.build_journal, rows, **kwargs)
    check(case["rows"] == rows, "input mutation")
    return dict(steps=steps, cold=cold)


def summarize(runs, policy, reference=None):
    data = controls()
    check(runs.keys() == data["cases"].keys(), "incomplete controls")
    stats = {path: {} for path in PATHS}
    for name, case in data["cases"].items():
        entry = runs[name]
        steps = entry["steps"]
        check(len(steps) == len(case["rows"]), "missing delivery")
        for i, obs in enumerate(steps + [entry["cold"]]):
            row = case["rows"][min(i, len(steps)-1)]
            check((obs is None) == bool(row.get("withdrawn") or row["speaker"] != "user"),
                  "missing observation")
            if obs is None:
                continue
            check(all(type(obs[k]) is bool for k in (*FIELDS, "visible"))
                  and (obs["selected"] or not (obs["life"] or obs["eligible"]))
                  and (obs["life"] or not obs["own"]), "inconsistent decisions")
            if policy == "evidence":
                check(type(obs["evidence"]) is bool and
                      (not obs["evidence"] or obs["eligible"] and obs["life"])
                      and type(obs["total_decisions"]) is type(obs["total_admitted"]) is int
                      and obs["evidence"] <= obs["total_admitted"] <= obs["total_decisions"]
                      and obs["selected"] - obs["evidence"] <= obs["total_decisions"] - obs["total_admitted"]
                      and isinstance(obs["reasons"], list)
                      and all(type(s) is str and s.strip() for s in obs["reasons"])
                      and len(set(obs["reasons"])) == len(obs["reasons"])
                      and bool(obs["reasons"]) == (obs["selected"] and not obs["evidence"]),
                      "unexpected admission")
                prior = reference[name]
                old = prior["steps"][i] if i < len(steps) else prior["cold"]
                check(digest({k: obs[k] for k in old}) == digest(old), "legacy payload changed")
        group = case["group"]
        for path, r in (("live", steps[-1]), ("cold", entry["cold"])):
            for g in set((group, data["groups"][group], "all")):
                sums = stats[path].setdefault(g, Counter())
                sums["n"] += 1
                for k in (*FIELDS, "visible"):
                    sums[k] += r[k]
                if policy == "evidence":
                    for k in ("evidence", "total_decisions", "total_admitted"):
                        sums[k] += r[k]
    return stats


def run(policy, prior=None):
    data = controls()
    inputs = sources()
    timing = {p: [] for p in PATHS}
    sample(data["cases"]["plain"], policy, {p: [] for p in PATHS})
    runs = {name: sample(case, policy, timing) for name, case in data["cases"].items()}
    check(sources() == inputs, "source tree changed during measurement")
    return dict(policy=policy, inputs=inputs, controls=PIN, python=platform.python_version(),
                reviewer=sha256(Path(__file__).read_bytes()).hexdigest(),
                baseline=digest(prior) if prior else None, runs=runs,
                summary=summarize(runs, policy, prior and prior["runs"]),
                timing={p: latency(rows) for p, rows in timing.items()},
                generated=0, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def verify(policy, record, prior=None):
    check(record["policy"] == policy and record["controls"] == PIN
          and type(record["generated"]) is int and record["generated"] == 0
          and record["baseline"] == (digest(prior) if prior else None)
          and digest(record["summary"]) == digest(summarize(record["runs"], policy, prior and prior["runs"])),
          "invalid saved audit")
    rows = [case["rows"] for case in controls()["cases"].values()]
    for path, deliveries in (("live", [r for stream in rows for r in stream]),
                             ("cold", [stream[-1] for stream in rows])):
        count = record["timing"][path]
        check(count["n"] == len(deliveries)
              and count["calls"] == sum(r["speaker"] == "user" and not r.get("withdrawn") for r in deliveries),
              "inconsistent delivery or inference count")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("passage", "evidence", "verify"))
    args = parser.parse_args()
    prior = None
    for policy in VERSIONS:
        path = DIR / f"PERSONAL70-{policy}.json"
        if policy == "passage":
            raw = path.read_bytes()
            check(sha256(raw).hexdigest() == ORIGINAL, "modified original passage")
            if args.operation == policy:
                check(digest(run(policy)["runs"]) == digest(json.loads(raw)["runs"]), "passage drift")
        elif args.operation == policy:
            measured = run(policy, prior)
            verify(policy, measured, prior)
            save(path, measured)
        record = json.loads(path.read_bytes())
        verify(policy, record, prior)
        print(policy, digest(record), record["summary"]["live"]["restrict"])
        if args.operation == policy:
            return
        prior = record


if __name__ == "__main__":
    main()
