"""Measure the preregistered public transfer controls and recount them offline."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts.audit_modal66 import ARMS, ROOT, digest, key, latency, length, save, sources, surface
from scripts.audit_personal70 import DIR, check, check_evidence, coordinate, projection

PINS = {
    "controls.json": "e4816d632394ffb56a30f240dadf8442aa7e706a2a330f839fc98c174b5c0bdf",
    "protocol.md": "74b361432893779cc7b1324127da49c81b2ca35a277a93c7d0d47eba682998eb",
}
ARCHIVE = DIR / "TRANSFER71-results.json"
KW = dict(scope="transfer71", self_speaker="user", budget_utf16=128)
POLICIES = dict(evidence=8, qualified=9)
PATHS = ("live", "cold")
MATERIAL = ("pas", *ARMS)
VIEWS = ("life", "personal_evidence", *MATERIAL)


def controls():
    inputs = {}
    for name, pin in PINS.items():
        inputs[name] = (DIR / ("TRANSFER71-" + name)).read_bytes()
        check(sha256(inputs[name]).hexdigest() == pin, "changed preregistration")
    data = json.loads(inputs["controls.json"])
    check(data["policies"] == POLICIES and data["paths"] == list(PATHS)
          and all(data[k] == KW[k] for k in ("scope", "budget_utf16")), "wrong options")
    return data["cases"]


def manifest():
    files = sources()
    for path in (Path(__file__).resolve(), ROOT / "scripts/audit_personal70.py"):
        files[str(path.relative_to(ROOT))] = sha256(path.read_bytes()).hexdigest()
    return files


def inspect(rows, out, policy):
    """Check every visible delivery before projecting it. No target or label input."""
    window = projection(rows)
    refs = [dict(id=r["id"], version=r["version"], speaker=r["speaker"]) if r else None for r in window]
    pas = out["pas"]
    check(out["consumer_version"] == f"report-continuity/{POLICIES[policy]}"
          and out["selected"] == "candidate" and out["engine_version"] == "s90-engine/1.16.0"
          and out["scope"] == KW["scope"] and out["healthy"] is True and not out["errors"]
          and out["authorized"] is True and digest(out["sources"]) == digest(refs)
          and pas["current"] == dict(text=rows[-1]["text"], speaker="user")
          and pas["budget_utf16"] == KW["budget_utf16"] and set(out["arms"]) == set(ARMS),
          "wrong routing, current turn or source")
    views = out["consumer_views"]
    core, life = views["core"], views["life"]["events"]
    admitted, review = check_evidence(core, refs, life, window)
    events = {coordinate(e["predicate"]): e for e in core["events"]}

    def read(span):
        i = coordinate(span)[0]
        check(i < len(window) and window[i], "unavailable coordinate")
        return surface(window[i], span)

    for p, event in events.items():
        read(event["predicate"])
        for role in event["arguments"]:
            read(role["span"])
            check(role["span"][0] <= p[0], "future role")
    for event in life:
        check(digest(event) == digest(events[coordinate(event["predicate"])]), "Life event changed")
    material = {}
    for name, arm in (("pas", pas), *out["arms"].items()):
        turns = [r["turn"] for r in arm["context"]]
        links = out["association"] if name == "pas" else arm["association"]
        check(len(turns) == len(set(turns)) == len(links) <= 3
              and all(type(i) is int and 0 <= i < len(window)-1 and window[i] for i in turns)
              and [r["text"] for r in arm["context"]] == [window[i]["text"] for i in turns]
              and type(arm["used_utf16"]) is int
              and sum(length(window[i]["text"]) for i in turns) == arm["used_utf16"] <= KW["budget_utf16"]
              and (name == "pas" or digest(arm["sources"]) == digest([refs[i] for i in turns])),
              "invalid material")
        for i, link in zip(turns, links, strict=True):
            if name == "recall":
                check(link["basis"] == "lexical", "expected lexical recall")
                continue
            for suffix in ("", "_action") if link["basis"] == "same_method" else ("",):
                current, history = link["now" + suffix], link["earlier" + suffix]
                check(read(current) == read(history) and current[0] == len(window)-1 and history[0] == i,
                      "association does not bind the current and historical texts")
        material[name] = turns
    # Preserve only the coordinates and decision fields needed for offline counting.
    return dict(core=digest(core["events"]), links=out["report_links"], materials=material,
                life=[e["predicate"] for e in life], personal_evidence=[list(p) for p in admitted],
                decisions=[[list(p), e["memory_eligible"], review[p]["reasons"]] for p, e in events.items()])


def sample(rows, policy):
    from s90_lanes.integration import shadow, views56

    kwargs = dict(KW, modal_policy=policy)
    session = views56.ReportSession(**kwargs)
    calls = 0
    analyze = shadow.analyze_dialogue

    def trace(*args, **options):
        nonlocal calls
        calls += 1
        return analyze(*args, **options)

    def timed(method, prefix, **options):
        values = deepcopy(prefix)
        before = calls
        cpu, wall = process_time_ns(), perf_counter_ns()
        out = method(values, compare=True, **options)
        cost = [process_time_ns()-cpu, perf_counter_ns()-wall, calls-before]
        check(digest(values) == digest(prefix), "input mutated")
        return dict(cost=cost, view=None if out is None else inspect(prefix, out, policy))

    with patch.object(shadow, "analyze_dialogue", trace):
        live = [timed(session.begin, rows[:n]) for n in range(1, len(rows)+1)]
        cold = [timed(views56.build_journal, rows, **kwargs)]
    return dict(live=live, cold=cold)


def validate(rows, step):
    cpu, wall, calls = step["cost"]
    observed = rows[-1]["speaker"] == "user"
    view = step["view"]
    check(type(cpu) is type(wall) is type(calls) is int and min(cpu, wall) > 0
          and calls == int(observed) and (view is not None) == observed, "wrong calls or control")
    if not observed:
        return
    window = projection(rows)

    def span(s):
        i = coordinate(s)[0]
        check(i < len(window) and window[i], "invisible source")
        surface(window[i], s)
        return tuple(s)

    claims = {span(p): (eligible, reasons) for p, eligible, reasons in view["decisions"]}
    life = set(map(span, view["life"]))
    own = set(map(span, view["personal_evidence"]))
    check(len(claims) == len(view["decisions"]) and len(life) == len(view["life"])
          and len(own) == len(view["personal_evidence"]) and own <= life <= claims.keys(),
          "unbacked or repeated claim")
    for p, (eligible, reasons) in claims.items():
        check(type(eligible) is bool and (eligible or p not in own)
              and isinstance(reasons, list) and all(type(s) is str and s.strip() for s in reasons)
              and len(set(reasons)) == len(reasons) and bool(reasons) == (p not in own),
              "inconsistent admission")
    check(view["materials"].keys() == set(MATERIAL), "missing comparison")
    for turns in view["materials"].values():
        check(len(turns) == len(set(turns)) <= 3
              and all(type(i) is int and 0 <= i < len(window)-1 and window[i] for i in turns)
              and sum(length(window[i]["text"]) for i in turns) <= KW["budget_utf16"], "bad material sources")
    for edge in view["links"]:
        span(edge["content"])
        if edge["origin"] is not None:
            span(edge["origin"])


def endpoint(case, view):
    window = projection(case["rows"])
    i, = [i for i, row in enumerate(window) if row and list(key(row)) == case["target"]]
    text, word = window[i]["text"], case["word"]
    check(text.count(word) == 1, "ambiguous predicate")
    start = length(text[:text.index(word)])
    target = [i, start, start + length(word)]
    covered = any(t == i and a <= start and b >= target[-1] for t, a, b in
                  (edge["content"] for edge in view["links"]))
    selected = [ok for p, ok, _ in view["decisions"] if p == target]
    return dict(selected=bool(selected), eligible=any(selected), covered=covered,
                life=target in view["life"], personal_evidence=target in view["personal_evidence"],
                **{k: i in turns for k, turns in view["materials"].items()})


def compare(cases, endpoints):
    """Count the full paired table, retaining case names for each transition."""
    groups = {}
    for group in sorted({"all", *(c["group"] for c in cases.values())}):
        scoped = {n for n, c in cases.items() if group in ("all", c["group"])}
        result = groups[group] = {}
        for restricted, label in ((True, "restricted"), (False, "allowed")):
            names = {n for n in scoped if cases[n]["restrict"] is restricted}
            counts = result[label] = dict(n=len(names))
            for field in ("selected", "eligible", "covered", *VIEWS):
                before, after = [{n for n in names if endpoints[n][p][field]} for p in POLICIES]
                counts[field] = dict(evidence=len(before), qualified=len(after),
                                     removed=sorted(before-after), added=sorted(after-before))
            counts["missed_core"] = sorted(n for n in names if not endpoints[n]["evidence"]["selected"])
    return groups


def recount(runs):
    cases = controls()
    check(runs.keys() == cases.keys(), "incomplete case set")
    timing = {p: {m: [] for m in PATHS} for p in POLICIES}
    targets = {m: {} for m in PATHS}
    for name, case in cases.items():
        rows, pair = case["rows"], runs[name]
        check(pair.keys() == POLICIES.keys() and all(r.keys() == set(PATHS) for r in pair.values()),
              "missing policy or path")
        for path in PATHS:
            scores = targets[path][name] = {}
            reference = None
            for policy in POLICIES:
                steps = pair[policy][path]
                prefixes = range(1, len(rows)+1) if path == "live" else [len(rows)]
                check(len(steps) == len(prefixes), "missing delivery")
                for step, n in zip(steps, prefixes, strict=True):
                    validate(rows[:n], step)
                    timing[policy][path].append(step["cost"])
                core = [s["view"] and [s["view"]["core"], [d[:2] for d in s["view"]["decisions"]]]
                        for s in steps]
                check(reference is None or reference == core, "diagnostic core drift")
                reference = core
                scores[policy] = endpoint(case, steps[-1]["view"])
    return dict(summary={path: compare(cases, scores) for path, scores in targets.items()},
                timing={p: {m: latency(v) for m, v in paths.items()} for p, paths in timing.items()})


def run():
    cases, files = controls(), manifest()
    # Separate warmups on a synthetic journal outside the scored cases.
    warmup = [dict(scope=KW["scope"], id=str(n), version=1, text=text, speaker="user", allow_context=True)
              for n, text in enumerate(("我带了水。", "这事我不确定。", "我又带了水。"))]
    for policy in POLICIES:
        sample(warmup, policy)
    runs = {}
    for i, (name, case) in enumerate(cases.items()):
        order = list(POLICIES)[::(-1 if i % 2 else 1)]
        runs[name] = {p: sample(case["rows"], p) for p in order}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check(manifest() == files, "source changed during measurement")
    return dict(inputs=files, preregistration=PINS, python=platform.python_version(), peak_kib=peak,
                generated=0, runs=runs, **recount(runs))


def verify(record):
    check(record["preregistration"] == PINS and type(record["generated"]) is int
          and record["generated"] == 0 and type(record["peak_kib"]) is int and record["peak_kib"] > 0,
          "invalid metadata")
    actual = recount(record["runs"])
    check(all(digest(actual[k]) == digest(record[k]) for k in actual), "recount mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("measure", "verify"))
    args = parser.parse_args()
    if args.operation == "measure":
        check(not ARCHIVE.exists(), "preserve the recorded comparison")
        save(ARCHIVE, run())
    record = json.loads(ARCHIVE.read_bytes())
    verify(record)
    print("SHA-256", sha256(ARCHIVE.read_bytes()).hexdigest())
    for path in PATHS:
        print(path, json.dumps(record["summary"][path]["all"], ensure_ascii=False))
    print("timing", record["timing"], "peak KiB", record["peak_kib"])


if __name__ == "__main__":
    main()
