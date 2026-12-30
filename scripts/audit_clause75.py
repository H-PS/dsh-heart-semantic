"""One paired developmental audit of cross-message personal restrictions."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from platform import python_version
import resource
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts.audit_modal66 import ARMS, ROOT, digest, key, latency, length, save, sources, surface
from scripts.audit_personal70 import DIR, check, check_evidence, coordinate, projection
from scripts.audit_transfer71 import validate

PINS = {"controls.json": "1a5dc8009e2860aed2d5678823e7384a6c4487a5b1a269d1a0a521cdbe6abcab",
        "protocol.md": "86ffb6b576fe180a3e2644dd09d7e7f0ad862d266eea8498506e9d039df0646c"}
ARCHIVE = DIR / "CLAUSE75-results.json"
KW = dict(scope="clause75", self_speaker="user", budget_utf16=128)
VERSIONS = {"qualified": 9, "clausal": 10}
LABELS = ("restricted", "allowed")
PATHS = ("live", "cold")
VIEWS = ("life", "personal_evidence", "pas", *ARMS)
FIELDS = ("selected", "eligible", "covered", "cross", "local", *VIEWS)


def manifest():
    hashes = sources()
    for path in (Path(__file__).resolve(), ROOT / "scripts/audit_personal70.py",
                 ROOT / "scripts/audit_transfer71.py"):
        hashes[str(path.relative_to(ROOT))] = sha256(path.read_bytes()).hexdigest()
    return hashes


def expand(items):
    rows = []
    for mid, version, speaker, text, *reply in items:
        row = dict(id=mid, version=version, speaker=speaker, text=text, allow_context=True, scope=KW["scope"])
        if reply:
            row["reply_to"], = reply
        rows.append(row)
    return rows


def controls():
    blobs = {f: (DIR / ("CLAUSE75-" + f)).read_bytes() for f in PINS}
    check({f: sha256(raw).hexdigest() for f, raw in blobs.items()} == PINS, "preregistration changed")
    pairs = json.loads(blobs["controls.json"])
    result = {}
    for raw in pairs:
        name = raw["name"]
        sides = {k: expand(raw[k]) for k in LABELS}
        a, b = [[r for r in rows if list(key(r)) == raw["target"]] for rows in sides.values()]
        check(name not in result and len(a) == 1 and a == b and a[0]["text"].count(raw["word"]) == 1
              and sides["restricted"][-1] == sides["allowed"][-1], "invalid pair")
        result[name] = dict(raw, **sides)
    return result


def observe(rows, out, policy):
    """No scoring target or label is available here."""
    window = projection(rows)
    refs = [{k: r[k] for k in ("id", "version", "speaker")} if r else None for r in window]
    pas = out["pas"]
    check(out["consumer_version"] == f"report-continuity/{VERSIONS[policy]}" and out["selected"] == "candidate"
          and out["engine_version"] == "s90-engine/1.16.0" and out["scope"] == KW["scope"]
          and out["authorized"] is out["healthy"] is True and not out["errors"]
          and digest(out["sources"]) == digest(refs) and set(out["arms"]) == set(ARMS)
          and pas["current"] == {"speaker": "user", "text": rows[-1]["text"]}
          and pas["budget_utf16"] == KW["budget_utf16"], "wrong version, source or routing")
    views = out["consumer_views"]
    core, life = views["core"], views["life"]["events"]
    admitted, review = check_evidence(core, refs, life, window)
    diagnostics = {coordinate(e["predicate"]): e for e in core["events"]}

    def read(span):
        i = coordinate(span)[0]
        check(i < len(window) and window[i], "not live")
        return surface(window[i], span)

    for p, event in diagnostics.items():
        read(event["predicate"])
        for arg in event["arguments"]:
            read(arg["span"])
            check(arg["span"][0] <= p[0], "future argument")
    for event in life:
        check(digest(event) == digest(diagnostics[coordinate(event["predicate"])]), "Life content changed")

    material = {}
    for name, arm in (("pas", pas), *out["arms"].items()):
        turns = [entry["turn"] for entry in arm["context"]]
        links = out["association"] if name == "pas" else arm["association"]
        check(len(turns) == len(links) == len(set(turns)) <= 3
              and all(type(i) is int and 0 <= i < len(window)-1 and window[i] for i in turns)
              and [entry["text"] for entry in arm["context"]] == [window[i]["text"] for i in turns]
              and type(arm["used_utf16"]) is int
              and sum(length(window[i]["text"]) for i in turns) == arm["used_utf16"] <= KW["budget_utf16"]
              and (name == "pas" or digest(arm["sources"]) == digest([refs[i] for i in turns])),
              "unexpected context")
        for i, link in zip(turns, links, strict=True):
            if name == "recall":
                check(link["basis"] == "lexical", "non-lexical ordinary recall")
                continue
            for suffix in (("", "_action") if link["basis"] == "same_method" else ("",)):
                left, right = link["earlier"+suffix], link["now"+suffix]
                check(read(left) == read(right) and left[0] == i and right[0] == len(window)-1, "bad link")
        material[name] = turns
    return dict(core=digest(core["events"]), links=out["report_links"], materials=material,
                decisions=[[list(p), e["memory_eligible"], review[p]["reasons"]] for p, e in diagnostics.items()],
                life=[e["predicate"] for e in life], personal_evidence=list(map(list, admitted)))


def collect(rows, policy):
    from s90_lanes.integration import shadow, views56

    options = dict(KW, modal_policy=policy)
    session = views56.ReportSession(**options)
    calls = 0
    analyze = shadow.analyze_dialogue

    def traced(*args, **kwargs):
        nonlocal calls
        calls += 1
        return analyze(*args, **kwargs)

    def time_step(method, prefix, **kwargs):
        inputs = deepcopy(prefix)
        start, tick, before = process_time_ns(), perf_counter_ns(), calls
        out = method(inputs, compare=True, **kwargs)
        cost = [process_time_ns()-start, perf_counter_ns()-tick, calls-before]
        check(digest(prefix) == digest(inputs), "mutated deliveries")
        step = dict(cost=cost, view=observe(prefix, out, policy) if out is not None else None)
        validate(prefix, step)
        return step

    with patch.object(shadow, "analyze_dialogue", traced):
        return dict(live=[time_step(session.begin, rows[:n]) for n in range(1, len(rows)+1)],
                    cold=[time_step(views56.build_journal, rows, **options)])


def endpoint(case, label, view):
    window = projection(case[label])
    i, = [i for i, row in enumerate(window) if row and list(key(row)) == case["target"]]
    text, word = window[i]["text"], case["word"]
    start = length(text[:text.index(word)])
    target = [i, start, start+length(word)]
    hit = [ok for pred, ok, _ in view["decisions"] if pred == target]
    covering = [edge["origin"] for edge in view["links"] if edge["content"][0] == i
                and edge["content"][1] <= start and target[2] <= edge["content"][2]]
    return dict(selected=bool(hit), eligible=any(hit), covered=bool(covering),
                cross=any(o is not None and o[0] != i for o in covering),
                local=any(o is not None and o[0] == i for o in covering),
                life=target in view["life"], personal_evidence=target in view["personal_evidence"],
                **{k: i in turns for k, turns in view["materials"].items()})


def transition(before, after):
    return dict(qualified=len(before), clausal=len(after),
                added=sorted(after-before), removed=sorted(before-after))


def summarize(pairs, endpoints):
    summary = {}
    for group in sorted({"all", *(pair["group"] for pair in pairs.values())}):
        names = {n for n, c in pairs.items() if group in ("all", c["group"])}
        counts = summary[group] = dict(n=len(names), matched={})
        # No paired success credit when the diagnostic decoder missed or rejected either target.
        eligible = {n for n in names if all(endpoints[n][label]["qualified"]["eligible"] for label in LABELS)}
        counts["eligible_pairs"] = sorted(eligible)
        complete = {}
        for label in LABELS:
            values = counts[label] = {}
            for field in FIELDS:
                sets = [{n for n in names if endpoints[n][label][policy][field]} for policy in VERSIONS]
                values[field] = transition(*sets)
                if field in VIEWS:
                    if label == "restricted":
                        complete[field] = [eligible - selected for selected in sets]
                    else:
                        matched = [safe & kept for safe, kept in zip(complete[field], sets, strict=True)]
                        counts["matched"][field] = transition(*matched)
    return summary


def recount(runs):
    pairs = controls()
    check(runs.keys() == pairs.keys(), "missing pair")
    timing = {p: {path: [] for path in PATHS} for p in VERSIONS}
    scores = {path: {} for path in PATHS}
    for name, case in pairs.items():
        check(runs[name].keys() == set(LABELS), "missing side")
        for label in LABELS:
            rows, pair = case[label], runs[name][label]
            check(pair.keys() == VERSIONS.keys() and all(s.keys() == set(PATHS) for s in pair.values()),
                  "missing policy or path")
            for path in PATHS:
                endpoints = scores[path].setdefault(name, {})[label] = {}
                reference = None
                for policy in VERSIONS:
                    steps = pair[policy][path]
                    sizes = range(1, len(rows)+1) if path == "live" else [len(rows)]
                    check(len(steps) == len(sizes), "missing delivery")
                    for step, n in zip(steps, sizes, strict=True):
                        validate(rows[:n], step)
                        timing[policy][path].append(step["cost"])
                    core = [s["view"] and [s["view"]["core"], [d[:2] for d in s["view"]["decisions"]]]
                            for s in steps]
                    check(reference is None or core == reference, "core changed")
                    reference = core
                    endpoints[policy] = endpoint(case, label, steps[-1]["view"])
    return dict(summary={path: summarize(pairs, data) for path, data in scores.items()},
                timing={p: {k: latency(v) for k, v in paths.items()} for p, paths in timing.items()})


def measure():
    pairs, files = controls(), manifest()
    for p in VERSIONS:
        collect(expand([["w", 1, "user", "我买了白纸。"], ["v", 1, "user", "我又买了白纸。"]]), p)
    runs = {}
    for i, (name, case) in enumerate(pairs.items()):
        runs[name] = {}
        for j, label in enumerate(LABELS):
            order = list(VERSIONS)[::(-1 if (i+j) % 2 else 1)]
            runs[name][label] = {p: collect(case[label], p) for p in order}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    check(files == manifest(), "files changed during run")
    return dict(inputs=files, pins=PINS, python=python_version(), generated=0, peak_kib=peak,
                digest=digest(runs), runs=runs, **recount(runs))


def verify(record):
    check(record["pins"] == PINS and type(record["generated"]) is int and record["generated"] == 0
          and type(record["peak_kib"]) is int and record["peak_kib"] > 0
          and digest(record["runs"]) == record["digest"], "invalid header or observations")
    check(all(digest(v) == digest(record[k]) for k, v in recount(record["runs"]).items()), "recount mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("measure", "verify"))
    if parser.parse_args().operation == "measure":
        check(not ARCHIVE.exists(), "preserve the paired observations")
        save(ARCHIVE, measure())
    data = json.loads(ARCHIVE.read_bytes())
    verify(data)
    print("archive", sha256(ARCHIVE.read_bytes()).hexdigest())
    for path in PATHS:
        print(path, data["summary"][path]["all"])
    print(data["timing"], "peak KiB", data["peak_kib"])


if __name__ == "__main__":
    main()
