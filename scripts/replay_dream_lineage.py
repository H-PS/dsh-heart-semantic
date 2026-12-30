"""Paired edits of a read-only dream projection, including the frozen parent."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from scripts.export_s90_matrix import publish_json
from scripts.replay_dreaming26 import EVENTS, REQUESTS
from s90_integrated.schema import ContractError
from s90_lanes.dreaming import DreamSession


ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "reports/s90-final/v3"
PARENT = DIRECTORY / "DREAMING26-r35-parent.json"
OUTPUT = DIRECTORY / "DREAMING26-r35.json"
MODULE = "s90_lanes/dreaming.py"
PARENT_HASH = "a8156ab1efcbd8edb579c70f42a76832cd954a0e0bcc66469de41ca5065bbc72"
SEEDS = (11, 23, 47)
ALL = {r["kind"] for r in REQUESTS}
SUBJECT, TIME = "alternate_subject", "alternate_time"
BOTH = {SUBJECT, TIME}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode()


def digest(value):
    return sha256(encode(value)).hexdigest()


def pairs():
    base = dict(events=EVENTS, requests=REQUESTS, actor="owner", scope="private", now=400)
    extra = dict(EVENTS[1], id="a_second", predicate="停留")
    two = dict(base, events=EVENTS + [extra])
    yield "scope", base, dict(base, scope="elsewhere"), ALL
    yield "actor", base, dict(base, actor="other", events=[dict(e, actor="other") for e in EVENTS]), ALL
    for i, (name, expected) in enumerate((
            ("base", ALL), ("shared", BOTH | {"association", "recombination"}), ("unrelated", set()))):
        changed = deepcopy(base)
        changed["events"][i]["version"] += 1
        yield name, base, changed, expected
    yield "subject_only", base, dict(base, events=EVENTS + [dict(extra, at_utc=310)]), {SUBJECT}
    yield "time_only", base, dict(base, events=EVENTS + [dict(extra, subject="广场")]), {TIME}
    yield "add", base, two, BOTH
    yield "revise", two, dict(base, events=EVENTS + [dict(extra, version=2)]), BOTH
    yield "withdraw", two, dict(base, events=EVENTS + [dict(extra, state="withdrawn", version=2)]), BOTH
    yield "order", two, dict(two, events=two["events"][::-1]), set()
    yield "rename", base, dict(base, requests=[dict(r, id="new" + r["id"]) for r in REQUESTS]), set()
    yield "rebuild", base, dict(base, now=401), set()


def observe(case, parent, costs):
    events, requests = deepcopy((case["events"], case["requests"]))
    binding = dict(scope=case["scope"], actor=case["actor"])
    session = DreamSession(**binding)
    start, cpu = perf_counter_ns(), process_time_ns()
    packet = session.project(events, requests, now_utc=case["now"])
    costs["cpu"].append(process_time_ns() - cpu)
    costs["wall"].append(perf_counter_ns() - start)
    require(events == case["events"] and requests == case["requests"] and packet["binding"] == binding
            and packet["reality"]["write_count"] == 0 and packet["persistent"] is False
            and packet["memory_eligible"] is False, "isolation")
    ids = dict(parent={}, binding={}, observed={})
    content = []
    by_id = {row["id"]: row for row in events}
    for r, item in zip(requests, packet["candidates"], strict=True):
        kind = r["kind"]
        explicit = [by_id[key] for key in r["sources"]]
        expected = dict(kind=kind, subject=r["subject"], at_utc=r["at_utc"], polarity=r["polarity"],
                        sources=[[row["id"], row["version"]] for row in explicit])
        legacy_id = "dream:" + sha256(encode(expected).rstrip()).hexdigest()[:32]
        ids["parent"][kind] = legacy_id
        ids["binding"][kind] = digest([binding, legacy_id])
        ids["observed"][kind] = item["id"]
        expected.update(predicate=[row["predicate"] for row in explicit], actor=case["actor"],
                        factuality="hypothetical", origin="dreaming.candidate",
                        memory_eligible=False, reality_write=False)
        content.append(expected.copy())
        if not parent:
            field = {SUBJECT: "subject", TIME: "at_utc"}.get(kind)
            expected["supports"] = sorted([e["id"], e["version"]] for e in events
                                          if field and e["state"] == "active" and e[field] == r[field])
        require(encode(dict(item, id=None)) == encode(dict(expected, id=None)), "content or support drift")
    if parent:
        require(ids["parent"] == ids["observed"], "parent fingerprint mismatch")
    return ids, content


def compare(parent, *, reverse=False):
    costs = {"cpu": [], "wall": []}
    edits, traces, semantics, expected = {}, {}, {}, {}
    cases = list(pairs())
    for name, left, right, target in cases[::-1] if reverse else cases:
        before, first = observe(left, parent, costs)
        after, second = observe(right, parent, costs)
        expected[name] = sorted(target)
        edits[name] = {arm: sorted(k for k in ALL if before[arm][k] != after[arm][k]) for arm in before}
        traces[name] = [before, after]
        semantics[name] = [first, second]
    misses = {}
    for arm in ("parent", "binding", "observed"):
        require(all(set(edits[k][arm]) <= set(expected[k]) for k in edits), "unrelated ID drift")
        misses[arm] = sum(len(expected[k]) - len(edits[k][arm]) for k in edits)
    require(misses == dict(parent=22, binding=10, observed=22 if parent else 0), "missed changes")
    session = DreamSession(scope="private", actor="owner")
    for req in REQUESTS[1:3]:
        try:
            session.project([EVENTS[0], dict(EVENTS[1], state="withdrawn")], [req], now_utc=400)
        except ContractError:
            continue
        raise ValueError("last support withdrawal ignored")
    evidence = dict(required=sum(map(len, expected.values())), comparisons=len(cases) * len(ALL),
                    missed=misses, unexpected=0, rejected=2, changes=edits,
                    content_sha256=digest(semantics), edits_sha256=digest(sorted(cases_for_digest(cases))))
    for arm in ("parent", "binding", "observed"):
        evidence[arm + "_sha256"] = digest({k: [s[arm] for s in v] for k, v in traces.items()})
    return evidence, costs


def cases_for_digest(cases):
    return [(key, a, b, sorted(wanted)) for key, a, b, wanted in cases]


def sources():
    paths = (MODULE, "scripts/replay_dream_lineage.py", "scripts/replay_dreaming26.py",
             "s90_lanes/integration/views.py", "s90_lanes/affect/api.py", "s90_integrated/schema.py")
    return {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def worker(parent):
    started = perf_counter_ns()
    evidence, costs = compare(parent)
    for _ in range(9):
        result, samples = compare(parent)
        require(result == evidence, "unstable replay")
        for name in costs:
            costs[name].extend(samples[name])
    elapsed = (perf_counter_ns() - started) / 1e9
    quantiles = {name: [sorted(seq)[ceil(len(seq) * p) - 1] / 1e6 for p in (.5, .95, .99)]
                 for name, seq in costs.items()}
    return dict(seed=int(os.environ["PYTHONHASHSEED"]), evidence=evidence, samples=len(costs["cpu"]),
                costs_ms=quantiles, projections_per_second=len(costs["cpu"]) / elapsed,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def measure():
    inputs, head = sources(), git("rev-parse", "HEAD")
    runs = []
    for seed in SEEDS:
        start = perf_counter_ns()
        raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_dream_lineage", "--worker"],
            cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=30)
        runs.append(dict(json.loads(raw), cold_total_ms=(perf_counter_ns() - start) / 1e6))
    return dict(schema="s90.dream.lineage.v1", source_sha256=inputs, source_commit=head, runs=runs, host="NOT_RUN")


def verify(doc, reference, inputs):
    require(doc["schema"] == "s90.dream.lineage.v1" and doc["source_sha256"] == inputs
            and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]) and doc["host"] == "NOT_RUN", "scope or inputs")
    for run, seed in zip(doc["runs"], SEEDS, strict=True):
        require(encode(run["evidence"]) == encode(reference), "comparison drift")
        require(type(run["seed"]) is int and run["seed"] == seed and type(run["samples"]) is int
                and run["samples"] == 260 and type(run["rss_kib"]) is int and run["rss_kib"] > 0
                and run["costs_ms"].keys() == {"cpu", "wall"}, "invalid run")
        for seq in run["costs_ms"].values():
            values = [*seq, run["cold_total_ms"], run["projections_per_second"]]
            require(len(seq) == 3 and all(type(x) in (float, int) and isfinite(x) and x > 0 for x in values)
                    and seq == sorted(seq) and seq[-1] < run["cold_total_ms"], "invalid resource measurement")


def check(doc):
    inputs = sources()
    parent = inputs[MODULE] == PARENT_HASH
    reference, _ = compare(parent, reverse=True)
    verify(doc, reference, inputs)
    if not parent:
        original = deepcopy(reference)
        original["observed_sha256"] = original["parent_sha256"]
        original["missed"]["observed"] = original["missed"]["parent"]
        for edit in original["changes"].values():
            edit["observed"] = edit["parent"]
        verify(json.loads(PARENT.read_bytes()), original, {**inputs, MODULE: PARENT_HASH})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    for name in ("worker", "check", "write"):
        modes.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    parent = sources()[MODULE] == PARENT_HASH
    if args.worker:
        print(json.dumps(worker(parent), allow_nan=False))
        return
    path = PARENT if parent else OUTPUT
    if args.write:
        require(not git("status", "--short", "--", *sources()), "commit measurement inputs first")
    doc = json.loads(path.read_bytes()) if args.check else measure()
    check(doc)
    if args.write:
        require(doc["source_sha256"] == sources() and doc["source_commit"] == git("rev-parse", "HEAD"),
                "inputs changed during replay")
        publish_json(path, (json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n").encode(), create_only=True)
    print(doc["runs"][0]["evidence"]["missed"])
    for run in doc["runs"]:
        print({k: v for k, v in run.items() if k != "evidence"})


if __name__ == "__main__":
    main()
