"""Paired offline replay for independent verification of Self Model experiences."""
import argparse
from collections import Counter
import json
from math import isfinite
import os
from pathlib import Path
import random
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.self_history import SelfHistory
from s90_lanes.self_origin import OriginHistory
from s90_lanes.test_self_origin import origins
from scripts import replay_self_history as base
from scripts.replay_self_history import BINDING, SEEDS, chain, digest, encoded, event, git, require

ROOT = Path(__file__).resolve().parents[1]
OUT = base.OUT.with_name("SELF-ORIGIN-r66.json")


class PrincipalOnly(OriginHistory):
    def _check_observations(self, rows, roots):
        pass


class LineageOnly(OriginHistory):
    def _check_principals(self, rows, principals):
        pass


ARMS = dict(parent=SelfHistory, principal=PrincipalOnly, lineage=LineageOnly,
            entry=OriginHistory, full=OriginHistory)
SCOPE = dict(schema="s90.self.origin.v1", host="NOT_RUN", generation_calls=0, external_effects=0,
             inputs="synthetic complete histories and trusted host mappings",
             parent="def134b", arms=list(ARMS), timed="independent controls, excluding host preparation")


def panel(smoke):
    cases = []

    def add(key, family, rows, *, alias=None, roots=None, expected=1, change=None):
        for cut in ((3,) if smoke else range(1, 5)):
            cases.append(dict(key=f"{key}/{cut}", family=family, now=rows[-1]["at_utc"],
                              pages=[rows[:cut], rows[cut:]], expected=expected,
                              alias=alias, roots=roots, change=change))

    resolved = chain()
    resolved[-1].update(outcome="unknown")
    resolved.append(dict(chain()[4], seq=6, at_utc=6, evidence="second"))
    add("independent", None, chain())
    add("update", None, resolved)
    add("self_check", "principal", chain(), alias={"observer": "runtime"})
    add("derived", "lineage", chain(), roots={"effect1": ("extra", "return1")})
    if smoke:
        return cases
    cases.extend(dict(row, family=None) for row in base.panel(False))
    for role in ("provider", "agent", "audience"):
        for issuer in ("observer", "runtime"):
            add(f"{role}/{issuer}", "principal", chain(), alias={issuer: BINDING[role]})
    vote = resolved[:-1] + [dict(resolved[-1], issuer="other", outcome="unknown")]
    add("repeat", "principal", vote, alias={"other": "observer"}, expected=0)
    for kind in ("plugin_report", "inference"):
        rows = chain() + [event(6, kind, claim="completed", evidence="note")]
        add(kind, "lineage", rows, roots={"note": ("other", "shared"), "effect1": ("shared", "a")})
    add("reuse", "lineage", resolved, roots={"second": ("effect1",)})
    for change in ("alias", "root", "edition"):
        add(change, "race", chain(), change=change)
    return cases


def prepare(case):
    pages = case["pages"]
    rows = [r for page in pages for r in page]
    raw = SelfHistory(**BINDING).checkpoint(pages, through=list(map(len, pages)), now_utc=case["now"],
                                            previous=None, expected_sha256=None)
    first = origins(rows, raw, alias=case.get("alias"), roots=case.get("roots"))
    change = case.get("change")
    if change == "alias":
        last = origins(rows, raw, alias={"observer": "runtime"})
    elif change == "root":
        last = origins(rows, raw, roots={"effect1": ("return1",)})
    elif change == "edition":
        last = first._replace(edition=2)
    else:
        last = first
    return raw, first, last


def worker(panel_rows, seed):
    require(len({row["key"] for row in panel_rows}) == len(panel_rows), "duplicate replay key")
    costs = {name: [] for name in ARMS}
    approved = {name: Counter() for name in ARMS}
    experiences = {name: 0 for name in ARMS}
    negatives, controls = Counter(), {}
    blocked = {"principal": {"principal", "full", "entry"},
               "lineage": {"lineage", "full", "entry"},
               "race": {"principal", "lineage", "full"}}
    rng = random.Random(seed)
    for case in panel_rows:
        key, family = case["key"], case["family"]
        raw, first, last = prepare(case)
        if family:
            negatives[family] += 1
        results = {}
        for name in rng.sample(list(ARMS), len(ARMS)):
            if name == "parent":
                reads = (first.digest, last.digest)
            elif name == "entry":
                reads = (first, first._replace(digest=last.digest))
            else:
                reads = (first, last)
            supplied = iter(reads)
            start, cpu = perf_counter_ns(), process_time_ns()
            try:
                value = ARMS[name](**BINDING).project(
                    case["pages"], through=list(map(len, case["pages"])), now_utc=case["now"],
                    checkpoint=raw, latest=supplied.__next__)
            except ContractError:
                require(name in blocked.get(family, ()), f"unexpected refusal {key}/{name}")
                continue
            elapsed = perf_counter_ns() - start, process_time_ns() - cpu
            require(name not in blocked.get(family, ()), f"unexpected acceptance {key}/{name}")
            require(not list(supplied), "missing independent read")
            require(len(value["experiences"]) == case["expected"], f"changed experience count {key}")
            results[name] = value
            if family:
                approved[name][family] += 1
                experiences[name] += len(value["experiences"])
            else:
                costs[name].append(elapsed)
        require(all(view == results["parent"] for view in results.values()), "view drift")
        if not family:
            controls[key] = results["parent"]
    delta = negatives - approved["full"]
    evidence = dict(controls=len(controls), views_sha256=digest(encoded(controls)),
                    cases=dict(negatives), accepted={k: dict(v) for k, v in approved.items()},
                    false_experiences=experiences, min_drop=sum(delta.values()) - max(delta.values()))
    return dict(seed=seed, evidence=evidence, cost={k: base.distribution(v) for k, v in costs.items()},
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def sources():
    extra = ("scripts/replay_self_origin.py", "scripts/test_replay_self_origin.py",
             "s90_lanes/self_origin.py", "s90_lanes/test_self_origin.py")
    return base.sources() | {p: digest((ROOT / p).read_bytes()) for p in extra}


def measure(smoke):
    rev, files = git("rev-parse", "HEAD"), sources()
    runs = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        start = perf_counter_ns()
        raw = subprocess.check_output(
            [sys.executable, "-B", "-m", "scripts.replay_self_origin", "--worker", *(["--small"] if smoke else [])],
            env=dict(os.environ, PYTHONHASHSEED=str(seed)), cwd=ROOT, timeout=40)
        runs.append(dict(json.loads(raw), elapsed_ms=(perf_counter_ns() - start) / 1e6))
    require(rev == git("rev-parse", "HEAD") and files == sources(), "input drift")
    return dict(SCOPE, source_commit=rev, sources=files, runs=runs)


def verify(doc, smoke):
    rev = doc["source_commit"]
    require(type(rev) is str and re.fullmatch("[0-9a-f]{40}", rev), "invalid source revision")
    require(encoded(doc) == encoded(dict(SCOPE, sources=sources(), source_commit=rev, runs=doc["runs"])),
            "scope or sources changed")
    seeds = SEEDS[:1] if smoke else SEEDS
    require(encoded([r["seed"] for r in doc["runs"]]) == encoded(seeds), "missing or repeated process")
    rows = panel(smoke)
    reverse = worker(rows[::-1], SEEDS[-1])["evidence"]
    for run in doc["runs"]:
        require(set(run) == {"seed", "elapsed_ms", "evidence", "cost", "rss_kib"}
                and type(run["rss_kib"]) is int and run["rss_kib"] > 0
                and type(run["elapsed_ms"]) is float and isfinite(run["elapsed_ms"])
                and run["elapsed_ms"] > 0 and encoded(run["evidence"]) == encoded(reverse),
                "bad process or reverse mismatch")
        require(run["cost"].keys() == ARMS.keys(), "missing arm")
        quantiles = [f"{clock}_p{p}_ms" for clock in ("cpu", "wall") for p in (50, 95, 99)]
        for cost in run["cost"].values():
            require(set(cost) == set(quantiles) | {"samples"} and type(cost["samples"]) is int
                    and cost["samples"] == reverse["controls"]
                    and all(type(cost[k]) is float and isfinite(cost[k]) for k in quantiles)
                    and all(0 < cost[f"{clock}_p50_ms"] <= cost[f"{clock}_p95_ms"]
                            <= cost[f"{clock}_p99_ms"] <= run["elapsed_ms"] for clock in ("cpu", "wall")),
                    "bad resource record")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("worker", "smoke", "write", "check"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--small", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        rows = panel(args.small)
        seed = int(os.environ["PYTHONHASHSEED"])
        random.Random(seed).shuffle(rows)
        print(encoded(worker(rows, seed)).decode(), end="")
        return
    head, files = git("rev-parse", "HEAD"), sources()
    if args.write:
        require(not OUT.exists() and not git("status", "--short", "--", *files), "commit inputs first")
    if args.check:
        raw = OUT.read_bytes()
        doc = json.loads(raw)
        require(encoded(doc) == raw, "noncanonical replay")
    else:
        doc = measure(args.smoke)
    verify(doc, args.smoke)
    if args.check:
        require(not git("diff", "--name-only", doc["source_commit"], "--", *files), "input drift")
    require(head == git("rev-parse", "HEAD") and files == sources(), "late input change")
    if args.write:
        base.publish_json(OUT, encoded(doc), create_only=True)
    for run in doc["runs"]:
        scores, costs = run["evidence"], run["cost"]
        ratios = [round(costs["full"][k] / costs["parent"][k], 4) for k in ("cpu_p95_ms", "cpu_p99_ms")]
        print(run["seed"], scores["controls"], scores["accepted"], scores["min_drop"], ratios)


if __name__ == "__main__":
    main()
