"""Reopen parent-sealed Self Model histories in fresh CPU workers, without host effects."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.self_history import SelfHistory
from s90_lanes.self_model import SelfModel
from scripts.export_s90_matrix import publish_json
from scripts.replay_self96 import BINDING, cases, chain, event

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/s90-final/v3/SELF-HISTORY-r44.json"
ARMS = ("fresh", "position", "pinned")
SEEDS = (11, 23, 47)
SCOPE = dict(schema="s90.self.history.replay.v1", host="NOT_RUN",
             inputs="synthetic_attestations", generation_calls=0, external_effects=0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def panel(smoke):
    cuts = (3,) if smoke else range(1, 5)
    controls = [("expire", None), ("withdraw4", event(6, "withdraw", source=4)),
                ("remove", event(6, "remove", install=1)), ("install", event(6, "install", version=2))]
    if not smoke:
        controls += [("revoke", event(6, "revoke", grant=2))]
        controls += [(f"withdraw{i}", event(6, "withdraw", source=i)) for i in (1, 2, 3, 5)]
    rows = []
    for name, tail in controls:
        legal = chain() + ([tail] if tail else [])
        stale = chain() + ([event(6, "plugin_report", claim="available", evidence="other")] if tail else [])
        for cut in cuts:
            rows.append(dict(key=f"control/{name}/{cut}", now=6 if tail else 8,
                             pages=[legal[:cut], legal[cut:]], stale=[stale[:cut], stale[cut:]],
                             expected=int(not name.startswith("withdraw"))))
    if not smoke:
        for name, trace, verified in cases():
            for cut in range(1, len(trace)):
                rows.append(dict(key=f"original/{name}/{cut}", now=trace[-1]["at_utc"],
                                 pages=[trace[:cut], trace[cut:]], expected=int(len(trace) in verified)))
    return rows


def checkpoint(case):
    pages = case["pages"]
    actor = SelfHistory(**BINDING)
    prior = actor.checkpoint(pages[:1], through=[len(pages[0])], now_utc=pages[0][-1]["at_utc"],
                             previous=None, expected_sha256=None)
    return actor.checkpoint(pages, through=list(map(len, pages)), now_utc=case["now"],
                            previous=prior, expected_sha256=digest(prior))


def seals(rows):
    return [checkpoint(r).decode("ascii") for r in rows]


def request(arm, case, raw, pages, now):
    through = list(map(len, pages))
    if arm == "pinned":
        return SelfHistory(**BINDING).project(pages, through=through, now_utc=now,
                                             checkpoint=raw, latest=lambda: digest(raw))
    if arm == "position" and (sum(through) != sum(map(len, case["pages"])) or now != case["now"]):
        raise ContractError("position or time mismatch")
    return SelfModel(**BINDING).project([r for page in pages for r in page],
                                       through=sum(through), now_utc=now)


def invalid(case):
    first, second = case["pages"]
    yield "truncated", [first], case["now"]
    yield "repartition", [first + second], case["now"]
    if "stale" in case:
        yield "stale", case["stale"], case["stale"][-1][-1]["at_utc"]


def distribution(values):
    result = dict(samples=len(values))
    for name, times in zip(("wall", "cpu"), zip(*values, strict=True), strict=True):
        ordered = sorted(times)
        for p in (50, 95, 99):
            result[f"{name}_p{p}_ms"] = ordered[ceil(p * len(ordered) / 100) - 1] / 1e6
    return result


def worker(rows, marks, seed):
    timings = {k: [] for k in (*ARMS, "checkpoint")}
    counts = {k: Counter(dict.fromkeys(ARMS, 0)) for k in
              ("stale", "truncated", "repartition", "revived_experience", "revived_permission")}
    records = {}
    races = 0

    def timed(key, fn, *args):
        wall, cpu = perf_counter_ns(), process_time_ns()
        result = fn(*args)
        timings[key].append((perf_counter_ns() - wall, process_time_ns() - cpu))
        return result

    for i, (case, mark) in enumerate(zip(rows, marks, strict=True)):
        raw = mark.encode("ascii")
        require(timed("checkpoint", checkpoint, case) == raw, "parent and worker seals differ")
        j = (i + SEEDS.index(seed)) % len(ARMS)
        views = [timed(k, request, k, case, raw, case["pages"], case["now"])
                 for k in ARMS[j:] + ARMS[:j]]
        expected = views[0]
        require(all(encoded(v) == encoded(expected) for v in views)
                and len(expected["experiences"]) == case["expected"], "legal view changed")
        results = {}
        for name, altered, now in invalid(case):
            results[name] = {}
            for arm in ARMS:
                try:
                    view = request(arm, case, raw, altered, now)
                except ContractError:
                    results[name][arm] = None
                    continue
                require(arm != "pinned", "stale history consumed")
                results[name][arm] = digest(encoded(view))
                counts[name][arm] += 1
                if name == "stale":
                    counts["revived_permission"][arm] += int(
                        view["permission"] == "active" and expected["permission"] != "active")
                    counts["revived_experience"][arm] += int(
                        bool(view["experiences"]) and not expected["experiences"])
        pins = iter([digest(raw), "0" * 64])
        try:
            SelfHistory(**BINDING).project(case["pages"], through=list(map(len, case["pages"])),
                                          now_utc=case["now"], checkpoint=raw, latest=pins.__next__)
        except ContractError:
            require(next(pins, None) is None, "missed second latest read")
            races += 1
        else:
            raise ValueError("released view after pin changed")
        records[case["key"]] = [digest(raw), digest(encoded(expected)), results]

    require(len(records) == len(rows), "duplicate case")
    evidence = dict(**counts, legal=len(records), races_rejected=races,
                    controls=sum("stale" in r for r in rows), trace_sha256=digest(encoded(records)),
                    panel_sha256=digest(encoded(sorted(rows, key=lambda r: r["key"]))))
    return dict(seed=seed, evidence=evidence, cost={k: distribution(v) for k, v in timings.items()},
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def sources():
    paths = ("scripts/replay_self_history.py", "scripts/test_replay_self_history.py",
             "scripts/export_s90_matrix.py", "scripts/replay_self96.py",
             "s90_lanes/self_history.py", "s90_lanes/test_self_history.py",
             "s90_lanes/self_model.py", "s90_lanes/test_self_model.py",
             "s90_lanes/integration/views.py", "s90_lanes/attested_prefix.py",
             "s90_lanes/affect/api.py", "s90_integrated/schema.py")
    return {path: digest((ROOT / path).read_bytes()) for path in paths}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def measure(smoke):
    revision, hashes = git("rev-parse", "HEAD"), sources()
    rows = panel(smoke)
    packet = encoded(dict(smoke=smoke, marks=seals(rows)))
    runs = []
    for seed in (SEEDS[:1] if smoke else SEEDS):
        start = perf_counter_ns()
        raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_self_history", "--worker"],
                                      cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)),
                                      input=packet, timeout=45)
        elapsed = (perf_counter_ns() - start) / 1e6
        runs.append(dict(json.loads(raw), elapsed_ms=elapsed))
    require(sources() == hashes and revision == git("rev-parse", "HEAD"), "input drift")
    return dict(SCOPE, sources=hashes, source_commit=revision, runs=runs)


def validate_cost(run, size):
    require(run["cost"].keys() == set(ARMS) | {"checkpoint"}, "missing arm")
    fields = {f"{clock}_p{p}_ms" for clock in ("wall", "cpu") for p in (50, 95, 99)}
    for cost in run["cost"].values():
        require(set(cost) == fields | {"samples"} and type(cost["samples"]) is int
                and cost["samples"] == size and all(type(cost[k]) is float and isfinite(cost[k])
                                                    and cost[k] > 0 for k in fields)
                and all(cost[f"{c}_p50_ms"] <= cost[f"{c}_p95_ms"] <= cost[f"{c}_p99_ms"]
                        <= run.get("elapsed_ms", float("inf")) for c in ("cpu", "wall")), "bad resource record")


def verify(doc, smoke):
    revision = doc["source_commit"]
    require(type(revision) is str and len(revision) == 40 and set(revision) <= set("0123456789abcdef"),
            "invalid input revision")
    expected = dict(SCOPE, sources=sources(), source_commit=revision, runs=doc["runs"])
    require(encoded(expected) == encoded(doc), "scope or sources changed")
    seeds = SEEDS[:1] if smoke else SEEDS
    require(encoded([r["seed"] for r in doc["runs"]]) == encoded(seeds), "missing or repeated process")
    rows = panel(smoke)[::-1]
    reverse = worker(rows, seals(rows), SEEDS[-1])["evidence"]
    for run in doc["runs"]:
        require(set(run) == {"seed", "elapsed_ms", "evidence", "cost", "rss_kib"}
                and type(run["rss_kib"]) is int and run["rss_kib"] > 0
                and type(run["elapsed_ms"]) is float and isfinite(run["elapsed_ms"])
                and run["elapsed_ms"] > 0 and encoded(run["evidence"]) == encoded(reverse),
                "bad process or reverse mismatch")
        validate_cost(run, len(rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for key in ("smoke", "write", "check", "worker"):
        mode.add_argument("--" + key, action="store_true")
    args = cli.parse_args()
    if args.worker:
        packet = json.load(sys.stdin)
        print(json.dumps(worker(panel(packet["smoke"]), packet["marks"], int(os.environ["PYTHONHASHSEED"]))))
        return
    if args.write:
        require(not OUT.exists() and not git("status", "--short", "--", *sources()), "stale input or file exists")
    doc = json.loads(OUT.read_bytes()) if args.check else measure(args.smoke)
    verify(doc, args.smoke)
    data = encoded(doc)
    if args.write:
        require(doc["source_commit"] == git("rev-parse", "HEAD") and sources() == doc["sources"],
                "stale measurement")
        publish_json(OUT, data, create_only=True)
    if args.check:
        require(data == OUT.read_bytes() and not git("diff", "--name-only", doc["source_commit"], "--", *sources()),
                "changed archive or input revision")
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
