"""Bounded parallel execution of the current S-08 manifest. No suite refresh."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from statistics import median
from time import perf_counter

from checks import s90_suite as suite


def partition(groups, workers):
    """Assign the most expensive groups first, preserving local execution order."""
    suite.require(type(workers) is int and 1 <= workers <= min(3, len(groups)), "invalid worker count")
    cost = {name: median(sum(run["tests_ms"].values()) for run in group["runs"])
            for name, group in groups.items()}
    loads = [0.] * workers
    assignment = {}
    for name in sorted(groups, key=cost.get, reverse=True):
        target = loads.index(min(loads))
        assignment[name] = target
        loads[target] += max(0.001, cost[name])
    return [[name for name in groups if assignment[name] == i] for i in range(workers)]


def validate(doc, names, result, seed):
    groups = [doc["groups"][k] for k in names]
    methods = {t for group in groups for t in group["runs"][0]["tests_ms"]}
    paths = sorted({p for group in groups for p in group["read_paths"]})
    suite.require(suite.valid_measurement(result, seed, methods), "wrong worker tests or timings")
    suite.require(result["read_paths"] == paths
                  and result["read_sha256"] == suite.read_digest(paths, doc["inputs"]),
                  "changed worker read set")


def run(doc, workers, seed):
    groups = doc["groups"]
    chunks = partition(groups, workers)
    suite.require(len(chunks) == workers and all(chunks)
                  and Counter(k for part in chunks for k in part) == Counter(groups.keys()),
                  "group omitted or repeated")
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(suite.run, part, seed=seed) for part in chunks]
        results = [f.result() for f in futures]
    elapsed = round((perf_counter()-start)*1000, 3)
    for part, result in zip(chunks, results, strict=True):
        validate(doc, part, result, seed)
    tests = sorted(t for r in results for t in r["tests_ms"])
    suite.require(len(tests) == len(set(tests)), "duplicate method")
    paths = sorted({path for r in results for path in r["read_paths"]})
    evidence = dict(tests=len(tests), files=len(paths), groups=len(groups),
                    tests_sha256=suite.digest(json.dumps(tests).encode()),
                    read_sha256=suite.read_digest(paths, doc["inputs"]))
    return dict(seed=seed, evidence=evidence, wall_ms=elapsed,
                workers_ms=[r["wall_ms"] for r in results])


def compare(doc):
    pairs = []
    for index, seed in enumerate(suite.SEEDS):
        order = (3, 1) if index % 2 else (1, 3)
        runs = [run(doc, count, seed) for count in order]
        suite.require(runs[0]["evidence"] == runs[1]["evidence"], "paired evidence drift")
        pairs.append(runs)
    return pairs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--compare", action="store_true", help="pair one and three workers at all three seeds")
    args = cli.parse_args()
    doc = suite.current()
    measured = compare(doc) if args.compare else run(doc, 3, suite.SEEDS[0])
    suite.require(suite.current() == doc, "suite changed during daily run")
    print(json.dumps(dict(suite_commit=doc["commit"], measured=measured), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
