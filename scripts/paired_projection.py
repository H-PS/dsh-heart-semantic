"""Paired synthetic replays with independent child interpreters and raw timings."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil, isfinite
import os
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from scripts.export_s90_matrix import ROOT as REPORTS, publish_json

ROOT = REPORTS.parents[1]
SEEDS = (11, 23, 47)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def encode(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":"))+"\n").encode()


def digest(data):
    return sha256(encode(data)).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def inputs(paths):
    paths = set(paths) | {"scripts/paired_projection.py", "scripts/export_s90_matrix.py"}
    return {p: sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)}


def positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


def summarize(wall, cpu):
    def percentiles(series):
        ordered = sorted(series)
        return [ordered[ceil(q*len(ordered))-1] for q in (.5, .95, .99)]
    return dict(cpu_ms=cpu, wall_ms=wall, p_cpu=percentiles(cpu), p_wall=percentiles(wall),
                per_second=len(wall)*1000/sum(wall))


class Timings:
    def __init__(self):
        self.rows = defaultdict(list)

    def measure(self, key, operation):
        start, cpu = perf_counter_ns(), process_time_ns()
        result = operation()
        self.rows[key].append(((perf_counter_ns()-start)/1e6, (process_time_ns()-cpu)/1e6))
        return result

    def report(self):
        return {key: summarize(*map(list, zip(*row))) for key, row in self.rows.items()}


def verify_samples(samples, counts):
    require(samples.keys() == counts.keys(), "missing cost series")
    for key, data in samples.items():
        for field in ("cpu_ms", "wall_ms"):
            series = data.get(field)
            require(type(series) is list and len(series) == counts[key]
                    and all(positive(x) for x in series), "missing or invalid sample")
        require(encode(data) == encode(summarize(data["wall_ms"], data["cpu_ms"])),
                "derived cost drift")


def _spawn(module, seed, smoke):
    args = [sys.executable, "-B", "-m", module, "--worker"]
    if smoke:
        args.append("--smoke")
    start = perf_counter_ns()
    raw = subprocess.check_output(args, cwd=ROOT, timeout=180,
                                  env=dict(os.environ, PYTHONHASHSEED=str(seed)))
    elapsed = (perf_counter_ns()-start)/1e6
    run = json.loads(raw)
    run.update(cold_ms=(run.pop("ready")-start)/1e6, elapsed_ms=elapsed)
    return run


def verify_run(run, seed, proof, expected):
    require(set(run) == {"seed", "rss_kib", "costs", "proof_sha256", "cold_ms", "elapsed_ms"}
            and run["seed"] == seed and run["proof_sha256"] == digest(proof), "run drift")
    verify_samples(run["costs"], expected)
    measured = sum(sum(d["wall_ms"]) for d in run["costs"].values())
    require(type(run["rss_kib"]) is int and run["rss_kib"] > 0 and positive(run["cold_ms"])
            and positive(run["elapsed_ms"]) and run["cold_ms"]+measured < run["elapsed_ms"],
            "process cost drift")


def main(module, metadata, output, files, measure, counts):
    cli = argparse.ArgumentParser(description=module)
    mode = cli.add_mutually_exclusive_group()
    for option in ("smoke", "check", "write"):
        mode.add_argument("--"+option, action="store_true")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        require(not (args.write or args.check), "worker cannot publish")
        ready = perf_counter_ns()
        seed = int(os.environ["PYTHONHASHSEED"])
        proof, data = measure(seed, args.smoke, False)
        print(json.dumps(dict(ready=ready, seed=seed, proof_sha256=digest(proof), costs=data,
                              rss_kib=resource.getrusage(0).ru_maxrss), allow_nan=False))
        return
    if not (args.smoke or args.check or args.write):
        cli.error("choose --smoke, --check or --write")
    pinned = inputs(files())
    head = git("rev-parse", "HEAD")
    if args.write:
        require(not git("status", "--short", "--", *pinned), "commit measured inputs first")
    if args.check:
        doc = json.loads(output.read_bytes())
        require(doc["inputs"] == pinned and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]),
                "input drift")
        require(encode(doc["metadata"]) == encode(metadata)
                and set(doc) == {"inputs", "source_commit", "metadata", "proof", "runs"}, "scope drift")
    reference, costs = measure(SEEDS[-1], args.smoke, True)
    expected = counts(args.smoke)
    verify_samples(costs, expected)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    if args.check:
        require(encode(doc["proof"]) == encode(reference), "trace mismatch")
    else:
        doc = dict(inputs=pinned, source_commit=head, metadata=metadata, proof=reference,
                   runs=[_spawn(module, seed, args.smoke) for seed in seeds])
    for run, seed in zip(doc["runs"], seeds, strict=True):
        verify_run(run, seed, reference, expected)
    require(pinned == inputs(files()) and head == git("rev-parse", "HEAD"), "late drift")
    if args.write:
        publish_json(output, encode(doc), create_only=True)
    if not args.smoke:
        require(output.read_bytes() == encode(doc), "noncanonical output")
    print(output.name, digest(reference)[:12], len(seeds), sum(expected.values()), "timings per run")
