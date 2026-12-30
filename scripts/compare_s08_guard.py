"""Paired Linux S-08 measurement. Use --smoke to check two groups before a full run."""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
from time import perf_counter, process_time

from checks import s90_suite as suite


def child(mode, names):
    original = suite.guard

    def select(temp):
        # The hook captures the flag once. Restore the platform before any test import.
        flag = os.O_PATH
        try:
            if mode == "resolve":
                os.O_PATH = 0
            return original(temp)
        finally:
            os.O_PATH = flag

    suite.guard = select
    start = process_time()
    data = suite.worker(names, False)
    return dict(cpu_worker_ms=round(1000 * (process_time() - start), 3),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, **data)


def measure(mode, seed, names):
    with tempfile.TemporaryDirectory() as scratch:
        command = [sys.executable, "-B", "-X", f"pycache_prefix={scratch}/cache",
                   "-m", "scripts.compare_s08_guard", "--child", mode, *names]
        env = dict(os.environ, TMPDIR=scratch, PYTHONHASHSEED=str(seed))
        start = perf_counter()
        raw = subprocess.check_output(command, cwd=suite.ROOT, env=env, timeout=90)
        elapsed = perf_counter() - start
    result = json.loads(raw)
    times = result.pop("tests_ms")
    paths = result.pop("read_paths")
    suite.require(times and paths and
                  result["read_sha256"] == suite.read_digest(paths, suite.file_hashes(paths)),
                  "missing or changed reads")
    return dict(seed=seed, mode=mode, wall_ms=round(1000 * elapsed, 3),
                method_ms=round(sum(times.values()), 3), **result), (sorted(times), paths)


def compare(smoke=False):
    suite.require(sys.platform == "linux" and getattr(os, "O_PATH", 0)
                  and Path("/proc/self/fd").is_dir(), "Linux path metadata required")
    names = ["scorer", "anchor"] if smoke else list(suite.PROBES)
    sources = [Path(__file__), Path(suite.__file__)]
    hashes = {str(p.relative_to(suite.ROOT)): suite.digest(p.read_bytes()) for p in sources}
    rows = []
    for i, seed in enumerate(suite.SEEDS[:1] if smoke else suite.SEEDS):
        modes = ("resolve", "metadata")
        for mode in modes[::-1] if i % 2 else modes:
            row, observed = measure(mode, seed, names)
            if not rows:
                reference = observed
            suite.require(observed == reference and (not rows or row["read_sha256"] == rows[0]["read_sha256"]),
                          "method set or dependency drift")
            rows.append(row)
    suite.require(all(suite.digest((suite.ROOT / name).read_bytes()) == sha for name, sha in hashes.items()),
                  "comparison code changed")
    ids, paths = reference
    return dict(schema="s90.guard-comparison.v1", groups=len(names), sources=hashes, runs=rows,
                methods=len(ids), ids=suite.digest(json.dumps(ids).encode()), read_paths=len(paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--child", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        mode, *names = args.child
        suite.require(mode in {"metadata", "resolve"} and names and set(names) <= suite.PROBES.keys(),
                      "unknown measurement")
        print(json.dumps(child(mode, names)))
    else:
        print(json.dumps(compare(args.smoke), indent=2))
