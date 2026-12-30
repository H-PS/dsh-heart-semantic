"""Paired offline R30 recovery with and without host-serialized publication."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes import personality_delivery as delivery
from s90_lanes import personality_epoch as epoch
from s90_lanes.integration import association
from scripts import replay_personality_epoch as prior
from scripts import replay_personality_recovery as old
from scripts.export_s90_matrix import publish_json
from scripts.replay_personality_epoch import SEEDS, encoded, git
from scripts.replay_personality_recovery import CONFIG, ROOT, digest, require


OUT = prior.OUT.with_name("PERSON-EPOCH-r62.json")
ARMS = ("parent", "delivery")
STALE = ("head", "domain", "busy")
SCOPE = dict(schema="s90.personality.delivery.v1", parent="bd084a8",
             host="offline in-memory callbacks", clock="epoch 3 to 4, alternating 4 and 32",
             generation_calls=0, model_blind="NOT_RUN", persistence="NOT_RUN",
             timing="resume, checkpoint, duplicate and next delivery if present",
             columns=["ordinal", "wall_ns", "cpu_ns"])


def order_for(n, seed):
    rows = list(range(n))
    if seed == SEEDS[1]:
        return rows[::-1]
    return rows[1::2] + rows[::2] if seed == SEEDS[2] else rows


def validate_run(run, controls, seed):
    n = controls["prefixes"]
    matches = n - controls["trajectories"]
    expected = dict(matches=matches, suppressed=n, identical_state=n, published=n+matches,
                    stale=list(STALE), continuation_sha256=controls["continuation_sha256"])
    require(set(run) == {"seed", "elapsed_ms", "prefixes_per_s", "rss_kib", "evidence",
                         "costs", "samples"} and type(run["seed"]) is int and run["seed"] == seed
            and encoded(run["evidence"]) == encoded(expected), "panel or stale controls changed")
    prior.verify_costs(run, n, ARMS)
    require(set(run["samples"]) == set(ARMS), "missing raw samples")
    for arm, rows in run["samples"].items():
        require(type(rows) is list and len(rows) == n, "missing sample")
        for row, ordinal in zip(rows, order_for(n, seed), strict=True):
            require(type(row) is list and len(row) == 3 and all(type(v) is int for v in row)
                    and row[0] == ordinal and 0 < min(row[1:]) <= max(row[1:]) <= run["elapsed_ms"] * 1e6,
                    "invalid sample")
        observed = prior.distribution([row[1:] for row in rows])
        require(encoded(observed) == encoded(run["costs"][arm]), "cost mismatch")


class Host:
    """Independent head and clock in the offline host, shared by both arms."""
    def __init__(self, pin):
        self.pin, self.domain, self.lock = pin, 4, Lock()
        self.writes = []

    def publish(self, expected, domain, raw):
        require(self.lock.locked() and (expected, domain) == (self.pin, self.domain),
                "unserialized publish")
        self.pin = epoch.pin(raw, epoch=domain)
        self.writes.append(raw)
        return True

    def resume(self, arm, raw, args):
        if arm == "delivery":
            return delivery.resume(raw, source_epoch=3, delivery_lock=self.lock, publish=self.publish,
                                   read_epoch=lambda: self.domain, read_pin=lambda: self.pin, **args, **CONFIG)
        with self.lock:
            live = prior.recover(raw, args, self.pin, self.domain, reader=lambda: (self.domain, self.pin))
            self.publish(self.pin, self.domain, live.checkpoint())
        return live


def stale_trials(blob, pin, args, following):
    caught = []
    for change in STALE:
        for arm in ARMS:
            host = Host(pin)
            live = host.resume(arm, blob, args)
            if change == "head":
                host.pin = pin
            elif change == "domain":
                host.domain += 1
            else:
                host.lock.acquire()
            try:
                if arm == "parent":
                    require(live.begin(**following) is not None, "parent missed stale control")
                else:
                    old.denied(lambda: live.begin(**following))
                    require(len(host.writes) == 1, "stale turn published")
                    caught.append(change)
            finally:
                if change == "busy":
                    host.lock.release()
    return caught


def trial(arm, blob, pin, args, following):
    host = Host(pin)
    wall, cpu = perf_counter_ns(), process_time_ns()
    live = host.resume(arm, blob, args)
    duplicate = live.begin(**args)
    result = None
    if following:
        result = live.begin(**following)
        if arm == "parent":
            with host.lock:
                host.publish(host.pin, host.domain, live.checkpoint())
    duration = [perf_counter_ns()-wall, process_time_ns()-cpu]
    require(duplicate is None and not host.lock.locked(), "duplicate reply or leaked lock")
    return duration, host.writes, result


def worker(directory, pins, smoke, seed):
    schedule = []
    for case in old.cases(smoke):
        stages = [args for args, _ in old.deliveries(*case)]
        schedule.extend(zip(stages, stages[1:] + [None], strict=True))
    require(len(pins) == len(schedule), "wrong pin count")
    samples = {arm: [] for arm in ARMS}
    packets, published, stale = {}, 0, []
    for i in order_for(len(pins), seed):
        args, following = schedule[i]
        blob = (directory / str(i)).read_bytes()
        require(prior.seals(blob) == pins[i], "wrong source snapshot")
        pin = pins[i][1]
        now = 4 if i % 2 else 32
        expected = [prior.rebased(blob, now)]
        if following:
            expected.append(prior.rebased((directory / str(i+1)).read_bytes(), now))
        with patch.object(association, "monotonic", lambda: now):
            if i == 1:
                stale = stale_trials(blob, pin, args, following)
            results = []
            for arm in (ARMS if (i + SEEDS.index(seed)) % 2 else ARMS[::-1]):
                elapsed, writes, result = trial(arm, blob, pin, args, following)
                require(writes == expected, "committed bytes differ from clock-adjusted reference")
                samples[arm].append([i, *elapsed])
                results.append(result)
                if arm == "delivery":
                    published += len(writes)
            require(results[0] == results[1], "different packets")
            if following:
                packets[i] = digest(results[0])
    evidence = dict(matches=len(packets), suppressed=len(pins), identical_state=len(pins),
                    published=published, stale=stale,
                    continuation_sha256=digest([packets[i] for i in sorted(packets)]))
    costs = {arm: prior.distribution([row[1:] for row in rows]) for arm, rows in samples.items()}
    return dict(seed=seed, samples=samples, costs=costs, evidence=evidence,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def process(directory, pins, smoke, seed):
    start = perf_counter_ns()
    data = subprocess.check_output(
        [sys.executable, "-B", "-X", f"pycache_prefix={directory}/cache", "-m",
         "scripts.replay_personality_delivery", "--worker", str(directory)],
        cwd=ROOT, input=encoded(dict(smoke=smoke, pins=pins)), timeout=300,
        env=dict(os.environ, PYTHONHASHSEED=str(seed)))
    elapsed = (perf_counter_ns()-start) / 1e6
    return dict(json.loads(data), elapsed_ms=elapsed, prefixes_per_s=round(1000 * len(pins) / elapsed, 4))


def sources():
    inputs = prior.sources(paired=True)
    parent = json.loads(prior.PAIRED_OUT.read_bytes())
    require(parent["source_commit"].startswith(SCOPE["parent"]) and inputs == parent["sources"],
            "changed R59 parent or inputs")
    for name in (str(prior.PAIRED_OUT.relative_to(ROOT)),
                 "s90_lanes/personality_delivery.py", "s90_lanes/test_personality_delivery.py",
                 "scripts/replay_personality_delivery.py", "scripts/test_replay_personality_delivery.py"):
        inputs[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return inputs


def verify(doc, controls, files, smoke):
    runs = doc["runs"]
    revision = doc["source_commit"]
    seeds = SEEDS[:1] if smoke else SEEDS
    require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision)
            and encoded(doc) == encoded(dict(SCOPE, source_commit=revision, sources=files,
                                             controls=controls, runs=runs)), "wrong inputs or scope")
    require(type(runs) is list and len(runs) == len(seeds), "missing process")
    for run, seed in zip(runs, seeds, strict=True):
        validate_run(run, controls, seed)
    require(len({encoded(run["costs"]) for run in runs}) == len(seeds), "repeated timing")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("smoke", "write", "check"):
        mode.add_argument("--" + name, action="store_true")
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        run = worker(Path(args.worker), **json.load(sys.stdin), seed=int(os.environ["PYTHONHASHSEED"]))
        sys.stdout.buffer.write(encoded(run))
        return
    revision, files = git("rev-parse", "HEAD"), sources()
    if args.write:
        require(not OUT.exists() and not git("status", "--short", "--", *files), "dirty inputs or existing result")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        controls, pins = prior.prepare(directory, args.smoke)
        if args.check:
            doc = json.loads(OUT.read_bytes())
        else:
            seeds = SEEDS[:1] if args.smoke else SEEDS
            runs = [process(directory, pins, args.smoke, seed) for seed in seeds]
            doc = dict(SCOPE, source_commit=revision, sources=files, controls=controls, runs=runs)
        verify(doc, controls, files, args.smoke)
        if args.check:
            require(OUT.read_bytes() == encoded(doc)
                    and not git("diff", "--name-only", doc["source_commit"], "--", *files),
                    "changed recording or source commit")
            repeat = process(directory, pins, False, SEEDS[1])
            validate_run(repeat, controls, SEEDS[1])
    require(revision == git("rev-parse", "HEAD") and files == sources(), "measurement input drift")
    if args.write:
        publish_json(OUT, encoded(doc), create_only=True)
    print("prefixes", controls["prefixes"], "continuations", doc["runs"][0]["evidence"]["matches"])
    for run in doc["runs"]:
        costs = run["costs"]
        print(run["seed"], "cpu ratios p95/p99", *[round(costs["delivery"][k] / costs["parent"][k], 4)
                                                   for k in ("cpu_p95_ms", "cpu_p99_ms")])


if __name__ == "__main__":
    main()
