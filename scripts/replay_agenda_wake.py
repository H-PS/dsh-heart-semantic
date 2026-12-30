"""Compare admission and sampling at a poll boundary with a second local caller."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import ceil
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes.catchup_agenda import CatchUpAgenda
from s90_lanes.settled_agenda import Principal, SettledAgenda, provision_settled
from scripts.calibrate_agenda_catchup import ROOT, encoded, git, panel as calibration, publish_json

OUT = ROOT / "reports/s90-final/v3/AGENDA-WAKE-r82.json"
SEEDS = (11, 23, 47)
MODES = ("positive", "negative", "plain", "revoked", "burst", "full")
CASES = tuple(product((1, 2), (0, 1, 2, 3), ("ready", "edge"), MODES))


class Restarted(CatchUpAgenda):
    """Ablate both safeguards to match the R81 rescheduling policy."""

    @staticmethod
    def _delay(jobs, now, remaining, poll_seconds, resume_at):
        return CatchUpAgenda._delay(jobs, now, remaining, poll_seconds, None)

    def _deliver(self, db, now, limit, eligible, *, conditional_only=False):
        return super()._deliver(db, now, limit, eligible)


class OneTick(CatchUpAgenda):
    ceiling = 1

    def run_pending(self, owner, **kwargs):
        return super().run_pending(owner, max_sample_ticks=self.ceiling, **kwargs)


class ThreeTicks(OneTick):
    ceiling = 3


ARMS = {"settled": SettledAgenda, "restart": Restarted, "resume": CatchUpAgenda,
        "bound1": OneTick, "bound3": ThreeTicks}


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def trial(case, policy):
    window, elapsed, arrival, mode = case
    now = 10
    wake = 11 + window
    limit = {"burst": 2, "full": 1}.get(mode, 3)
    with TemporaryDirectory() as temp:
        data, host = (Path(temp) / name for name in ("queue", "book"))
        data.mkdir()
        host.mkdir()
        owner = Principal("trial", "private")
        generation = provision_settled(data, host, owner)
        scheduler = policy(data, host, generation, clock=lambda: now)
        peer = SettledAgenda(data, host, generation, clock=lambda: now)
        stop = Event()
        jobs, seen, waits = [], [], []

        def add(name, due, end, condition="free"):
            peer.approve(owner, name, body=name, triggers=(due,), expires_utc=end, condition_id=condition)
            jobs.append(name)

        add("first", 10, wake)
        add("second", 11, wake)

        def arrive():
            # Both arms get the same approval at t=11 after the first commit.
            if "urgent" in jobs:
                return
            require(now == 11 and peer.read(owner, "first").receipt.settled_utc == now,
                    "arrival order")
            due = wake if arrival == "edge" else now
            add("urgent", due, wake + 1, None if mode == "plain" else "free")
            if mode == "revoked":
                peer.stop(owner, "urgent", reason="revoked")
            if mode == "burst":
                for job in ("a", "b"):
                    add(job, wake, wake + 1, None)

        def sample(batch):
            nonlocal now
            names = [task for task, condition in batch.tasks if condition == "free"]
            require(batch.observed_utc == now and len(names) == len(batch.tasks)
                    and len(seen) < 6, "stale or unbounded sample")
            seen.append([now, names])
            if names == ["first"]:
                now += 1
            if names == ["second"] and now == 11:
                arrive()
                now += elapsed
            yes = tuple(t for t in names if t != "urgent" or mode != "negative")
            return batch.result(yes, expires_utc=now + 1)

        def wait(delay):
            nonlocal now
            require(delay > 0 and len(waits) < 6, "invalid idle wait")
            arrive()
            waits.append(delay)
            now += delay

        with patch.object(stop, "wait", new=wait):
            start = process_time_ns()
            count = scheduler.run_pending(owner, stop=stop, sample=sample, limit=limit, poll_seconds=30)
            cpu = process_time_ns() - start
        require("urgent" in jobs, "missing concurrent arrival")
        delivered, final = {}, {}
        for name in jobs:
            receipt = peer.inspect(owner, name)
            require(receipt.state != "pending", "undrained queue")
            final[name] = [receipt.state, receipt.settled_utc]
            if receipt.state == "delivered_local":
                notice = peer.read(owner, name)
                require(notice.receipt == receipt and notice.body == name and receipt.coalesced == 1,
                        "inbox mismatch")
                delivered[name] = receipt.settled_utc
        require(len(delivered) == count, "dispatch count")
        return dict(delivered=delivered, final=final, seen=seen, waits=waits), cpu


def expected(case, resume):
    """Independent delivery oracle for the base poll and bounded catch-up."""
    window, elapsed, arrival, mode = case
    wake = 11 + window
    due = {"first": 11}
    if mode == "full" and window == 2:
        due["second"] = 12  # ordinary one-second retry after a full first poll
    if resume and mode != "full":
        if elapsed < window:
            due["second"] = 11 + elapsed
        if elapsed > window:
            return due  # an uninterruptible callback already missed expiry
    if mode == "burst":
        # All expire together. An older approval sorts before the two plain jobs.
        due["a"] = wake
        due["urgent" if arrival == "ready" else "b"] = wake
    elif mode not in ("negative", "revoked"):
        due["urgent"] = wake
    return due


def validate(case, arm, obs):
    window, elapsed, arrival, mode = case
    sent, final, seen = obs["delivered"], obs["final"], obs["seen"]
    jobs = {"first", "second", "urgent"}
    if mode == "burst":
        jobs.update(("a", "b"))
    require(final.keys() == jobs and set(sent) <= jobs and sent.get("first") == 11, "missing task")
    require(arm in ARMS and seen[0] == [10, ["first"]], "wrong first observation")
    second = mode != "full" and (arm in ("restart", "resume") or arm == "bound1" and window == 2)
    require(sum(t == 11 for t, _ in seen) == int(second)
            and (not second or seen[1] == [11, ["second"]]), "extra observation")
    require(all(type(d) is int and d > 0 for d in obs["waits"]), "invalid wait")
    # Between the two deterministic observations and all later polls,
    # only recorded waits can advance this clock.
    clock = 11 + (elapsed if second else 0)
    instants = {10, 11, clock}
    for delay in obs["waits"]:
        clock += delay
        instants.add(clock)
    require(max(stamp for state, stamp in final.values()) == clock, "unaccounted wait")
    times = [t for t, names in seen]
    require(times == sorted(set(times)) and set(times) <= instants, "unexpected observation time")
    for t, names in seen:
        require(names and len(names) == len(set(names)) and set(names) <= jobs, "invalid names")
        for name in names:
            if name == "urgent":
                require(mode not in ("plain", "revoked") and t >= (11 if arrival == "ready" else 11 + window),
                        "unexpected observation")
            else:
                require(name in ("first", "second"), "plain job in sample")
    for name, (state, stamp) in final.items():
        end = 11 + window + int(name not in ("first", "second"))
        if name == "urgent" and mode == "revoked":
            require((state, stamp) == ("revoked", 11) and name not in sent, "revocation")
        elif name in sent:
            require((state, stamp) == ("delivered_local", sent[name]) and stamp < end, "late receipt")
            if name == "urgent":
                require(mode != "negative" and stamp >= (11 if arrival == "ready" else end - 1),
                        "unsatisfied or early")
            if name in ("first", "second") or name == "urgent" and mode != "plain":
                require(any(name in names and t <= stamp for t, names in seen), "unsampled")
        else:
            require(state == "expired" and stamp >= end, "missing settlement")
    if arm != "restart":
        require(sent == expected(case, second), "wrong delivery or time")


def score(rows):
    require(len(rows) == len(CASES), "case count")
    totals = {}
    for case, row in zip(CASES, rows, strict=True):
        require(row["case"] == list(case) and row["arms"].keys() == ARMS.keys(), "case or arm drift")
        window, elapsed, _, mode = case
        family = "full" if mode == "full" else "within" if elapsed <= window else "overrun"
        base = row["arms"]["settled"]["delivered"]
        for arm, obs in row["arms"].items():
            validate(case, arm, obs)
            # Retain even broken promises in the original latency buckets.
            bucket = totals.setdefault(family, {})
            counts = bucket.setdefault(arm, dict(cases=0, calls=0, delivered=0, lost=0, shifted=0, extra=0))
            received = obs["delivered"]
            counts["cases"] += 1
            counts["calls"] += len(obs["seen"])
            counts["delivered"] += len(received)
            counts["lost"] += len(base.keys() - received.keys())
            counts["shifted"] += sum(base[k] != received[k] for k in base.keys() & received.keys())
            counts["extra"] += len(received.keys() - base.keys())
    return totals


def ceilings(rows):
    # Neither policy knows callback latency in advance. Evaluate both fixed
    # ceilings on the entire panel, then identify false promises separately.
    results = {}
    for arm, bound in (("bound1", 1), ("bound3", 3)):
        valid = [r["arms"] for r in rows if r["case"][1] <= bound]
        broken = [r["arms"] for r in rows if r["case"][1] > bound]
        require(all(row["settled"]["delivered"].items() <= row[arm]["delivered"].items()
                    for row in valid), "lost prior receipt within bound")
        results[arm] = dict(valid=len(valid), broken=len(broken),
                            lost_if_broken=sum(len(r["settled"]["delivered"].items()
                                                   - r[arm]["delivered"].items()) for r in broken),
                            delivered={k: sum(len(r[k]["delivered"]) for r in valid) for k in ("settled", arm)},
                            samples={k: sum(len(r[k]["seen"]) for r in valid) for k in ("settled", arm)})
    return results


def panel(reverse=False):
    rows = []
    samples = {arm: [] for arm in ARMS}
    names = list(ARMS)
    for index in reversed(range(len(CASES))) if reverse else range(len(CASES)):
        case = CASES[index]
        n = index % len(names)
        order = names[n:] + names[:n]
        arms = {}
        for name in reversed(order) if reverse else order:
            arms[name], cpu = trial(case, ARMS[name])
            samples[name].append(cpu)
        rows.append(dict(case=list(case), arms=arms))
    if reverse:
        rows.reverse()
        for times in samples.values():
            times.reverse()
    return rows, samples


def costs(samples):
    require(set(samples) == set(ARMS), "missing arm")
    result = {}
    for arm, values in samples.items():
        require(type(values) is list and len(values) == len(CASES)
                and all(type(v) is int and v > 0 for v in values), "invalid CPU panel")
        result[arm] = {str(p): sorted(values)[ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}
    for ref in ("settled", "restart"):
        result["ratio_" + ref] = {p: round(v / result[ref][p], 4) for p, v in result["resume"].items()}
    return result


def worker():
    ready = perf_counter_ns()
    rows, samples = panel()
    return dict(ready=ready, seed=int(os.environ["PYTHONHASHSEED"]), rows=rows, cpu_ns=samples,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def collect(seed):
    start = perf_counter_ns()
    raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_agenda_wake", "--worker"],
                                  cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=240)
    run = json.loads(raw)
    cold = run.pop("ready") - start
    return dict(run, cold_ns=cold, wall_ns=perf_counter_ns() - start)


def inputs():
    paths = ("s90_lanes/deadline_agenda.py", "s90_lanes/settled_agenda.py", "s90_lanes/proactive.py",
             "s90_lanes/catchup_agenda.py", "s90_lanes/test_agenda_wake.py",
             "scripts/export_s90_matrix.py", "scripts/calibrate_agenda_catchup.py",
             "scripts/replay_agenda_wake.py", "scripts/test_replay_agenda_wake.py",
             "reports/s90-final/v3/AGENDA-CATCHUP-r81.json")
    return {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}


def combine(runs, rows):
    result = []
    raw = encoded(rows)
    for seed, run in zip(SEEDS, runs, strict=True):
        fields = ("cold_ns", "wall_ns", "peak_kib")
        require(set(run) == {"seed", "rows", "cpu_ns", *fields} and type(run["seed"]) is int
                and run["seed"] == seed and all(type(run[f]) is int and run[f] > 0 for f in fields)
                and run["cold_ns"] < run["wall_ns"], "invalid measurement")
        require(encoded(run["rows"]) == raw, "prediction drift")
        result.append(dict(seed=seed, cpu_ns=run["cpu_ns"], costs=costs(run["cpu_ns"]),
                           prediction_sha256=sha256(raw).hexdigest(), **{f: run[f] for f in fields}))
    return result


def audit(write):
    head, files = git("rev-parse", "HEAD"), inputs()
    require(not git("status", "--short", "--", *files), "commit comparison inputs first")
    if write:
        require(not OUT.exists(), "archive already exists")
        revision = head
    else:
        archive = json.loads(OUT.read_bytes())
        revision = archive["source_commit"]
    require(type(revision) is str and len(revision) == 40 and set(revision) <= set("0123456789abcdef")
            and not git("diff", "--name-only", revision, "--", *files), "input revision drift")
    # Replay the historical scenarios under the new policy. The original
    # archive remains bound to its own revision and is never rewritten.
    base = json.loads((ROOT / "reports/s90-final/v3/AGENDA-CATCHUP-r81.json").read_bytes())
    require(encoded(calibration(reverse=True)) == encoded(base["rows"]), "R81 calibration drift")
    if write:
        runs = [collect(seed) for seed in SEEDS]
        rows = runs[0]["rows"]
    else:
        rows, _ = panel(reverse=True)
        runs = [{k: v for k, v in run.items() if k not in ("costs", "prediction_sha256")}
                for run in archive["runs"]]
        runs = [dict(r, rows=archive["rows"]) for r in runs]
    summary = score(rows)
    measurements = combine(runs, rows)
    payload = encoded(dict(schema="s90.agenda.wake.v1", source_commit=revision, inputs=files,
                           parent="11e9e9f3cb3b", prior="058c903e233b", synthetic=True,
                           host="NOT_RUN", external_calls=0, generation_calls=0,
                           rows=rows, summary=summary, ceilings=ceilings(rows), runs=measurements))
    require(inputs() == files and git("rev-parse", "HEAD") == head, "late input drift")
    if write:
        publish_json(OUT, payload, create_only=True)
    require(OUT.read_bytes() == payload, "archive drift")
    print(ceilings(rows))
    for run in measurements:
        print(run["seed"], run["costs"]["ratio_settled"], run["peak_kib"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    for name in ("write", "check", "worker"):
        modes.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(worker(), allow_nan=False))
    else:
        audit(args.write)
