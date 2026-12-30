"""Recount supported differences on the frozen R54 panel and tied-source cases."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
from hashlib import sha256
from itertools import product
import json
import os
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_lanes.dream_contrast import ContrastDreamWorker
from s90_lanes.dream_worker import DreamWorker
from scripts.export_s90_matrix import publish_json
from scripts.replay_dream_lineage import ROOT, SEEDS, digest, encode, git, require
from scripts.replay_dream_worker import (BINDING, EVENTS, OUTPUT as ORIGINAL, feasible,
                                         inspect_packet, panel as original_panel, quantiles)

OUT = ORIGINAL.with_name("DREAM-CONTRAST-r83.json")
ARMS = ("parent", "time_only", "subject_only", "contrast")


def tied(sign="positive", extra="live", changes="time"):
    """Keep the two newest observations identical on person and time."""
    a, b, c = [dict(e, id=k, at_utc=300, subject="甲", polarity=sign)
               for e, k in zip(EVENTS, "abc", strict=True)]
    c.update(subject="甲" if changes == "time" else "乙",
             at_utc=300 if changes == "person" else 200)
    if extra == "withdrawn":
        c.update(state="withdrawn", version=2)
    if extra == "opposite":
        c["polarity"] = "negated" if sign == "positive" else "positive"
    return [a, b, c]


def calibration():
    a, b, c = tied(changes="person")
    return [[a, dict(b, at_utc=200)], [a, b, c], [a, b], [a, c]]


def cases():
    for rows in original_panel():
        yield "r54", rows
    for sign, extra, changes, fallback in product(
            ("positive", "negated"), ("live", "opposite", "withdrawn"),
            ("person", "time", "both"), ("none", "person", "time")):
        rows = tied(sign, extra, changes)
        if fallback != "none":
            rows.append(dict(rows[0], id="d", version=3, at_utc=100,
                             subject="丙" if fallback == "person" else "甲"))
        yield "tied", rows


class _Ablation:
    """Project through the same worker, removing one way to resolve a tie."""

    def __init__(self, session, arm):
        self.session, self.arm = session, arm

    def project(self, events, requests, *, now_utc):
        rows = {e["id"]: e for e in events}
        for i, r in enumerate(requests):
            if r["kind"] != "recombination":
                continue
            left, right = (rows[k] for k in r["sources"])
            if left["subject"] != right["subject"]:
                continue
            if self.arm == "time_only":
                requests[i] = dict(r, at_utc=right["at_utc"])
            else:
                for e in sorted(events, key=lambda e: (-e["at_utc"], e["id"])):
                    if (e["state"] == "active" and e["polarity"] == left["polarity"]
                            and e["subject"] != left["subject"]):
                        requests[i] = dict(r, sources=[left["id"], e["id"]], subject=e["subject"])
                        break
        return self.session.project(events, requests, now_utc=now_utc)


def expected(events, association, arm):
    """Enumerate all legal right-hand observations with a fixed left source."""
    first, second = (ref[0] for ref in association["sources"])
    live = sorted((e for e in events if e["state"] == "active"
                   and e["polarity"] == association["polarity"] and e["id"] != first),
                  key=lambda e: (-e["at_utc"], e["id"]))
    require(live[0]["id"] == second, "unexpected parent ordering")
    who, when = association["subject"], association["at_utc"]
    for witness in live:
        if witness["subject"] != who:
            return witness, witness["subject"], when
        if arm in ("time_only", "contrast") and witness["at_utc"] != when:
            return witness, who, witness["at_utc"]
        if arm in ("parent", "time_only"):
            break
    return live[0], who, when


def validate(events, parent, packet, arm):
    require(arm in ARMS and inspect_packet(events, packet) == feasible(events), "incomplete packet")
    require(encode({k: v for k, v in packet.items() if k != "candidates"}) ==
            encode({k: v for k, v in parent.items() if k != "candidates"}), "reality drift")
    delta, association = [], None
    for old, new in zip(parent["candidates"], packet["candidates"], strict=True):
        if old["kind"] != "recombination":
            require(encode(old) == encode(new), "unrelated change")
            if old["kind"] == "association":
                association = old
            continue
        require(association is not None, "missing association")
        witness, who, when = expected(events, association, arm)
        refs = [association["sources"][0], [witness["id"], witness["version"]]]
        require(set(new) == set(association) and encode(new["sources"]) == encode(refs)
                and new["subject"] == who and type(new["at_utc"]) is int and new["at_utc"] == when
                and new["polarity"] == association["polarity"], "wrong recombination")
        delta = [new["sources"][1], who, when]
    return delta


def panel(*, seed=11, smoke=False, reverse=False):
    entries = [("smoke", rows) for rows in calibration()] if smoke else list(cases())
    records, samples = [None] * len(entries), {arm: [] for arm in ARMS}
    with ExitStack() as stack:
        workers = {}
        for arm in ARMS:
            cls = ContrastDreamWorker if arm == "contrast" else DreamWorker
            bg = stack.enter_context(closing(cls(**BINDING, clock=lambda: 400)))
            if arm in ("time_only", "subject_only"):
                bg._session = _Ablation(bg._session, arm)
            workers[arm] = bg
        for rev, i in enumerate(reversed(range(len(entries))) if reverse else range(len(entries)), 1):
            group, rows = entries[i]
            before = digest(rows)
            shift = (i + SEEDS.index(seed)) % len(ARMS)
            order = ARMS[shift:] + ARMS[:shift]
            packets = {}
            for arm in (order[::-1] if reverse else order):
                worker = workers[arm]
                start = process_time_ns()
                worker.submit(rows, revision=rev, expires_utc=410)
                require(worker.wait(5), "worker timeout")
                packets[arm] = worker.take(revision=rev)
                samples[arm].append(process_time_ns() - start)
            base = packets["parent"]
            require(digest(rows) == before, "snapshot changed")
            choices = {a: validate(rows, base, packets[a], a) for a in ARMS}
            left = next(([c["subject"], c["at_utc"]] for c in base["candidates"]
                         if c["kind"] == "association"), [])
            records[i] = dict(group=group, input_sha256=before, branches=len(base["candidates"]),
                              parent_sha256=digest(base), contrast_sha256=digest(packets["contrast"]),
                              left=left, choices=choices)
    return records, samples


def recount(row, events):
    """Find the achievable changes from the input alone, even if all policies fail."""
    live = sorted((e for e in events if e["state"] == "active"),
                  key=lambda e: (-e["at_utc"], e["id"]))
    pairs = [(a, b) for i, a in enumerate(live) for b in live[i+1:] if a["polarity"] == b["polarity"]]
    dimensions = sum(len({e[k] for e in live}) > 1 for k in ("subject", "at_utc"))
    require(row["branches"] == 2 * bool(live) + 2 * bool(pairs) + dimensions
            and set(row["choices"]) == set(ARMS), "coverage drift")
    if not pairs:
        require(not row["left"] and not any(row["choices"].values())
                and row["parent_sha256"] == row["contrast_sha256"], "pair without evidence")
        return False
    first, second = pairs[0]
    anchor = [first["subject"], first["at_utc"]]
    require(anchor == row["left"] and row["choices"]["parent"] ==
            [[second["id"], second["version"]], second["subject"], first["at_utc"]], "wrong parent")
    return any(a == first and [b["subject"], b["at_utc"]] != anchor for a, b in pairs)


def summary(rows):
    catalogue = {("smoke", digest(e)): e for e in calibration()}
    if any(row["group"] != "smoke" for row in rows):
        catalogue.update({(g, digest(e)): e for g, e in cases()})
    keys = [(r["group"], r["input_sha256"]) for r in rows]
    require(len(set(keys)) == len(rows) and set(keys) <= catalogue.keys(), "unknown or repeated input")
    possible = {key: recount(row, catalogue[key]) for key, row in zip(keys, rows, strict=True)}
    result = {}
    for group in sorted({row["group"] for row in rows}):
        subset = [r for r in rows if r["group"] == group]
        pairs = [r for r in subset if r["left"]]
        unavoidable = separated = 0
        misses = Counter(dict.fromkeys(ARMS, 0))
        for row in pairs:
            same = {a: row["left"] == v[1:] for a, v in row["choices"].items()}
            if possible[group, row["input_sha256"]]:
                require(not same["contrast"], "available contrast lost")
            else:
                require(all(same.values()), "unsupported change")
            if not same["parent"]:
                require(len({encode(v) for v in row["choices"].values()}) == 1, "displaced pair")
                separated += 1
            elif all(same.values()):
                unavoidable += 1
            else:
                misses.update(a for a in ARMS if same[a])
            require((row["parent_sha256"] == row["contrast_sha256"]) ==
                    (row["choices"]["parent"] == row["choices"]["contrast"]), "packet identity")
        result[group] = dict(cases=len(subset), branches=sum(r["branches"] for r in subset),
                             pairs=len(pairs), unavoidable=unavoidable, separated=separated,
                             avoidable=dict(misses))
    return result


def costs(samples, size):
    require(set(samples) == set(ARMS) and all(type(v) is list and len(v) == size
            and all(type(n) is int and n > 0 for n in v) for v in samples.values()), "invalid samples")
    return {a: quantiles(v) for a, v in samples.items()}


def check_parent(rows, runs):
    observed = [(r["input_sha256"], r["parent_sha256"]) for r in rows if r["group"] == "r54"]
    for seed, run in zip(SEEDS, runs, strict=True):
        expected_pairs = [(r["input_sha256"], r["packets"]["background"]) for r in run["evidence"]["rows"]]
        require(run["seed"] == seed and observed == expected_pairs, "historical parent drift")


def verify_run(run, rows, seed):
    fields = {"cold_ns", "wall_ns", "peak_kib", "seed"}
    require(set(run) == fields | {"prediction_sha256", "cpu_ns"}
            and all(type(run[k]) is int and run[k] > 0 for k in fields)
            and run["seed"] == seed and run["cold_ns"] < run["wall_ns"]
            and run["prediction_sha256"] == digest(rows), "invalid process evidence")
    return dict(run, costs=costs(run["cpu_ns"], len(rows)))


def worker():
    ready = perf_counter_ns()
    seed = int(os.environ["PYTHONHASHSEED"])
    rows, samples = panel(seed=seed)
    return dict(ready=ready, seed=seed, cpu_ns=samples, prediction_sha256=digest(rows),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def collect(seed):
    start = perf_counter_ns()
    raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_dream_contrast", "--worker"],
                                  cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=90)
    result = json.loads(raw)
    cold = result.pop("ready") - start
    return dict(result, cold_ns=cold, wall_ns=perf_counter_ns() - start)


def inputs():
    from scripts.replay_dream_worker import inputs as parent_inputs
    old = parent_inputs()
    require(json.loads(ORIGINAL.read_bytes())["inputs"] == old, "historical inputs changed")
    extra = (ORIGINAL.relative_to(ROOT).as_posix(), "s90_lanes/dream_contrast.py",
             "s90_lanes/test_dream_contrast.py", "s90_lanes/test_dream_people.py",
             "scripts/replay_dream_contrast.py", "scripts/test_replay_dream_contrast.py")
    return {**old, **{p: sha256((ROOT / p).read_bytes()).hexdigest() for p in extra}}


def audit(write):
    head, files = git("rev-parse", "HEAD"), inputs()
    require(not git("status", "--short", "--", *files), "commit inputs before comparison")
    if write:
        require(not OUT.exists(), "comparison already exists")
        revision = head
    else:
        archive = json.loads(OUT.read_bytes())
        revision = archive["source_commit"]
    require(type(revision) is str and len(revision) == 40 and set(revision) <= set("0123456789abcdef")
            and not git("diff", "--name-only", revision, "--", *files), "revision drift")
    rows, _ = panel(reverse=True)
    check_parent(rows, json.loads(ORIGINAL.read_bytes())["runs"])
    if write:
        runs = [collect(seed) for seed in SEEDS]
    else:
        runs = [{k: v for k, v in run.items() if k != "costs"} for run in archive["runs"]]
    verified = [verify_run(run, rows, seed) for run, seed in zip(runs, SEEDS, strict=True)]
    doc = dict(schema="s90.dream.contrast.v1", parent="5af457c27d81", source_commit=revision,
               inputs=files, rows=rows, summary=summary(rows), runs=verified, synthetic=True,
               host="NOT_RUN", generation_calls=0, external_calls=0)
    raw = (json.dumps(doc, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    require(inputs() == files and git("rev-parse", "HEAD") == head, "late drift")
    if write:
        publish_json(OUT, raw, create_only=True)
    require(OUT.read_bytes() == raw, "archive drift")
    print(digest(rows)[:12], doc["summary"])
    for run in verified:
        print(run["seed"], run["costs"], run["peak_kib"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for flag in ("write", "check", "worker", "smoke"):
        mode.add_argument("--" + flag, action="store_true")
    args = cli.parse_args()
    if args.worker:
        print(json.dumps(worker(), allow_nan=False))
    elif args.smoke:
        rows, _ = panel(smoke=True)
        require(encode(rows) == encode(panel(smoke=True, reverse=True)[0]), "calibration drift")
        print(summary(rows))
    else:
        audit(args.write)
