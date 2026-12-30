"""Recover the actual draft transition after writer and receiver exit without replies."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch
import argparse
import json
import multiprocessing
import os
import resource
import shutil
import sqlite3
import statistics
import subprocess
import sys

from s90_lanes.capability.draft_transition import reconcile_transition
from s90_lanes.pinned_relay import PinnedRelaySession, provision_pair
from . import replay_pinned_relay as pair
from .replay_draft_relay import OPTIONS, OWNER, TARGET, panel, step
from .export_s90_matrix import publish_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/s90-final/v3/DRAFT-TRANSITION-r80.json"
CASES = ("confirmed", "claimed", "written", "verified", "replacement", "undo")
ARMS = ("lost", "known", "transition")
LOST = ("written", "replacement", "undo")
REPEATS = 40


def require(valid, message):
    if not valid:
        raise AssertionError(message)


def writer(root, binding, case):
    relay = pair.connect(root, binding, "both")
    tool = relay.drafts
    grant = tool.grant(OWNER, TARGET, tool.discover()[0], expires_utc=30)
    session = PinnedRelaySession(relay, **OPTIONS)
    _, _, body, row, _ = next(panel(True))
    choice = step(session, [row], ordinal=1)
    if case == "replacement":
        # A distinct approval and cancellation at exactly the same second and version.
        prior = tool.preview(OWNER, grant, "abandoned", deadline_utc=20, body=body)
        tool.confirm(OWNER, prior)
        tool.cancel(OWNER, prior.operation)
    review = session.preview(choice, grant, deadline_utc=20)
    session.confirm(review)
    if case == "replacement":
        later = tool.preview(OWNER, grant, "later", deadline_utc=20, body=body)
        tool.confirm(OWNER, later)
        tool.cancel(OWNER, later.operation)
    if case == "confirmed":
        os._exit(61)
    if case == "claimed":
        tool._apply = lambda *args: os._exit(62)
    if case in ("written", "replacement"):
        tool.reconcile = lambda *args: os._exit(63)
    receipt = session.execute(review)
    require(receipt.verified_version == 2, "first edit")
    if case == "verified":
        os._exit(64)
    require(case == "undo", "missed writer cut")
    grant = tool.grant(OWNER, replace(TARGET, version=2), tool.discover()[0], expires_utc=30)
    undo = tool.preview(OWNER, grant, "revert", deadline_utc=20, undo_of=receipt.operation)
    approval = tool.confirm(OWNER, undo)
    tool.reconcile = lambda *args: os._exit(65)
    tool.execute(OWNER, approval)
    raise AssertionError("missed undo cut")


def drain(root, binding):
    pair.connect(root, binding, "both").advance(2)
    os._exit(66)


def child(action, *args):
    process = multiprocessing.get_context("spawn").Process(target=action, args=args)
    process.start()
    process.join()
    return process.exitcode


def observe(root):
    with closing(sqlite3.connect(root / "data/draft.db")) as db:
        require(db.execute("PRAGMA integrity_check").fetchone() == ("ok",), "draft integrity")
        entries = db.execute("SELECT operation,version,status,digest FROM calls ORDER BY rowid").fetchall()
        effects = db.execute("SELECT version,operation,body,digest FROM revisions ORDER BY version").fetchall()
        require(db.execute("SELECT version FROM document").fetchone() == (len(effects),), "wrong head")
        require(all(v == i and sha256(body.encode()).hexdigest() == digest
                    for i, (v, _, body, digest) in enumerate(effects, 1)), "wrong revision")
        return entries, effects


def recover(root, binding, base, arm, known_op):
    relay = pair.connect(root, binding, "both")
    tool = relay.drafts
    require(relay.advance(3) is None, "receiver retained an operation")
    if arm == "lost":
        return None
    if arm == "known":
        return tool.reconcile(OWNER, known_op)
    require(known_op is None, "leaked ID")
    return reconcile_transition(tool, OWNER, base, generation=binding.generation)


def compare(root, binding, base, arm):
    entries, effects = observe(root)
    winner = effects[-1][1] if len(effects) > 1 else entries[0][0]
    with patch.object(pair.PinnedDraftRuntime, "_apply", side_effect=AssertionError("dispatch")) as apply:
        receipt = recover(root, binding, base, arm, winner if arm == "known" else None)
        tool = pair.connect(root, binding, "both").drafts
        if arm == "transition":
            require(receipt == reconcile_transition(tool, OWNER, base, generation=binding.generation),
                    "lost settlement reply")
        target = replace(TARGET, version=len(effects))
        grant = tool.grant(OWNER, target, tool.discover()[0], expires_utc=30)
        try:
            tool.preview(OWNER, grant, "new", deadline_utc=20, body="fresh")
        except ValueError as exc:
            require(str(exc) == "unresolved draft operation", "wrong preview refusal")
            blocked = True
        else:
            blocked = False
    calls, after = observe(root)
    siblings = [row for row in entries if row[0] != winner]
    require(effects == after and [row for row in calls[:len(entries)] if row[0] != winner] == siblings,
            "history changed")
    require(len(calls) == len(entries) + int(not blocked), "wrong number of calls")
    require(blocked or calls[-1][:3] == ("new", len(effects), "preview"), "missing preview")
    actual, = [row for row in calls if row[0] == winner]
    require(actual[:2] == (winner, base.version), "replaced call")
    if receipt:
        require(receipt.operation == winner and receipt.target == base and receipt.owner == OWNER
                and receipt.generation == binding.generation and receipt.digest == actual[3]
                and receipt.status == actual[2], "wrong receipt")
    return dict(operation="actual" if receipt else None, status=receipt.status if receipt else None,
                verified=receipt.verified_version if receipt else None, final=actual[2],
                blocked=blocked, dispatches=apply.call_count)


def measure(root, binding, base, known_op, samples):
    """Compare first settlement on identical copies. Do not time copy or setup."""
    for index in range(REPEATS):
        order = ("known", "transition")
        for arm in order if index % 2 == 0 else reversed(order):
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "copy"
                shutil.copytree(root, path)
                tool = pair.connect(path, binding, "both").drafts
                start = process_time_ns()
                if arm == "known":
                    receipt = tool.reconcile(OWNER, known_op)
                else:
                    receipt = reconcile_transition(tool, OWNER, base, generation=binding.generation)
                elapsed = process_time_ns() - start
                require(receipt.operation == known_op and receipt.verified_version == base.version+1,
                        "benchmark settled a different operation")
                samples[arm].append(elapsed)


def trial(case, samples=None):
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "original"
        (root / "data").mkdir(parents=True)
        (root / "host").mkdir()
        binding = provision_pair(root / "data", root / "host", OWNER, TARGET, "before")
        exits = [child(writer, root, binding, case), child(drain, root, binding)]
        entries, effects = observe(root)
        base = replace(TARGET, version=2 if case == "undo" else 1)
        actual = entries[1] if case == "replacement" else entries[-1]
        if case == "replacement":
            require(len(entries) == 3 and entries[0][2] == entries[2][2] == "cancelled"
                    and len({r[3] for r in entries}) == 1, "same-body controls")
        if case == "undo":
            require(effects[-1][2] == effects[0][2] != effects[1][2], "undo content")
        if len(effects) > 1:
            require((effects[-1][1], effects[-1][3]) == (actual[0], actual[3]), "effect proof")
        if samples is not None and case in LOST:
            measure(root, binding, base, actual[0], samples)
        arms = {}
        for arm in ARMS:
            path = Path(tmp) / arm
            shutil.copytree(root, path)
            arms[arm] = compare(path, binding, base, arm)
        return dict(case=case, exits=exits, writes=len(effects)-1, initial=actual[2], arms=arms)


def encoded(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def score(rows):
    require([row["case"] for row in rows] == list(CASES), "wrong exit panel")
    blocked = dict.fromkeys(ARMS, 0)
    for row, writer_exit in zip(rows, (61, 62, 63, 64, 63, 65), strict=True):
        case = row["case"]
        writes = 0 if case in ("confirmed", "claimed") else 2 if case == "undo" else 1
        initial = "unknown" if case in LOST else "verified_local" if writes else "cancelled"
        arms = {}
        for arm in ARMS:
            found = arm == "known" or (arm == "transition" and writes > 0)
            stalled = arm == "lost" and case in LOST
            final = "unknown" if stalled else "verified_local" if writes else "cancelled"
            arms[arm] = dict(operation="actual" if found else None, status=final if found else None,
                             verified=writes+1 if found and writes else None,
                             final=final, blocked=stalled, dispatches=0)
        expected = dict(case=case, exits=[writer_exit, 66], writes=writes, initial=initial, arms=arms)
        require(encoded(row) == encoded(expected), "incorrect receipt, state or effect for " + case)
        for arm, result in row["arms"].items():
            blocked[arm] += result["blocked"]
    return dict(blocked=blocked, writes=sum(r["writes"] for r in rows),
                dispatches=sum(a["dispatches"] for r in rows for a in r["arms"].values()))


def costs(samples):
    require(set(samples) == {"known", "transition"}, "wrong measured arms")
    size = len(LOST) * REPEATS
    summary = {}
    for arm, values in samples.items():
        require(type(values) is list and len(values) == size and
                all(type(n) is int and n > 0 for n in values), "invalid CPU observation")
        ordered = sorted(values)
        summary[arm] = {str(p): ordered[(size*p-1)//100] for p in (50, 95, 99)}
    summary["ratio"] = {p: round(t/summary["known"][p], 4) for p, t in summary["transition"].items()}
    summary["paired_median"] = round(statistics.median(
        a/b for a, b in zip(samples["transition"], samples["known"], strict=True)), 4)
    return summary


def worker():
    ready = perf_counter_ns()
    samples = dict(known=[], transition=[])
    rows = [trial(c, samples) for c in CASES]
    return dict(ready=ready, seed=int(os.environ["PYTHONHASHSEED"]), rows=rows, cpu_ns=samples,
                own_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def collect(seed):
    start = perf_counter_ns()
    raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_draft_transition", "--worker"],
                                  cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=180)
    result = json.loads(raw)
    cold = result.pop("ready") - start
    return dict(result, cold_ns=cold, wall_ns=perf_counter_ns() - start)


def inputs():
    paths = ("s90_lanes/capability/draft_transition.py", "s90_lanes/capability/test_draft_transition.py",
             "scripts/replay_draft_transition.py", "scripts/test_replay_draft_transition.py",
             "scripts/export_s90_matrix.py")
    return {**pair.inputs(), **{p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def audit(write):
    head, files = git("rev-parse", "HEAD"), inputs()
    require(not git("status", "--short", "--", *files), "commit the replay inputs")
    if write:
        require(not OUT.exists(), "archive already exists")
        revision = head
        runs = [collect(seed) for seed in pair.SEEDS]
    else:
        archive = json.loads(OUT.read_bytes())
        revision, runs = archive["source_commit"], archive["runs"]
    require(type(revision) is str and len(revision) == 40 and set(revision) <= set("0123456789abcdef")
            and not git("diff", "--name-only", revision, "--", *files), "input revision drift")
    if not write:
        observed = [trial(c) for c in reversed(CASES)]
        score(observed[::-1])
    summaries = []
    for run, seed in zip(runs, pair.SEEDS, strict=True):
        fields = ("cold_ns", "wall_ns", "own_kib", "child_kib")
        require(set(run) == {"seed", "rows", "cpu_ns", *fields} and type(run["seed"]) is int
                and run["seed"] == seed and all(type(run[f]) is int and run[f] > 0 for f in fields)
                and run["cold_ns"] < run["wall_ns"], "process evidence")
        outcome = score(run["rows"])
        if not write:
            require(encoded(observed[::-1]) == encoded(run["rows"]), "reverse replay differs")
        summaries.append(dict(outcome, cost=costs(run["cpu_ns"])))
        print(seed, outcome, summaries[-1]["cost"]["ratio"], run["own_kib"], run["child_kib"])
    data = encoded(dict(schema="s90.draft.transition.v1", source_commit=revision, inputs=files,
                        parent="afe4bb7844f3", synthetic=True, real_tools="NOT_RUN", generation_calls=0,
                        external_calls=0, runs=runs, summaries=summaries))
    require(files == inputs() and head == git("rev-parse", "HEAD"), "late input drift")
    if write:
        publish_json(OUT, data, create_only=True)
    require(OUT.read_bytes() == data, "noncanonical evidence")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    for name in ("worker", "write", "check"):
        modes.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.worker:
        print(encoded(worker()).decode(), end="")
    else:
        audit(args.write)
