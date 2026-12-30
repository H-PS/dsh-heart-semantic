"""Exercise an interrupted draft settlement and a competing local receiver."""
import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import resource
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes.capability.pinned_draft import _state
from s90_lanes.capability.quarantine import RecoveryError
from scripts import replay_draft_transition as prior
from scripts.replay_draft_transition import (
    ARMS, LOST, OWNER, ROOT, TARGET, encoded, git, pair, provision_pair,
    publish_json, reconcile_transition, require,
)

OUT = ROOT / "reports/s90-final/v3/DRAFT-CONTENTION-r81.json"
CUTS = ("before", "after")
REPEATS = 20


def receiver(root, binding, now):
    return pair.connect(root, binding, "both", now=now).drafts


def settle(tool, binding, base):
    return reconcile_transition(tool, OWNER, base, generation=binding.generation)


def interruptee(root, binding, base, cut, channel):
    """Stop immediately either side of the real two-database commit."""
    tool = receiver(root, binding, 11)
    connect = sqlite3.connect

    class Interrupted(sqlite3.Connection):
        def commit(self):
            doc = self.execute("SELECT * FROM document").fetchone()
            pin = self.execute("SELECT digest FROM keeper.latest").fetchone()[0]
            calls = self.execute("SELECT status,settled FROM calls WHERE version=? "
                                 "AND status!='cancelled'", (base.version,)).fetchall()
            require(self.in_transaction and [tuple(c) for c in calls] == [("verified_local", 11)]
                    and doc["watermark"] == 11 and _state(self, doc) == pin, "wrong exit boundary")
            channel.send("pending")
            require(channel.poll(30) and channel.recv() == "release", "no competing receiver")
            if cut == "before":
                os._exit(71)
            super().commit()
            require(not self.in_transaction and cut == "after", "missing commit")
            os._exit(72)

    with patch.object(sqlite3, "connect", lambda *a, **kw: connect(*a, factory=Interrupted, **kw)), \
            patch.object(type(tool), "_apply", side_effect=AssertionError("dispatch")):
        settle(tool, binding, base)
    raise AssertionError("missed settlement cut")


def contested_exit(root, binding, base, cut):
    """Require actual SQLITE_BUSY while the first receiver holds the transaction."""
    ctx = multiprocessing.get_context("spawn")
    channel, peer = ctx.Pipe()
    process = ctx.Process(target=interruptee, args=(root, binding, base, cut, peer))
    process.start()
    peer.close()
    try:
        require(channel.poll(30) and channel.recv() == "pending", "no pending transaction")
        connect = sqlite3.connect

        def immediate(*args, **kwargs):
            kwargs["timeout"] = 0
            return connect(*args, **kwargs)

        competitor = receiver(root, binding, 12)
        with patch.object(sqlite3, "connect", immediate), \
                patch.object(type(competitor), "_apply", side_effect=AssertionError("dispatch")):
            try:
                settle(competitor, binding, base)
            except RecoveryError as error:
                cause = error.__cause__
                busy = (isinstance(cause, sqlite3.OperationalError)
                        and cause.sqlite_errorcode == sqlite3.SQLITE_BUSY)
                require(busy, "failure unrelated to lock contention")
            else:
                raise AssertionError("receipt before commit")
        channel.send("release")
        process.join(30)
        require(process.exitcode == (71 if cut == "before" else 72), "wrong settlement exit")
        return process.exitcode, busy
    finally:
        channel.close()
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()


def snapshot(root):
    # Observe both databases before allowing any further host clock advance.
    entries, effects = prior.observe(root)
    with closing(sqlite3.connect(root / "data/draft.db")) as db:
        db.row_factory = sqlite3.Row
        db.execute("ATTACH DATABASE ? AS keeper", (str(root / "host/draft.latest"),))
        require(db.execute("PRAGMA keeper.integrity_check").fetchone()[0] == "ok", "keeper integrity")
        doc = db.execute("SELECT * FROM document").fetchone()
        pin = db.execute("SELECT digest FROM keeper.latest").fetchone()[0]
        require(_state(db, doc) == pin, "unpaired commit")
        calls = {r["operation"]: dict(r) for r in db.execute("SELECT * FROM calls")}
    require(len(entries) == len(calls), "lost call")
    return dict(doc), calls, effects


def retry(root, binding, base, arm, known_op=None):
    relay = pair.connect(root, binding, "both", now=12)
    require(relay.advance(3) is None, "drained identifier unexpectedly available")
    tool = relay.drafts
    if arm == "known":
        return tool.reconcile(OWNER, known_op)
    require(known_op is None, "identifier leaked")
    if arm == "transition":
        return settle(tool, binding, base)
    require(arm == "lost", "unrecognized recovery")
    return None


def validate_receipt(receipt, row):
    """Double reads can agree while both misreport a persisted field."""
    observed = (receipt.operation, receipt.target.version, receipt.digest, receipt.undo_of,
                receipt.epoch, receipt.expires_utc, receipt.deadline_utc, receipt.previewed_utc,
                receipt.confirmed_utc, receipt.claimed_utc, receipt.settled_utc, receipt.status)
    fields = ("operation", "version", "digest", "undo_of", "epoch", "expires", "deadline",
              "previewed", "confirmed", "claimed", "settled", "status")
    require(encoded(observed) == encoded([row[k] for k in fields]), "receipt differs from journal")


def compare(root, binding, base, arm, initial):
    doc, calls, effects = initial
    version, op, _, digest = effects[-1]
    with patch.object(pair.PinnedDraftRuntime, "_apply", side_effect=AssertionError("dispatch")) as apply:
        receipt = retry(root, binding, base, arm, op if arm == "known" else None)
        tool = receiver(root, binding, 13)
        if receipt is not None:
            repeat = settle(tool, binding, base) if arm == "transition" else tool.reconcile(OWNER, op)
            require(receipt == repeat and receipt.operation == op and receipt.owner == OWNER
                    and receipt.generation == binding.generation and receipt.target == base
                    and receipt.digest == digest and receipt.undo_of == calls[op]["undo_of"]
                    and receipt.verified_version == version, "wrong or unstable receipt")
        grant = tool.grant(OWNER, replace(TARGET, version=version), tool.discover()[0], expires_utc=30)
        try:
            tool.preview(OWNER, grant, "next", deadline_utc=20, body="fresh")
        except ValueError as exc:
            require(str(exc) == "unresolved draft operation", "other preview rejection")
            blocked = True
        else:
            blocked = False
    latest, end, revisions = snapshot(root)
    require(latest == dict(doc, watermark=13, epoch=doc["epoch"] + 1, expires=30)
            and revisions == effects, "changed draft or revisions")
    if not blocked:
        new = end.pop("next")
        require(new["status"] == "preview" and new["version"] == version
                and new["claimed"] is None and new["confirmed"] is None, "unexpected next operation")
    final = end[op]
    expected = calls.copy()
    if receipt:
        validate_receipt(receipt, final)
        expected[op] = dict(calls[op], status="verified_local", settled=receipt.settled_utc)
    require(end == expected, "altered call history")
    return dict(blocked=blocked, operation="actual" if receipt else None,
                verified=receipt.verified_version if receipt else None,
                settled=final["settled"], status=final["status"], dispatches=apply.call_count)


def measure(root, binding, base, actual, cut, samples):
    for i in range(REPEATS):
        for arm in (("known", "transition") if i % 2 == 0 else ("transition", "known")):
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "copy"
                shutil.copytree(root, path)
                tool = receiver(path, binding, 12)
                start = process_time_ns()
                result = tool.reconcile(OWNER, actual) if arm == "known" else settle(tool, binding, base)
                elapsed = process_time_ns() - start
                require(result.operation == actual and result.verified_version == base.version + 1
                        and result.settled_utc == (12 if cut == "before" else 11), "cost sample drift")
                samples[arm].append(elapsed)


def trial(case, samples=None, *, reverse=False):
    require(case in LOST, "no written claim")
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "original"
        (root / "data").mkdir(parents=True)
        (root / "host").mkdir()
        binding = provision_pair(root / "data", root / "host", OWNER, TARGET, "before")
        exits = [prior.child(prior.writer, root, binding, case), prior.child(prior.drain, root, binding)]
        doc, calls, effects = snapshot(root)
        base = replace(TARGET, version=2 if case == "undo" else 1)
        op = effects[-1][1]
        require(doc["watermark"] == 10 and calls[op]["status"] == "unknown"
                and calls[op]["settled"] is None and calls[op]["version"] == base.version
                and calls[op]["digest"] == effects[-1][3], "missing unacknowledged revision")
        if case == "replacement":
            require(set(calls) == {"abandoned", op, "later"} and len(calls) == 3
                    and all(calls[k]["status"] == "cancelled" for k in ("abandoned", "later"))
                    and len({r["digest"] for r in calls.values()}) == 1, "wrong siblings")
        if case == "undo":
            require(calls[op]["undo_of"] == effects[1][1]
                    and effects[-1][2] == effects[0][2] != effects[1][2], "wrong undo")
        rows = []
        for cut in reversed(CUTS) if reverse else CUTS:
            path = Path(tmp) / cut
            shutil.copytree(root, path)
            code, busy = contested_exit(path, binding, base, cut)
            initial = snapshot(path)
            state, current, revisions = initial
            expected = calls.copy()
            if cut == "after":
                expected[op] = dict(calls[op], settled=11, status="verified_local")
            require(state == dict(doc, watermark=11 if cut == "after" else 10)
                    and current == expected and revisions == effects, "partial settlement")
            if samples is not None:
                measure(path, binding, base, op, cut, samples)
            arms = {}
            for arm in reversed(ARMS) if reverse else ARMS:
                copy = Path(tmp) / (cut + arm)
                shutil.copytree(path, copy)
                arms[arm] = compare(copy, binding, base, arm, initial)
            rows.append(dict(case=case, cut=cut, prior_exits=exits, exit=code, busy=busy,
                             writes=len(effects)-1, watermark=state["watermark"],
                             status=current[op]["status"], settled=current[op]["settled"], arms=arms))
        return rows


def check_row(row, case, cut):
    require(case in LOST and cut in CUTS, "unknown panel")
    committed = cut == "after"
    writes = 2 if case == "undo" else 1
    expected = dict(case=case, cut=cut, prior_exits=[65 if case == "undo" else 63, 66],
                    exit=72 if committed else 71, busy=True, writes=writes,
                    watermark=11 if committed else 10, settled=11 if committed else None,
                    status="verified_local" if committed else "unknown", arms={})
    for arm in ARMS:
        blocked = arm == "lost" and not committed
        expected["arms"][arm] = dict(blocked=blocked, operation=None if arm == "lost" else "actual",
                                     verified=None if arm == "lost" else writes+1, dispatches=0,
                                     settled=11 if committed else None if blocked else 12,
                                     status="unknown" if blocked else "verified_local")
    require(encoded(row) == encoded(expected), "incorrect crash outcome for " + case + "/" + cut)


def score(rows):
    panel = [(case, cut) for case in LOST for cut in CUTS]
    require(type(rows) is list and len(rows) == len(panel), "missing or duplicated cut")
    for row, (case, cut) in zip(rows, panel, strict=True):
        check_row(row, case, cut)
    return dict(blocked={arm: sum(row["arms"][arm]["blocked"] for row in rows) for arm in ARMS},
                busy=sum(row["busy"] for row in rows),
                preserved=sum(row["arms"]["transition"]["settled"] == 11 for row in rows),
                recovered=sum(row["arms"]["transition"]["settled"] == 12 for row in rows),
                dispatches=sum(a["dispatches"] for row in rows for a in row["arms"].values()))


def worker():
    ready = perf_counter_ns()
    samples = dict(known=[], transition=[])
    rows = [row for case in LOST for row in trial(case, samples)]
    return dict(ready=ready, seed=int(os.environ["PYTHONHASHSEED"]), rows=rows, cpu_ns=samples,
                own_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def collect(seed):
    start = perf_counter_ns()
    raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_draft_contention", "--worker"],
                                  cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=180)
    result = json.loads(raw)
    cold = result.pop("ready") - start
    return dict(result, cold_ns=cold, wall_ns=perf_counter_ns() - start)


def inputs():
    paths = ("scripts/replay_draft_contention.py", "scripts/test_replay_draft_contention.py")
    return {**prior.inputs(), **{p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}}


def summarize(run, seed):
    fields = ("cold_ns", "wall_ns", "own_kib", "child_kib")
    require(set(run) == {"seed", "rows", "cpu_ns", *fields} and type(run["seed"]) is int
            and run["seed"] == seed and all(type(run[f]) is int and run[f] > 0 for f in fields)
            and run["cold_ns"] < run["wall_ns"], "process evidence")
    require(REPEATS * len(CUTS) == prior.REPEATS, "unpaired CPU panel")
    return dict(score(run["rows"]), cost=prior.costs(run["cpu_ns"]))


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
        reversed_rows = [row for case in reversed(LOST) for row in trial(case, reverse=True)]
        score(reversed_rows[::-1])
    summaries = []
    for run, seed in zip(runs, pair.SEEDS, strict=True):
        summary = summarize(run, seed)
        if not write:
            require(encoded(reversed_rows[::-1]) == encoded(run["rows"]), "reverse replay differs")
        summaries.append(summary)
        print(seed, summary["blocked"], summary["busy"], summary["cost"]["ratio"],
              run["own_kib"], run["child_kib"])
    data = encoded(dict(schema="s90.draft.contention.v1", source_commit=revision, inputs=files,
                        parent="afe4bb7844f3", candidate="1aad981700b6", synthetic=True,
                        real_tools="NOT_RUN", generation_calls=0, external_calls=0,
                        runs=runs, summaries=summaries))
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
