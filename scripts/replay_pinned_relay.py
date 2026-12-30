"""Paired disposable draft/relay restorations with an independently spawned receiver."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from hashlib import sha256
from itertools import product
import json
from math import isfinite
from multiprocessing import get_context
import os
from pathlib import Path
import re
import resource
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts import replay_draft_relay as base
from scripts.export_s90_matrix import publish_json
from scripts.replay_draft_relay import OWNER, TARGET, OPTIONS, ROOT, distribution, encoded, require, revision
from s90_lanes.capability.local_draft import LocalDraftRuntime
from s90_lanes.capability.pinned_draft import PinnedDraftRuntime
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.pinned_relay import PinnedRelay, PinnedRelaySession, provision_pair

OUTPUT = ROOT/"reports/s90-final/v3/DRAFT-PAIR-r52.json"
ARMS = ("relay", "document", "delivery", "both")
SEEDS = (11, 23, 47)
DOC = ("revoke", "replace", "expire", "cancel", "claimed_revoke")
HEAD = ("timeout", "claimed_timeout")
DUAL = ("drained", "claimed_drained")
POSITIVE = ("normal", "written")
SCOPE = dict(schema="s90.draft.pair.v1", parent="3c745b8", arms=list(ARMS),
             real_tools="NOT_RUN", external_calls=0, generation_calls=0,
             scope="one synthetic R49 instruction, private stores, independent local receiver")


def panel(smoke):
    cases = [("normal", "none"), ("written", "none")]
    if smoke:
        return cases + [("revoke", "doc"), ("timeout", "head"), ("drained", "both")]
    return cases + list(product(DOC+HEAD+DUAL, ("none", "doc", "head", "both")))


def late(arm, event, reset):
    doc = reset in ("doc", "both") and arm in ("relay", "delivery")
    head = reset in ("head", "both") and arm in ("relay", "document")
    return (event in DOC and doc) or (event in HEAD and head) or (event in DUAL and doc and head)


def ablate(arm):
    # Disable a single guard only in a disposable fixture. Keep the same
    # generation, initial authorization, sequence checks and final veto.
    if arm == "document":
        return patch.object(PinnedRelay, "_head", base.DraftRelay._head)
    if arm == "delivery":
        return patch.object(PinnedDraftRuntime, "_transaction", LocalDraftRuntime._transaction)
    return nullcontext()


def connect(root, binding, arm, now=10):
    manager = base.CapabilityManager((base.DRAFT,))
    manager.install(base.DRAFT.provider, base.DRAFT)
    data = root/"data"
    if arm == "relay":
        generation, creation = binding
        tool = LocalDraftRuntime(manager, data/"draft.db", generation, clock=lambda: now)
        return base.DraftRelay(data/"relay.db", creation, tool, OWNER)
    return PinnedRelay(data, root/"host", binding, OWNER, manager, clock=lambda: now)


def prepare(root, arm):
    data, host = root/"data", root/"host"
    data.mkdir()
    host.mkdir()
    if arm == "relay":
        gen = base.provision(data/"draft.db", OWNER, TARGET, "before")
        creation = base.provision_relay(data/"relay.db", base.local(data/"draft.db", gen), OWNER)
        binding = gen, creation
    else:
        binding = provision_pair(data, host, OWNER, TARGET, "before")
    relay = connect(root, binding, arm)
    tool = relay._drafts
    grant = tool.grant(OWNER, TARGET, tool.discover()[0], expires_utc=30)
    session = base.RelayedDraftSession if arm == "relay" else PinnedRelaySession
    return binding, tool, grant, session(relay, **OPTIONS)


def receive(root, binding, arm, event, op):
    start = process_time_ns()
    mode = event.removeprefix("claimed_")
    with ablate(arm):
        relay = connect(root, binding, arm, now=20 if mode == "expire" else 10)
        tool = relay._drafts
        if mode == "revoke":
            tool.revoke(OWNER)
        elif mode == "replace":
            tool.grant(OWNER, TARGET, tool.discover()[0], expires_utc=31)
        elif mode == "expire":
            require(tool.inspect(OWNER, op).status == "confirmed", "unexpected pre-expiry state")
        elif mode == "cancel":
            require(tool.cancel(OWNER, op).status == "cancelled", "peer could not cancel")
        elif mode == "timeout":
            with patch.object(tool, "cancel", side_effect=TimeoutError):
                try:
                    relay.advance(2)
                except TimeoutError:
                    pass
                else:
                    raise ValueError("missed timeout")
        else:
            require(mode in ("written", "drained"), "unknown event")
            expected = "unknown" if mode == "written" else "cancelled"
            require(relay.advance(2).status == expected, "wrong receiver outcome")
    return os.getpid(), process_time_ns()-start, resource.getrusage(0).ru_maxrss


def sql(path, query):
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        return db.execute(query).fetchall()


def attempt(root, arm, event, reset, peer):
    path, head = root/"data/draft.db", root/"data/relay.db"
    binding, tool, grant, session = prepare(root, arm)
    _, _, body, row, _ = next(base.panel(True))
    work, pauses = [], []
    start, cpu = perf_counter_ns(), process_time_ns()
    choice = base.step(session, [row], ordinal=1)
    require(not choice["execution_authorized"] and not choice["executed"]
            and not choice["shadow"]["pas"]["packet"]["generation_calls"], "silent authority")
    review = session.preview(choice, grant, deadline_utc=20)
    require(review.body == body, "review changed")
    session.confirm(review)

    def signal():
        # Time receiver processing but exclude copying and restoring files.
        before, used = perf_counter_ns(), process_time_ns()
        prior = path.read_bytes(), head.read_bytes()
        pauses.append((perf_counter_ns()-before, process_time_ns()-used))
        result = peer.submit(receive, root, binding, arm, event, review.operation).result(timeout=20)
        require(result[0] != os.getpid(), "receiver must run independently")
        work.append(result)
        before, used = perf_counter_ns(), process_time_ns()
        require((prior[0] != path.read_bytes()) == (event in DOC+DUAL)
                and (prior[1] != head.read_bytes()) == (event in HEAD+DUAL+("written",)),
                "wrong fixture transition")
        if reset in ("doc", "both"):
            path.write_bytes(prior[0])
        if reset in ("head", "both"):
            head.write_bytes(prior[1])
        pauses.append((perf_counter_ns()-before, process_time_ns()-used))

    def intercept(name):
        original = getattr(tool, name)
        def call(*args):
            signal()
            return original(*args)
        return patch.object(tool, name, call)

    guard = nullcontext()
    if event.startswith("claimed_"):
        guard = intercept("_apply")
    elif event == "written":
        guard = intercept("reconcile")
    elif event != "normal":
        signal()
    with guard:
        try:
            result = session.execute(review).status
        except RecoveryError as error:
            require(str(error) in ("relay watermark mismatch", "draft watermark mismatch"),
                    "unexpected recovery failure")
            result = str(error)
        except ValueError as error:
            require(str(error) in ("superseded draft delivery", "draft clock regression",
                                   "stale or missing draft permission"), "unexpected refusal")
            result = str(error)
    timing = ((perf_counter_ns()-start-sum(p[0] for p in pauses))/1e6,
              (process_time_ns()-cpu+sum(w[1] for w in work)-sum(p[1] for p in pauses))/1e6)
    require(len(work) == int(event != "normal"), "peer action lost or repeated")
    revisions = sql(path, "SELECT version,operation,body FROM revisions ORDER BY version")
    writes = len(revisions)-1
    require(writes == int(late(arm, event, reset) or event in POSITIVE) and
            revisions == [(1, None, "before")] + [(2, review.operation, body)]*writes
            and sql(path, "SELECT version FROM document") == [(1+writes,)]
            and (result == "verified_local") == bool(writes), "wrong effect or report")
    [(operation, status)] = sql(path, "SELECT operation,status FROM calls")
    require(operation == review.operation and (status == "verified_local") == bool(writes),
            "wrong persisted outcome")
    size = sum(p.stat().st_size for d in ("host", "data") for p in (root/d).iterdir())
    return dict(result=result, status=status, writes=writes), timing, size, work


def worker(seed, smoke=False):
    require(seed in SEEDS, "unknown seed")
    samples = {a: [] for a in ARMS}
    sizes = dict.fromkeys(ARMS, 0)
    rows, actions = [], []
    start = perf_counter_ns()
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as peer:
        pid = peer.submit(os.getpid).result(20)
        cold = (perf_counter_ns()-start)/1e6
        for i, (event, reset) in enumerate(panel(smoke)):
            offset = (i+SEEDS.index(seed)) % len(ARMS)
            outcomes = {}
            for arm in ARMS[offset:] + ARMS[:offset]:
                with TemporaryDirectory() as folder, ablate(arm):
                    record, time, size, work = attempt(Path(folder), arm, event, reset, peer)
                    outcomes[arm] = record
                    samples[arm].append(time)
                    sizes[arm] = max(sizes[arm], size)
                    actions.extend(work)
            rows.append(dict(event=event, reset=reset, outcomes=outcomes))
    require(all(item[0] == pid for item in actions), "peer changed")
    def totals(positive):
        return {a: sum(row["outcomes"][a]["writes"] for row in rows
                       if (row["event"] in POSITIVE) == positive) for a in ARMS}
    proof = dict(rows=rows, late=totals(False), preserved=totals(True),
                 peer_actions=len(actions), trace_sha256=sha256(encoded(rows)).hexdigest())
    metrics = {a: dict(distribution(times), per_second=1000*len(times)/sum(t[0] for t in times),
                       store_bytes=sizes[a]) for a,times in samples.items()}
    return dict(seed=seed, evidence=proof, metrics=metrics, peer_start_ms=cold,
                rss_kib=resource.getrusage(0).ru_maxrss, peer_rss_kib=max(v[2] for v in actions))


def verify_run(run, seed, reference, smoke):
    cases = panel(smoke)
    n = len(cases)
    require(type(run["seed"]) is int and run["seed"] == seed
            and encoded(run["evidence"]) == encoded(reference)
            and [tuple(row[k] for k in ("event", "reset")) for row in reference["rows"]] == cases
            and len(set(cases)) == (5 if smoke else 38)
            and reference["trace_sha256"] == sha256(encoded(reference["rows"])).hexdigest()
            and reference["peer_actions"] == 4*(n-1)
            and [reference["late"][a] for a in ARMS] == ([3,1,1,0] if smoke else [16,4,10,0])
            and reference["preserved"] == dict.fromkeys(ARMS, 2), "invalid recovery evidence")
    require(all(type(run[k]) is int and run[k] > 0 for k in ("rss_kib", "peer_rss_kib"))
            and set(run["metrics"]) == set(ARMS)
            and all(type(run[k]) in (int,float) and isfinite(run[k]) for k in ("peer_start_ms", "elapsed_ms"))
            and 0 < run["peer_start_ms"] < run["elapsed_ms"], "invalid worker metrics")
    for arm, metric in run["metrics"].items():
        require(type(metric["samples"]) is int and metric["samples"] == n
                and type(metric["store_bytes"]) is int
                and all(type(x) in (float,int) and isfinite(x) and x > 0 for x in metric.values())
                and all(metric[f"{k}_p50_ms"] <= metric[f"{k}_p95_ms"] <= metric[f"{k}_p99_ms"]
                        <= run["elapsed_ms"] for k in ("wall","cpu"))
                and 1000*n/metric["per_second"] <= run["elapsed_ms"], "invalid sample or cost")
        for item in reference["rows"]:
            record = item["outcomes"][arm]
            wrote = item["event"] in POSITIVE or late(arm, item["event"], item["reset"])
            require(type(record["writes"]) is int and record["writes"] == int(wrote)
                    and (record["result"] == "verified_local") == wrote
                    and (record["status"] == "verified_local") == wrote, "wrong stored effect")


def inputs():
    files = ("s90_lanes/capability/pinned_draft.py", "s90_lanes/pinned_relay.py",
             "s90_lanes/test_pinned_relay.py", "scripts/replay_pinned_relay.py",
             "scripts/test_pinned_relay_comparison.py")
    return {**base.inputs(), **{n: sha256((ROOT/n).read_bytes()).hexdigest() for n in files}}


def measure(smoke):
    before, files, runs = revision(), inputs(), []
    for seed in SEEDS[:1] if smoke else SEEDS:
        args = [sys.executable, "-B", "-m", "scripts.replay_pinned_relay", "--worker"]
        start = perf_counter_ns()
        raw = subprocess.check_output(args + (["--smoke"] if smoke else []), cwd=ROOT, timeout=180,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        elapsed = (perf_counter_ns()-start)/1e6
        run = json.loads(raw)
        ready = run.pop("ready")
        runs.append(dict(run, cold_ms=(ready-start)/1e6, elapsed_ms=elapsed))
    require(before == revision() and files == inputs(), "inputs changed during replay")
    return dict(SCOPE, source_commit=before, inputs=files, runs=runs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for key in ("write", "smoke", "check"):
        mode.add_argument("--"+key, action="store_true")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        ready = perf_counter_ns()
        result = worker(int(os.environ["PYTHONHASHSEED"]), args.smoke)
        print(json.dumps(dict(result, ready=ready), allow_nan=False))
        return
    if not (args.check or args.write or args.smoke):
        cli.error("choose --check, --write or --smoke")
    if args.write:
        require(not subprocess.check_output(["git","status","--short","--", *inputs()], cwd=ROOT),
                "commit inputs first")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    require(all(encoded(doc[k]) == encoded(v) for k,v in SCOPE.items()) and doc["inputs"] == inputs()
            and re.fullmatch("[a-f0-9]{40}", doc["source_commit"]), "scope drift")
    proof = worker(11, args.smoke)["evidence"]
    for run, seed in zip(doc["runs"], SEEDS[:1] if args.smoke else SEEDS, strict=True):
        verify_run(run, seed, proof, args.smoke)
        require(type(run["cold_ms"]) in (float,int) and 0 < run["cold_ms"] < run["elapsed_ms"],
                "missing cold startup")
    if args.write:
        require(revision() == doc["source_commit"] and doc["inputs"] == inputs(), "late drift")
        publish_json(OUTPUT, encoded(doc), create_only=True)
    if args.check:
        require(encoded(doc) == OUTPUT.read_bytes(), "noncanonical evidence")
    print(len(proof["rows"]), proof["late"], proof["preserved"], proof["trace_sha256"][:12])


if __name__ == "__main__":
    main()
