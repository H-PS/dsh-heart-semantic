"""Deterministic two-process delivery cuts in disposable local draft stores."""
import argparse
from contextlib import closing, contextmanager, nullcontext
from hashlib import sha256
from math import isfinite
from multiprocessing import get_context
import json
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

from scripts.export_s90_matrix import publish_json
from scripts.replay_draft_behavior import (ROOT, SEEDS, cases, digest, distribution,
                                            require, revision, session, step)
from s90_integrated.schema import ContractError
from s90_lanes.behavior import operation_id
from s90_lanes.capability.api import CapabilityManager
from s90_lanes.capability.local_draft import DRAFT, LocalDraftRuntime, provision
from s90_lanes.capability.runtime import Principal, Target
from s90_lanes.draft_behavior import DraftBehaviorSession
from s90_lanes.draft_relay import DraftRelay, RelayedDraftSession, provision_relay

OUTPUT = ROOT / "reports/s90-final/v3/DRAFT-RELAY-r49.json"
ARM = ("local", "cancel", "ordinal", "relay")
CUTS = ("choice", "preview", "confirmed", "dispatch", "claimed", "written")
SCOPE = dict(schema="s90.draft.relay.v1", host="NOT_RUN", blind="NOT_RUN",
             scope="synthetic private draft, single PAS writer and a separate local receiver",
             external_calls=0, generation_calls=0)
OWNER = Principal("reader", "thread")
TARGET = Target("thread", "note", 1)
OPTIONS = dict(agent="voice", zone="UTC", tokenizer="characters", count_tokens=len, budget_tokens=1024)


def panel(smoke):
    groups = {}
    for mode, body, row, tail in cases(False):
        groups.setdefault(mode, []).append((body, row, tail))
    controls = groups.pop("complete")
    for item in controls[:1] if smoke else controls:
        yield "complete", "complete", *item
    if smoke:
        for i, cut in enumerate(("choice", "claimed", "written")):
            mode = tuple(groups)[i]
            yield mode, cut, *groups[mode][i]
    else:
        for i, (mode, examples) in enumerate(groups.items()):
            for j, cut in enumerate(CUTS):
                yield mode, cut, *examples[(i + j) % len(examples)]


def local(path, generation):
    manager = CapabilityManager((DRAFT,))
    manager.install(DRAFT.provider, DRAFT)
    return LocalDraftRuntime(manager, path, generation, clock=lambda: 10)


def receive(command):
    arm, path, generation, head, creation, op, crash = command
    tool = local(path, generation)
    if arm == "local":
        return None
    if arm == "cancel":
        return tool.cancel(OWNER, op).status if op else None
    relay = DraftRelay(head, creation, tool, OWNER)
    if arm == "ordinal":
        # Ablation: advance visibility only. No active cancellation or write guard.
        with relay._head() as (db, row):
            require(row["ordinal"] == 1 and row["operation"] == op, "wrong initial head")
            db.execute("UPDATE relay SET ordinal=2")
        return None
    if crash:
        method = {41: "cancel", 42: "inspect"}[crash]
        with patch.object(tool, method, side_effect=lambda *args: os._exit(crash)):
            relay.advance(2)
        raise AssertionError("process cut missed")
    receipt = relay.advance(2)
    return receipt.status if receipt else None


def responder(pipe):
    with pipe:
        pipe.send(os.getpid())
        while (command := pipe.recv()) is not None:
            cpu = process_time_ns()
            response = receive(command)
            pipe.send((response, process_time_ns() - cpu, resource.getrusage(0).ru_maxrss))


@contextmanager
def receiver():
    ctx = get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=responder, args=(child,))
    proc.start()
    child.close()
    try:
        require(parent.poll(15) and parent.recv() == proc.pid != os.getpid(), "receiver did not start")
        def remote(command):
            parent.send(command)
            require(parent.poll(15), "receiver timeout")
            return parent.recv()
        yield remote
        parent.send(None)
        proc.join(15)
        require(proc.exitcode == 0, "receiver failed")
    finally:
        parent.close()
        if proc.is_alive():
            proc.kill()
            proc.join()
        proc.close()


def exit_receiver(command):
    process = get_context("spawn").Process(target=receive, args=(command,))
    process.start()
    try:
        process.join(15)
        require(process.exitcode == command[-1], "wrong child exit")
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        process.close()
    return None, 0, 0


def attempt(root, arm, case, remote, crash=0):
    mode, cut, body, row, tail = case
    path, head = root / "draft.db", root / "delivery.db"
    gen = provision(path, OWNER, TARGET, "before")
    tool = local(path, gen)
    grant = tool.grant(OWNER, TARGET, tool.discover()[0], expires_utc=30)
    operation = operation_id(OWNER.space, row, row["text"])
    relayed = arm in ("relay", "ordinal", "unprotected")
    creation = provision_relay(head, tool, OWNER) if relayed else None
    if relayed:
        relay = DraftRelay(head, creation, tool, OWNER)
        if arm != "relay":
            relay._writable = lambda *args: nullcontext(True)
        live = RelayedDraftSession(relay, **OPTIONS)
    else:
        live = DraftBehaviorSession(drafts=tool, scope=OWNER.space, self_speaker=OWNER.actor, **OPTIONS)
    # The read-only projection of the full dialogue is identical in all arms.
    # Only custody metadata, never the grant or text, goes to the second process.
    shadow = session(**OPTIONS)
    first = step(shadow, [row])
    events = []
    def signal(where):
        if where == cut:
            require(not events and tail is not None, "second delivery repeated")
            events.append(remote((arm, path, gen, head, creation, None if cut == "choice" else operation, crash)))

    def intercept(method, where):
        original = getattr(tool, method)
        def call(*args, **kwargs):
            signal(where)
            return original(*args, **kwargs)
        return patch.object(tool, method, call)

    start, cpu = perf_counter_ns(), process_time_ns()
    choice = step(live, [row], **({"ordinal": 1} if relayed else {}))
    require(not choice["execution_authorized"] and not choice["executed"]
            and choice["local_edit"]["operation"] == operation
            and choice["shadow"] == first["shadow"], "unexpected authority or PAS")
    terminal = None
    phase = "preview"
    signal("choice")
    with intercept("execute", "dispatch"), intercept("_apply", "claimed"), intercept("reconcile", "written"):
        try:
            review = live.preview(choice, grant, deadline_utc=20)
            require(review.operation == operation and review.body == body, "wrong review")
            phase = "confirmation"
            signal("preview")
            live.confirm(review)
            phase = "execution"
            signal("confirmed")
            terminal = live.execute(review).status
        except ValueError as exc:
            superseded = type(exc) is ContractError and str(exc) == "superseded draft delivery"
            closed = arm == "cancel" and cut == "preview" and str(exc) == "closed operation"
            if not (superseded or closed):
                raise
            terminal = "denied_" + phase
    require(len(events) == int(tail is not None), "missed intervention")
    reply, remote_cpu, rss = events[0] if events else (None, 0, 0)
    elapsed = ((perf_counter_ns()-start)/1e6, (process_time_ns()-cpu+remote_cpu)/1e6)
    if crash:
        before_retry = tool.inspect(OWNER, operation).status
        relay.advance(2)
    after = step(shadow, [row, tail]) if tail else None
    views = [v["shadow"] for v in (choice, after) if v is not None]
    require(all(not v["pas"]["packet"]["generation_calls"] for v in views), "unexpected generation")
    with closing(sqlite3.connect(path)) as db:
        calls = db.execute("SELECT operation,status FROM calls").fetchall()
        revisions = db.execute("SELECT version,operation,body FROM revisions ORDER BY version").fetchall()
        version, = db.execute("SELECT version FROM document").fetchone()
    wrote = len(revisions) > 1
    status = calls[0][1] if calls else "absent"
    require(calls == ([] if status == "absent" else [(operation, status)])
            and (status == "verified_local") == wrote and version == 1 + int(wrote)
            and revisions == [(1, None, "before")] + ([(2, operation, body)] if wrote else []),
            "draft effect or receipt changed")
    outcome = dict(terminal=terminal, status=status, receiver=reply, writes=int(wrote))
    if crash:
        outcome.update(before_retry=before_retry)
    return (outcome, digest(views), elapsed, rss, path.stat().st_size, head.stat().st_size if relayed else 0)


def crash_panel():
    case = next(row for row in panel(True) if row[1] == "claimed")
    results = []
    for code in (41, 42):
        row = dict(exit=code)
        for arm in ("unprotected", "relay"):
            with TemporaryDirectory() as tmp:
                outcome = attempt(Path(tmp), arm, case, exit_receiver, code)[0]
            unprotected = code == 41 and arm == "unprotected"
            require(outcome["before_retry"] == ("verified_local" if unprotected else
                                                "unknown" if code == 41 else "cancelled")
                    and outcome["status"] == ("verified_local" if unprotected else "cancelled"),
                    "interrupted drain changed")
            row[arm] = outcome["status"]
        results.append(row)
    return results


def expected(arm, cut):
    active = cut in ("dispatch", "claimed")
    wrote = (cut in ("complete", "written") or arm == "local"
             or arm == "cancel" and cut == "choice" or arm == "ordinal" and active)
    status = "verified_local" if wrote else "absent" if cut == "choice" else "cancelled"
    if arm == "ordinal" and cut in ("preview", "confirmed"):
        status = cut  # This ablation rejects the callback without cancelling the durable row.
    terminal = status
    if not wrote:
        if cut in ("choice", "preview"):
            terminal = "denied_preview" if cut == "choice" else "denied_confirmation"
        elif cut == "confirmed" and arm != "cancel":
            terminal = "denied_execution"
    reply = None
    if arm in ("relay", "cancel") and cut not in ("choice", "complete"):
        reply = "unknown" if cut == "written" else "cancelled"
    return dict(status=status, terminal=terminal, receiver=reply, writes=int(wrote))


def worker(seed, smoke=False):
    start = perf_counter_ns()
    rows, costs = [], {a: [] for a in ARM}
    sizes = {a: [0, 0] for a in ARM}
    child_rss = 0
    warm = step(session(**OPTIONS), [next(panel(True))[3]])
    require(warm["shadow"]["pas"]["packet"]["generation_calls"] == 0, "warmup generated")
    with receiver() as remote:
        cold_ms = (perf_counter_ns()-start)/1e6
        for i, case in enumerate(panel(smoke)):
            mode, cut = case[:2]
            outcomes, projections = {}, set()
            offset = (i + SEEDS.index(seed)) % len(ARM)
            for arm in ARM[offset:] + ARM[:offset]:
                with TemporaryDirectory() as tmp:
                    outcome, projection, elapsed, rss, store, head = attempt(Path(tmp), arm, case, remote)
                require(outcome == expected(arm, cut), f"{arm} {cut} outcome changed {outcome}")
                outcomes[arm] = outcome
                projections.add(projection)
                costs[arm].append(elapsed)
                sizes[arm] = [max(store, sizes[arm][0]), max(head, sizes[arm][1])]
                child_rss = max(rss, child_rss)
            require(len(projections) == 1, "projection disagreement")
            rows.append(dict(mode=mode, cut=cut, input_sha256=digest(case), pas_sha256=projections.pop(),
                             outcomes=outcomes))
    late = [r for r in rows if r["cut"] not in ("complete", "written")]
    def writes(cases):
        return {a: sum(r["outcomes"][a]["writes"] for r in cases) for a in ARM}
    evidence = dict(cases=len(rows), rows=rows, late=writes(late), writes=writes(rows),
                    generation_calls=0, process_cuts=[] if smoke else crash_panel())
    metrics = {a: dict(distribution(costs[a]), store_bytes=sizes[a][0], relay_bytes=sizes[a][1],
                       per_second=1000*len(rows)/sum(t[0] for t in costs[a])) for a in ARM}
    return dict(seed=seed, evidence=evidence, metrics=metrics, cold_ms=cold_ms,
                issuer_rss_kib=resource.getrusage(0).ru_maxrss, receiver_rss_kib=child_rss)


def inputs():
    panel_file = "scripts/draft_relay_inputs.txt"
    files = (ROOT / panel_file).read_text().splitlines()
    require(len(files) == 82 and files == sorted(set(files)), "draft comparison input manifest")
    for name in files:
        require(re.fullmatch(r"(?:baselines|s90_lanes|s90_integrated|scripts)/[\w/]+\.(py|txt|json)", name)
                and not re.search(r"/(?:source|holdout|notice|copying|license)", name, re.I)
                and (ROOT / name).resolve() == ROOT / name, "unexpected input path")
    files.extend((panel_file, "scripts/replay_draft_relay.py", "scripts/test_replay_draft_relay.py",
                  "scripts/replay_draft_behavior.py", "scripts/export_s90_matrix.py",
                  "s90_lanes/draft_relay.py", "s90_lanes/test_draft_relay.py"))
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in files}


def encoded(record):
    return (json.dumps(record, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()


def measure(smoke=False):
    before, files = revision(), inputs()
    runs = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        cmd = [sys.executable, "-B", "-m", "scripts.replay_draft_relay", "--worker"]
        start = perf_counter_ns()
        raw = subprocess.check_output(cmd + (["--smoke"] if smoke else []), cwd=ROOT, timeout=180,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        runs.append(dict(json.loads(raw), elapsed_ms=(perf_counter_ns()-start)/1e6))
    require(before == revision() and files == inputs(), "comparison changed during measurement")
    return dict(SCOPE, source_commit=before, inputs=files, runs=runs)


def verify(doc, evidence, smoke=False):
    require(all(encoded(doc[k]) == encoded(v) for k, v in SCOPE.items())
            and doc["inputs"] == inputs() and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]),
            "scope or input drift")
    seeds = SEEDS[:1] if smoke else SEEDS
    require(len(doc["runs"]) == len(seeds), "missing runs")
    n = len(list(panel(smoke)))
    for run, seed in zip(doc["runs"], seeds, strict=True):
        require(type(run["seed"]) is int and run["seed"] == seed and encoded(run["evidence"]) == encoded(evidence)
                and run["metrics"].keys() == set(ARM), "paired evidence mismatch")
        require(all(type(run[k]) is int and run[k] > 0 for k in ("issuer_rss_kib", "receiver_rss_kib"))
                and all(type(run[k]) in (int, float) and isfinite(run[k]) for k in ("elapsed_ms", "cold_ms"))
                and 0 < run["cold_ms"] < run["elapsed_ms"], "missing process resources")
        for arm, record in run["metrics"].items():
            require(type(record["samples"]) is int and record["samples"] == n
                    and type(record["store_bytes"]) is int and record["store_bytes"] > 0
                    and type(record["relay_bytes"]) is int
                    and (record["relay_bytes"] > 0 if arm in ("ordinal", "relay") else record["relay_bytes"] == 0),
                    "missing storage or denominator")
            require(all(type(v) in (float, int) and isfinite(v) and v > 0 for k, v in record.items()
                        if k != "relay_bytes") and record["first_ms"] <= run["elapsed_ms"]
                    and all(record[f"{k}_p50_ms"] <= record[f"{k}_p95_ms"] <= record[f"{k}_p99_ms"]
                            <= run["elapsed_ms"] for k in ("wall", "cpu"))
                    and 0 < 1000*n/record["per_second"] <= run["elapsed_ms"], "invalid time or throughput")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    for action in ("smoke", "write", "check"):
        mode.add_argument("--"+action, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(int(os.environ["PYTHONHASHSEED"]), args.smoke), allow_nan=False))
        return
    if not (args.smoke or args.write or args.check):
        parser.error("specify --smoke, --write or --check")
    if args.write:
        require(not subprocess.check_output(["git", "status", "--short", "--", *inputs()], cwd=ROOT),
                "commit draft comparison inputs first")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    evidence = worker(SEEDS[0], args.smoke)["evidence"]
    verify(doc, evidence, args.smoke)
    if args.write:
        require(revision() == doc["source_commit"] and inputs() == doc["inputs"], "inputs changed")
        publish_json(OUTPUT, encoded(doc), create_only=True)
    print(evidence["cases"], evidence["late"], evidence["writes"], digest(evidence)[:12])


if __name__ == "__main__":
    main()
