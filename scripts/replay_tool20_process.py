"""Local draft consent at six quiescent fork boundaries. Use disposable databases only."""
import argparse
from hashlib import sha256
import json
from math import isfinite
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import replay_tool20 as base
from scripts.export_s90_matrix import publish_json
from scripts.replay_tool20 import OWNER, PAYLOAD, TARGET
from s90_lanes.capability import api, local_draft as draft
from s90_lanes.capability.runtime import ToolRuntime


PHASES = ("preview", "confirmed", "claimed", "written", "verified", "cancelled")
SEEDS = (0, 37, 193)
ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "reports/s90-final/v3/TOOL20.json"
OUTPUT = OLD.with_name("TOOL20-r34.json")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def denied(actions, *, inherited):
    names = []
    for name, action in actions.items():
        try:
            action()
        except ValueError as exc:
            require(("another process" in str(exc)) == inherited, f"wrong refusal for {name}")
            names.append(name)
        else:
            raise ValueError(f"unexpected acceptance of {name}")
    return names


def child(pipe, path, generation, tools, ticket, approval, simulate):
    def attempts(runtime):
        calls = dict(read=lambda: runtime.read(OWNER, ticket.grant),
                     confirm=lambda: runtime.confirm(OWNER, ticket))
        if approval is not None:
            calls["execute"] = lambda: runtime.execute(OWNER, approval)
        return calls

    inherited = dict(attempts(tools), discover=tools.discover, simulate=simulate,
                     inspect=lambda: tools.inspect(OWNER, "first"),
                     cancel=lambda: tools.cancel(OWNER, "first"), revoke=lambda: tools.revoke(OWNER),
                     reconcile=lambda: tools.reconcile(OWNER, "first"))
    with patch.object(api, "_mock_call", wraps=api._mock_call) as sink, \
            patch.object(draft, "_database", wraps=draft._database) as opens:
        rejected = denied(inherited, inherited=True)
        require(opens.call_count == sink.call_count == 0, "inherited dispatch or storage access")
    fresh = base.local(path, generation)
    audit = fresh.inspect(OWNER, "first").status
    refused = denied(attempts(fresh), inherited=False)
    pipe.send(dict(rejected=rejected, inherited_calls=sink.call_count, inherited_opens=opens.call_count,
                   audit=audit, fresh_denied=refused))
    pipe.close()


def fork_probe(*args):
    context = multiprocessing.get_context("fork")
    read, write = context.Pipe(duplex=False)
    with read, write:
        task = context.Process(target=child, args=(write, *args))
        task.start()
        write.close()
        try:
            task.join(10)
            require(task.exitcode == 0 and read.poll(), "failed or stalled fork control")
            return read.recv()
        finally:
            if task.is_alive():
                task.kill()
                task.join()
            task.close()


def simulation():
    registry = base.manager()
    handle, = registry.discover()
    tools = ToolRuntime(registry)
    tools.publish(TARGET)
    grant = tools.grant(OWNER, TARGET, (handle,))
    fields = {handle: {"body": PAYLOAD}}
    ticket = tools.preview(OWNER, grant, "first", ("revision",), fields)
    confirmed = tools.confirm(OWNER, ticket, fields)
    return lambda: tools.simulate(OWNER, confirmed, fields)


def scenario(path, phase):
    generation = draft.provision(path, OWNER, TARGET)
    tools = base.local(path, generation)
    ticket = tools.preview(OWNER, base.authorize(tools), "first", deadline_utc=20, body=PAYLOAD)
    approval = None if phase == "preview" else tools.confirm(OWNER, ticket)
    if phase in ("claimed", "written"):
        cut = "_apply" if phase == "claimed" else "reconcile"
        with patch.object(tools, cut, side_effect=InterruptedError):
            try:
                tools.execute(OWNER, approval)
            except InterruptedError:
                pass
            else:
                raise ValueError("missed interruption")
    elif phase == "verified":
        tools.execute(OWNER, approval)
    elif phase == "cancelled":
        tools.cancel(OWNER, "first")

    simulate = simulation()
    before = base.snapshot(path)
    contents = path.read_bytes()
    result = fork_probe(path, generation, tools, ticket, approval, simulate)
    require(contents == path.read_bytes() and before == base.snapshot(path), "child changed database")
    require(before["statuses"] == {"first": result["audit"]}, "child audit disagrees with SQL")
    with patch.object(api, "_mock_call", wraps=api._mock_call) as calls:
        receipt = simulate()
        require(receipt.status == "simulated_only" and simulate() == receipt and calls.call_count == 1,
                "parent simulation did not complete exactly once")
    if approval is None:
        approval = tools.confirm(OWNER, ticket)
    if phase == "claimed":
        tools.cancel(OWNER, "first")
    if phase == "written":
        tools.reconcile(OWNER, "first")
    parent = tools.execute(OWNER, approval)
    require(parent == tools.execute(OWNER, approval), "duplicate receipt changed")
    after = base.snapshot(path)
    require(after["statuses"] == {"first": parent.status}, "parent receipt disagrees with SQL")
    return dict(phase=phase, before=before, after=after, parent_calls=calls.call_count, **result)


def panel(smoke=False):
    require(__debug__, "base replay requires checks enabled")
    with TemporaryDirectory() as tmp:
        return [scenario(Path(tmp) / f"{phase}.db", phase) for phase in (PHASES[:2] if smoke else PHASES)]


def encoded(doc):
    return (json.dumps(doc, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def check_panel(rows):
    def state(status, written):
        return dict(version=2 if written else 1, operations=["first"] if written else [],
                    statuses={"first": status})

    expected = []
    for phase, status in zip(PHASES, ("preview", "confirmed", "unknown", "unknown",
                                      "verified_local", "cancelled"), strict=True):
        missing = ["read", "confirm"] if phase == "preview" else ["read", "confirm", "execute"]
        cancelled = phase in ("claimed", "cancelled")
        expected.append(dict(phase=phase, before=state(status, phase in ("written", "verified")),
                             after=state("cancelled" if cancelled else "verified_local", not cancelled),
                             parent_calls=1, inherited_calls=0, inherited_opens=0, audit=status,
                             fresh_denied=missing, rejected=missing + ["discover", "simulate", "inspect",
                                                                     "cancel", "revoke", "reconcile"]))
    require(encoded(rows) == encoded(expected), "unexpected process authority or revision")


def check_resources(costs, seed):
    def positive(x):
        return type(x) in (int, float) and isfinite(x) and x > 0

    require(all(type(costs.get(k)) is int for k in ("seed", "samples", "effects", "store_bytes", "peak_rss_kib"))
            and costs["seed"] == seed and costs["samples"] == costs["effects"] == 100, "seed or effect count")
    require(all(positive(costs.get(k)) for k in ("store_bytes", "peak_rss_kib", "pairs_per_second",
                                                "provision_to_first_ms")), "invalid resource measurement")
    for name in ("edit_wall_ms", "edit_cpu_ms", "redelivery_wall_ms"):
        values = costs.get(name)
        require(isinstance(values, list) and len(values) == 3 and all(map(positive, values))
                and values == sorted(values), "invalid latency percentiles")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def inputs():
    paths = [OLD.relative_to(ROOT).as_posix(), "scripts/replay_tool20.py", "scripts/replay_tool20_process.py",
             "scripts/test_replay_tool20_process.py", "scripts/export_s90_matrix.py"]
    paths.extend(f"s90_lanes/capability/{name}.py" for name in
                 ("api", "runtime", "local_draft", "quarantine", "test_local_draft", "test_runtime"))
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}


def worker():
    rows = panel()
    check_panel(rows)
    report = base.run()
    old = json.loads(OLD.read_bytes())
    for name in ("controls", "cuts", "host", "external_calls", "generation_calls", "messages"):
        require(encoded(report[name]) == encoded(old[name]), f"restart control changed: {name}")
    costs = dict(report["resources"], seed=int(os.environ["PYTHONHASHSEED"]))
    return dict(resources=costs, rows=rows, python=report["python"], sqlite=report["sqlite"],
                restart_sha256=sha256(encoded([report["controls"], report["cuts"]])).hexdigest())


def measure():
    commit, sources = git("rev-parse", "HEAD"), inputs()
    runs = []
    for seed in SEEDS:
        raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_tool20_process", "--worker"],
                                      cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED=str(seed)), timeout=90)
        runs.append(json.loads(raw))
    return dict(schema="s90.tool20.process.v1", source_commit=commit, source_sha256=sources, host="NOT_RUN",
                scope="local SQLite and in-process simulator, quiescent fork only", runs=runs)


def verify(doc):
    require(doc["schema"] == "s90.tool20.process.v1" and doc["host"] == "NOT_RUN"
            and doc["scope"] == "local SQLite and in-process simulator, quiescent fork only"
            and doc["source_sha256"] == inputs() and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]),
            "scope or sources changed")
    require(len(doc["runs"]) == len(SEEDS), "missing worker")
    old = json.loads(OLD.read_bytes())
    restart = sha256(encoded([old["controls"], old["cuts"]])).hexdigest()
    for seed, run in zip(SEEDS, doc["runs"], strict=True):
        check_panel(run["rows"])
        check_resources(run["resources"], seed)
        require(run["restart_sha256"] == restart and all(type(run.get(k)) is str and run[k].strip()
                for k in ("python", "sqlite")), "missing runtime or restart controls")
    check_panel(panel())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(), allow_nan=False))
        return
    if args.write:
        require(not git("status", "--short", "--", *inputs()), "commit replay inputs first")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure()
    verify(doc)
    if args.write:
        require(doc["source_commit"] == git("rev-parse", "HEAD") and doc["source_sha256"] == inputs(),
                "inputs changed during replay")
        publish_json(OUTPUT, encoded(doc), create_only=True)
    for run in doc["runs"]:
        print(run["resources"], "denied", sum(len(r["rejected"]) for r in run["rows"]))


if __name__ == "__main__":
    main()
