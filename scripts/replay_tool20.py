"""TOOL20 offline restart controls, forced process exits and measured local edits."""
from __future__ import annotations

import argparse
from contextlib import closing, contextmanager
from dataclasses import replace
from hashlib import sha256
import json
import math
import multiprocessing
import os
from pathlib import Path
import resource
import sqlite3
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes.capability import api, local_draft as draft, runtime, quarantine
from s90_lanes.capability.quarantine import Quarantine
from s90_lanes.capability.runtime import Principal, Target, ToolRuntime

OWNER = Principal("owner", "room")
TARGET = Target("room", "doc", 1)
PAYLOAD = "本地草稿 🎈"
CASES = ("repeat", "cancel", "change", "lost")
CUTS = ("claim_uncommitted", "claimed", "write_uncommitted", "written")
EXIT = 65


def manager():
    registry = api.CapabilityManager((draft.DRAFT,))
    registry.install(draft.DRAFT.provider, draft.DRAFT)
    return registry


def local(path, generation):
    return draft.LocalDraftRuntime(manager(), path, generation, clock=lambda: 10)


def authorize(tools, version=1):
    handle, = tools.discover()
    return tools.grant(OWNER, replace(TARGET, version=version), handle, expires_utc=30)


def prepare(tools, grant, op="first", text=PAYLOAD):
    ticket = tools.preview(OWNER, grant, op, deadline_utc=20, body=text)
    return tools.confirm(OWNER, ticket)


def snapshot(path):
    # Independent of the runtime's inspect/reconcile, include the committed document.
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        version, = db.execute("SELECT version FROM document").fetchone()
        history = db.execute("SELECT version,operation,body,digest FROM revisions ORDER BY version").fetchall()
        assert len(history) == version and [r[0] for r in history] == list(range(1, version+1))
        assert all(sha256(body.encode()).hexdigest() == digest for _, _, body, digest in history)
        status = dict(db.execute("SELECT operation,status FROM calls"))
        assert history[0][1:3] == (None, "")
        assert all(op in status and body == PAYLOAD for _, op, body, _ in history[1:])
    return dict(version=version, operations=[r[1] for r in history[1:]], statuses=status)


def simulate(store, case, second):
    registry = manager()
    handle, = registry.discover()
    tools = ToolRuntime(registry, quarantine=Quarantine(store.path, store.generation))
    tools.publish(TARGET)
    grant = tools.grant(OWNER, TARGET, (handle,))
    fields = {handle: {"body": "changed" if second and case == "change" else PAYLOAD}}
    ticket = tools.preview(OWNER, grant, "first", ("revision",), fields)
    approval = tools.confirm(OWNER, ticket, fields)
    with patch.object(api, "_mock_call", wraps=api._mock_call) as calls:
        if case == "lost" and not second:
            calls.side_effect = TimeoutError
        if case == "cancel" and not second:
            tools.cancel(OWNER, ticket)
        try:
            receipt = tools.simulate(OWNER, approval, fields)
            assert not receipt.executed
            return dict(status=receipt.status, calls=calls.call_count)
        except ValueError as error:
            assert second and case == "lost" and "unresolved" in str(error)
            return dict(status="blocked", calls=calls.call_count)


def control(root, case):
    store = Quarantine.provision(root / (case+".mock"))
    parent = [simulate(store, case, second) for second in (False, True)]
    assert parent[1]["calls"] == int(case != "lost")
    assert parent[0]["calls"] == int(case != "cancel")
    path = root / (case+".db")
    gen = draft.provision(path, OWNER, TARGET)
    tools = local(path, gen)
    approval = prepare(tools, authorize(tools))
    if case == "cancel":
        tools.cancel(OWNER, "first")
    with patch.object(tools, "_apply", wraps=tools._apply) as apply:
        if case == "lost":
            apply.side_effect = TimeoutError
        try:
            tools.execute(OWNER, approval)
        except TimeoutError:
            assert case == "lost"
        receipt = tools.inspect(OWNER, "first")
        assert receipt == tools.execute(OWNER, approval)
        first = dict(status=receipt.status, calls=apply.call_count)
    before = snapshot(path)
    assert first["calls"] == int(case != "cancel")
    assert before["operations"] == (["first"] if case in ("repeat", "change") else [])
    assert first["status"] == {"cancel": "cancelled", "lost": "unknown"}.get(case, "verified_local")
    tools = local(path, gen)
    assert tools.reconcile(OWNER, "first") == receipt
    grant = authorize(tools, before["version"])
    with patch.object(tools, "_apply", wraps=tools._apply) as apply:
        try:
            approval = prepare(tools, grant, text="changed" if case == "change" else PAYLOAD)
            tools.execute(OWNER, approval)
        except ValueError as error:
            assert ("unresolved" if case == "lost" else "conflict") in str(error)
        else:
            raise AssertionError("closed or unresolved operation reused")
        second = dict(status=tools.inspect(OWNER, "first").status, calls=apply.call_count)
    assert second["calls"] == 0 and snapshot(path) == before
    return dict(case=case, simulator=parent, local=[first, second], database=before)


def crash(path, gen, cut):
    """Exit without Python cleanup on either side of the two durable commits."""
    tools = local(path, gen)
    approval = prepare(tools, authorize(tools))
    database = draft._database

    @contextmanager
    def traced(file):
        with database(file) as db:
            pending = False

            def observe(sql):
                nonlocal pending
                if ((cut == "claim_uncommitted" and sql.startswith("UPDATE calls SET status='unknown'"))
                        or (cut == "write_uncommitted" and sql.startswith("INSERT INTO revisions"))):
                    pending = True
                if pending and sql == "COMMIT":
                    os._exit(EXIT)
            db.set_trace_callback(observe)
            yield db

    if cut == "claimed":
        tools._apply = lambda *args: os._exit(EXIT)
    if cut == "written":
        tools.reconcile = lambda *args: os._exit(EXIT)
    with patch.object(draft, "_database", traced):
        tools.execute(OWNER, approval)
    raise AssertionError("missed fault")


def cut_test(root, cut):
    path = root / (cut+".db")
    gen = draft.provision(path, OWNER, TARGET)
    process = multiprocessing.get_context("spawn").Process(target=crash, args=(path, gen, cut))
    process.start()
    process.join(20)
    if process.is_alive():
        process.kill()
        process.join()
        raise AssertionError("child hung")
    assert process.exitcode == EXIT
    tools = local(path, gen)
    first = tools.inspect(OWNER, "first")
    expected = "confirmed" if cut == "claim_uncommitted" else "unknown"
    assert first.status == expected
    before = snapshot(path)
    written = cut == "written"
    assert before["operations"] == (["first"] if written else [])
    with patch.object(tools, "_apply", side_effect=AssertionError) as apply:
        result = tools.reconcile(OWNER, "first")
        assert result.status == ("verified_local" if written else expected)
        assert result.verified_version == (2 if written else None)
        for _ in range(3):
            assert tools.reconcile(OWNER, "first") == result
        terminal = tools.cancel(OWNER, "first")
        assert terminal.status == ("verified_local" if written else "cancelled")
        apply.assert_not_called()
    after = snapshot(path)
    assert before["operations"] == after["operations"]
    return dict(cut=cut, child_exit=process.exitcode, before=before, after=after,
                reconciliation=result.status, recovery_calls=apply.call_count)


def distribution(values):
    values = sorted(values)
    return [round(values[math.ceil(p*len(values))-1]/1e6, 5) for p in (.50, .95, .99)]


def benchmark(root, samples):
    path = root / "bench.db"
    start = perf_counter_ns()
    tools = local(path, draft.provision(path, OWNER, TARGET))
    cpu, wall, redelivery = [], [], []
    for n in range(samples):
        t, c = perf_counter_ns(), process_time_ns()
        approval = prepare(tools, authorize(tools, n+1), "op"+str(n))
        result = tools.execute(OWNER, approval)
        assert result.verified_version == n+2
        cpu.append(process_time_ns()-c)
        wall.append(perf_counter_ns()-t)
        if not n:
            first = (perf_counter_ns()-start)/1e6
        t = perf_counter_ns()
        assert tools.execute(OWNER, approval) == result
        redelivery.append(perf_counter_ns()-t)
    elapsed = (perf_counter_ns()-start)/1e9
    state = snapshot(path)
    assert state["operations"] == ["op"+str(n) for n in range(samples)]
    assert set(state["statuses"].values()) == {"verified_local"}
    return dict(samples=samples, effects=len(state["operations"]), store_bytes=path.stat().st_size,
                provision_to_first_ms=round(first, 4), pairs_per_second=round(samples/elapsed, 3),
                edit_cpu_ms=distribution(cpu), edit_wall_ms=distribution(wall),
                redelivery_wall_ms=distribution(redelivery), peak_rss_kib=resource.getrusage(0).ru_maxrss)


def run(smoke=False):
    if not __debug__:
        raise RuntimeError("requires checks enabled")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        controls = [control(root, case) for case in CASES]
        report = dict(schema="s90.tool20.v1", controls=controls, host="NOT_RUN",
                      external_calls=0, messages=0, generation_calls=0,
                      python=sys.version.split()[0], sqlite=sqlite3.sqlite_version,
                      files={Path(m.__file__).name: sha256(Path(m.__file__).read_bytes()).hexdigest()
                             for m in (api, runtime, draft, quarantine, sys.modules[__name__])})
        if not smoke:
            report["cuts"] = [cut_test(root, cut) for cut in CUTS]
            report["resources"] = benchmark(root, 100)
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke", action="store_true")
    print(json.dumps(run(cli.parse_args().smoke), sort_keys=True, indent=2))
