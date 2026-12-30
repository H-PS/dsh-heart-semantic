"""Case 27. Compare simulated planning with real, isolated local transformations."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
import platform
import re
import resource
import sqlite3
import subprocess
import sys
import tempfile
from time import perf_counter_ns, process_time_ns
import unicodedata
from unittest.mock import patch

from scripts.export_s90_matrix import publish_json
from s90_lanes.capability import local_catalog as catalog
from s90_lanes.capability.api import CapabilityManager
from s90_lanes.capability.local_catalog import NFC, NFC2, NFKC, COUNTER, SIZER, LocalCatalog
from s90_lanes.capability.runtime import Principal

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/CAPABILITY31-r43.json"
PREVIOUS = OUTPUT.with_name("CAPABILITY31-r36.json")
PREVIOUS_SHA = "05e6a280009774937ac0965ff1af3b130b0493fa1495903cec6adc003c08df1d"
ARMS = ("resources", "guarded_resources", "immediate_resources")
OWNER = Principal("reader", "offline")
GOALS = ("normalized", "points", "units", "fits")
TEXT = "Ａe\u0301🙂"
SEEDS = (11, 23, 47)
SAMPLES = 150


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


@contextmanager
def directory(normal, *, upgraded=False, guarded=False):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "directory.db"
        mark = path.with_name("host.db") if guarded else None
        generation = catalog.provision(path, OWNER, (NFC, NFC2, NFKC, SIZER, COUNTER), watermark=mark)
        live = LocalCatalog(path, generation, watermark=mark)
        if upgraded:
            live.install(OWNER, NFC)
        for manifest in (normal, SIZER, COUNTER):
            live.install(OWNER, manifest)
        if upgraded:
            live.revoke(OWNER, NFC)
        yield live, path, generation


def bindings(handles, text):
    values = {"normalize": {"text": text}, "count": {}, "measure": {"limit": 4}}
    return {h: values[h.capability.name] for h in handles}


def check_arguments(provider, args, text, normalized):
    expected = {NFC.provider: dict(text=text), NFKC.provider: dict(text=text),
                COUNTER.provider: dict(normalized=normalized),
                SIZER.provider: dict(limit=4, normalized=normalized)}
    require(provider in expected and args == expected[provider], "undeclared or misrouted argument")


def dispatch(live, plan, text, normalized, needed, approval=None, *, immediate_inputs=None):
    seen = []
    provider_call = catalog._call

    def record(handle, args):
        seen.append(handle.provider)
        check_arguments(handle.provider, args, text, normalized)
        return provider_call(handle, args)

    with patch.object(catalog, "_call", record):
        if immediate_inputs is None:
            out = live.execute(OWNER, plan, approval=approval)
        else:
            try:
                out = live.approve_and_execute(OWNER, plan, immediate_inputs)
            except ValueError:
                require(not seen, "partial dispatch before denial")
                return None, seen
    require(sorted(seen) == sorted(needed), "nonminimal or incorrect dispatch")
    units = len(normalized.encode("utf-16-le")) // 2
    wanted = dict(normalized=normalized, points=len(normalized), units=units, fits=units <= 4)
    require(digest(out) == digest({g: wanted[g] for g in plan.goals}), "incorrect output")
    return out, seen


def controls():
    rows = []
    for normal, text, normalized in ((NFC, TEXT, "Ａé🙂"), (NFKC, TEXT, "Aé🙂"),
                                     (NFC2, "", ""), (NFKC, "ﬃ𝄞", "ffi𝄞")):
        items = normal, SIZER, COUNTER
        parent = CapabilityManager(items)
        for manifest in items:
            parent.install(manifest.provider, manifest)
        supplied = bindings(parent.discover(), text)
        preview = parent.preview(GOALS, supplied)
        mock = parent.simulate(preview, {h: supplied[h] for h in preview.steps})
        require(all(not r.executed and r.status == "simulated_only" for r in mock), "parent executed")
        with directory(normal) as (live, _, _):
            plan = live.preview(OWNER, GOALS, bindings(live.discover(OWNER), text))
            needed = [normal.provider, SIZER.provider]
            if normal != NFC2:
                needed.append(COUNTER.provider)
            result, seen = dispatch(live, plan, text, normalized, needed)
            require([r.handle.provider for r in mock] == seen, "plans disagree")
            rows.append(dict(normalizer=normal.provider, version=normal.version, steps=len(seen),
                             executed_by_parent=sum(r.executed for r in mock), providers=seen,
                             points=result["points"], units=result["units"], fits=result["fits"],
                             output_digest=digest(result)))
    return rows


def panel(reverse=False, *, guarded=False, vary_approval=False, immediate=False):
    """Closed-form reachability for the three providers, independent of the planner."""
    require(guarded or not (vary_approval or immediate), "approval requires a guarded catalog")
    traces, accepted = [], []
    counts = Counter()
    denied_dispatches = 0
    for normal in (NFC, NFC2, NFKC):
        accepted.append(0)
        normalized = "Aé🙂" if normal == NFKC else "Ａé🙂"
        with directory(normal, guarded=guarded) as (live, _, _):
            handles = sorted(live.discover(OWNER), key=lambda h: h.provider, reverse=reverse)
            full = bindings(handles, TEXT)
            for subset in range(8):
                available = {p for i, p in enumerate((normal.provider, SIZER.provider, COUNTER.provider))
                             if subset & (1 << i)}
                options = bindings([h for h in handles if h.provider in available], TEXT)
                for mask in range(1, 16):
                    goals = tuple(name for i, name in enumerate(GOALS) if mask & (1 << i))
                    needed = {normal.provider}
                    if "units" in goals or "fits" in goals:
                        needed.add(SIZER.provider)
                    if "points" in goals and normal != NFC2:
                        needed.add(COUNTER.provider)
                    case = [normal.provider, normal.version, subset, mask]
                    with patch.object(catalog, "_call", side_effect=AssertionError("early call")) as early:
                        try:
                            plan = live.preview(OWNER, goals, full if vary_approval else options)
                        except ValueError:
                            require(not vary_approval and not needed <= available, "unnecessary denial")
                            traces.append(case + [None])
                            counts[0] += 1
                            continue
                        require(plan.goals == goals, "unexpected goals")
                        approval = immediate_inputs = None
                        if guarded:
                            selected = {h: full[h] for h in handles if h.provider in needed}
                            offered = options if vary_approval else selected
                            if immediate:
                                immediate_inputs = offered
                            else:
                                try:
                                    approval = live.approve(OWNER, plan, offered)
                                except ValueError:
                                    require(vary_approval and needed != available, "incorrect grant denial")
                                    denied_dispatches += early.call_count
                                    traces.append(case + [None])
                                    counts[0] += 1
                                    continue
                    out, seen = dispatch(live, plan, TEXT, normalized, needed, approval,
                                         immediate_inputs=immediate_inputs)
                    if out is None:
                        require(immediate and vary_approval and needed != available, "incorrect immediate denial")
                        denied_dispatches += len(seen)
                        traces.append(case + [None])
                        counts[0] += 1
                        continue
                    require(needed == available if vary_approval else needed <= available, "unavailable plan")
                    traces.append(case + [seen, out])
                    counts[len(seen)] += 1
                    accepted[-1] += 1
    result = dict(cases=len(traces), accepted=accepted, denied=counts[0],
                steps=[counts[i] for i in (1, 2, 3)], dispatches=sum(i*n for i, n in counts.items()),
                trace_sha256=digest(traces))
    if vary_approval:
        result.update(admitted=sum(accepted), denied_dispatches=denied_dispatches)
    return result


def approval_panel():
    return panel(guarded=True, vary_approval=True)


def missed_updates(guarded, *, immediate=False):
    """Pair each lifecycle event with and without loss of just the directory."""
    require(guarded or not immediate, "immediate approval requires a guarded catalog")
    totals = Counter()
    stale = []
    for change in ("none", "uninstall", "upgrade", "revoke"):
        for rollback in (False, True):
            with directory(NFC, guarded=guarded) as (writer, path, generation):
                mark = path.with_name("host.db") if guarded else None
                saved = path.read_bytes()
                reader = LocalCatalog.restore(path, generation, OWNER,
                                              expected=writer.checkpoint(OWNER), watermark=mark)
                handles = [h for h in reader.discover(OWNER) if h.provider != COUNTER.provider]
                bound = bindings(handles, TEXT)
                plan = reader.preview(OWNER, ("units",), bound)
                approval = reader.approve(OWNER, plan, bound) if guarded and not immediate else None
                if change == "uninstall":
                    writer.uninstall(OWNER, writer.resolve(OWNER, "normalize"))
                elif change == "upgrade":
                    writer.install(OWNER, NFC2)
                elif change == "revoke":
                    writer.revoke(OWNER, NFC)
                current = writer.checkpoint(OWNER)
                if rollback:
                    path.write_bytes(saved)
                with patch.object(catalog, "_call", wraps=catalog._call) as calls:
                    try:
                        if immediate:
                            output = reader.approve_and_execute(OWNER, plan, bound)
                        else:
                            output = reader.execute(OWNER, plan, approval=approval)
                    except ValueError:
                        require(change != "none" and not calls.call_count, "unexpected or partial denial")
                        if not rollback:
                            totals["correctly_denied_without_rollback"] += 1
                    else:
                        require(output == {"units": 4} and calls.call_count == 2, "unexpected execution")
                        if change == "none":
                            totals["controls"] += 1
                            totals["control_steps"] += calls.call_count
                        else:
                            require(rollback, "unobserved lifecycle change")
                            stale.append(change)
                            totals["stale_steps"] += calls.call_count
                try:
                    LocalCatalog.restore(path, generation, OWNER, expected=current, watermark=mark)
                except ValueError:
                    require(change != "none" and rollback, "valid restart failed")
                    totals["fresh_restore_denials"] += 1
                else:
                    require(change == "none" or not rollback, "obsolete restart succeeded")
    return dict(totals, stale=stale, stale_steps=totals["stale_steps"])


def lifecycle():
    parent = CapabilityManager((NFC2,))
    parent.install(NFC2.provider, NFC2)
    require(parent.revoke(NFC2), "missing parent revoke")
    reinstalled = CapabilityManager((NFC2,)).install(NFC2.provider, NFC2)
    denied, versions = [], []

    def reject(label, action, *args, **kwargs):
        try:
            action(*args, **kwargs)
        except ValueError:
            denied.append(label)
            return
        raise ValueError("expected rejection: " + label)

    def observe(reader):
        found = reader.discover(OWNER, provider=NFC.provider)
        versions.append(found[0].version if found else None)

    with directory(NFC) as (live, path, gen), patch.object(catalog, "_call", wraps=catalog._call) as calls:
        peer = LocalCatalog(path, gen)
        peer.install(OWNER, NFKC)
        observe(live)
        reject("ambiguous", live.resolve, OWNER, "normalize")
        reject("command", live.install, OWNER, {"kind": "command"})

        def preview():
            handle = live.resolve(OWNER, "normalize", provider=NFC.provider)
            return live.preview(OWNER, ("normalized",), {handle: dict(text=TEXT)})

        first, second = preview(), preview()
        reject("other_actor", live.execute, Principal("other", OWNER.space), first)
        reject("other_space", live.execute, Principal(OWNER.actor, "other"), first)
        peer.uninstall(OWNER, peer.resolve(OWNER, "normalize", provider=NFC.provider))
        reject("uninstalled", live.execute, OWNER, first)
        observe(live)
        peer.install(OWNER, NFC)
        reject("reinstalled", live.execute, OWNER, second)
        observe(live)
        old = preview()
        peer.install(OWNER, NFC2)
        reject("upgraded", live.execute, OWNER, old)
        observe(live)
        fresh = preview()
        require(live.execute(OWNER, fresh) == {"normalized": "Ａé🙂"}, "missing current output")
        reject("duplicate", live.execute, OWNER, fresh)
        with patch("time.monotonic_ns", return_value=1) as clock:
            timed = preview()
            clock.return_value += catalog.MAX_PREVIEW_SECONDS * 10**9
            reject("expired", live.execute, OWNER, timed)
        stale = live.checkpoint(OWNER)
        last = preview()
        peer.revoke(OWNER, NFC2)
        reject("revoked", live.execute, OWNER, last)
        observe(live)
        pinned = live.checkpoint(OWNER)
        restarted = LocalCatalog.restore(path, gen, OWNER, expected=pinned)
        observe(restarted)
        reject("downgrade", restarted.install, OWNER, NFC)
        reject("revoked_restart", restarted.install, OWNER, NFC2)
        reject("stale_checkpoint", LocalCatalog.restore, path, gen, OWNER, expected=stale)
        actual = [c.args[0] for c in calls.call_args_list]
        require(actual == list(fresh.steps), "stale dispatch")
        return dict(simulator_reinstalled=bool(reinstalled), versions=versions, denied=denied,
                    dispatches=[h.provider for h in actual])


def worker(request):
    path = Path(request["path"])
    arm = request["arm"]
    require(arm in ARMS, "unknown benchmark arm")
    mark = path.with_name("host.db") if arm != "resources" else None
    immediate = arm == "immediate_resources"
    reader = LocalCatalog.restore(path, request["generation"], OWNER,
                                  expected=request["pinned"], watermark=mark)
    try:
        reader.install(OWNER, NFC)
    except ValueError:
        recovered_old_version = False
    else:
        raise ValueError("retired normalizer available")
    normal, = reader.discover(OWNER, category="transform")
    require((normal.provider, normal.version) == (NFC.provider, 2), "unexpected live normalizer")
    cold_ms = (perf_counter_ns() - request["started"]) / 1e6
    walls, cpus = [], []
    counts = Counter()
    approvals = watermark_reads = 0
    original = catalog._call
    check = catalog._check_watermark

    def observed(db):
        nonlocal watermark_reads
        check(db)
        watermark_reads += 1

    def counted(handle, args):
        counts[handle.provider] += 1
        return original(handle, args)

    with patch.object(catalog, "_call", counted), patch.object(catalog, "_check_watermark", observed):
        start = perf_counter_ns()
        for _ in range(SAMPLES):
            before = perf_counter_ns()
            cpu = process_time_ns()
            available = reader.discover(OWNER)
            plan = reader.preview(OWNER, GOALS, bindings(available, TEXT))
            if mark is None:
                result = reader.execute(OWNER, plan)
            else:
                selected = [h for h in available if h.provider in (NFC2.provider, SIZER.provider)]
                exact = bindings(selected, TEXT)
                if immediate:
                    result = reader.approve_and_execute(OWNER, plan, exact)
                else:
                    approval = reader.approve(OWNER, plan, exact)
                    result = reader.execute(OWNER, plan, approval=approval)
                approvals += 1
            cpus.append((process_time_ns() - cpu) / 1e6)
            walls.append((perf_counter_ns() - before) / 1e6)
            require(result == dict(normalized="Ａé🙂", units=4, points=3, fits=True), "incorrect live result")
        seconds = (perf_counter_ns() - start) / 1e9
    storage = path.stat().st_size + (mark.stat().st_size if mark else 0)
    row = dict(arm=arm, seed=int(os.environ["PYTHONHASHSEED"]), watermark_reads=watermark_reads,
               cold_ms=cold_ms, recovered_old_version=recovered_old_version, samples=SAMPLES, approvals=approvals,
               dispatches=sum(counts.values()), providers=counts, per_second=round(SAMPLES / seconds, 3),
               rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, storage_bytes=storage)
    for prefix, values in (("", walls), ("cpu_", cpus)):
        values.sort()
        for q in (50, 95, 99):
            row[f"{prefix}p{q}_ms"] = values[ceil(len(values) * q / 100) - 1]
    return row


def inputs():
    files = ("s90_lanes/capability/local_catalog.py", "s90_lanes/capability/test_local_catalog.py",
             "s90_lanes/capability/test_catalog_watermark.py",
             "s90_lanes/capability/test_catalog_immediate.py",
             "s90_lanes/capability/api.py", "s90_lanes/capability/runtime.py", "s90_integrated/schema.py",
             "scripts/replay_capability31.py", "scripts/independent_capability31.py",
             "scripts/test_replay_capability31.py", "scripts/export_s90_matrix.py")
    return {path: sha256((ROOT / path).read_bytes()).hexdigest() for path in files}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def resources():
    """Rotate all three arms. Both guarded workers restore the same revision."""
    runs = {arm: [] for arm in ARMS}
    with directory(NFC2, upgraded=True) as ordinary, directory(NFC2, upgraded=True, guarded=True) as guarded:
        pinned = {live: live.checkpoint(OWNER) for live, _, _ in (ordinary, guarded)}
        for i, seed in enumerate(SEEDS):
            for order, arm in enumerate(ARMS[i:] + ARMS[:i]):
                live, path, generation = ordinary if arm == "resources" else guarded
                request = dict(path=str(path), generation=generation, pinned=pinned[live],
                               arm=arm, started=perf_counter_ns())
                raw = subprocess.check_output(
                    [sys.executable, "-B", "-m", "scripts.replay_capability31", "--worker"],
                    input=json.dumps(request).encode(), env=dict(os.environ, PYTHONHASHSEED=str(seed)),
                    cwd=ROOT, timeout=30)
                require(live.checkpoint(OWNER) == pinned[live], "worker modified catalog")
                runs[arm].append(dict(json.loads(raw), order=order))
    return runs


def measure():
    commit, sources = git("rev-parse", "HEAD"), inputs()
    return dict(schema="s90.capability31.v3", source_commit=commit, source_sha256=sources,
                prior_sha256=PREVIOUS_SHA,
                scope="offline fixed Unicode providers", host="NOT_RUN", generation_calls=0,
                runtime=dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                             unicode=unicodedata.unidata_version, system=platform.system()),
                controls=controls(), panel=panel(), lifecycle=lifecycle(),
                guarded_panel=panel(guarded=True), approvals=approval_panel(),
                immediate_panel=panel(guarded=True, immediate=True),
                immediate_approvals=panel(guarded=True, immediate=True, vary_approval=True),
                rollbacks=dict(parent=missed_updates(False), guarded=missed_updates(True),
                               immediate=missed_updates(True, immediate=True)), **resources())


def verify(doc):
    require(doc["schema"] == "s90.capability31.v3" and doc["host"] == "NOT_RUN"
            and doc["scope"] == "offline fixed Unicode providers" and doc["source_sha256"] == inputs()
            and re.fullmatch("[0-9a-f]{40}", doc["source_commit"])
            and type(doc["generation_calls"]) is int and doc["generation_calls"] == 0, "scope or source")
    runtime = doc["runtime"]
    require(all(type(runtime.get(k)) is str and runtime[k].strip()
                for k in ("python", "sqlite", "unicode", "system")), "missing runtime identity")
    raw = PREVIOUS.read_bytes()
    require(sha256(raw).hexdigest() == doc["prior_sha256"] == PREVIOUS_SHA, "prior evidence changed")
    prior = json.loads(raw)
    for key in ("controls", "lifecycle", "panel", "guarded_panel", "approvals"):
        require(digest(doc[key]) == digest(prior[key]), "R36 comparison changed")
    for key in ("parent", "guarded"):
        require(digest(doc["rollbacks"][key]) == digest(prior["rollbacks"][key]), "R36 lifecycle changed")
    require(digest(doc["immediate_panel"]) == digest(doc["guarded_panel"])
            and digest(doc["immediate_approvals"]) == digest(doc["approvals"])
            and digest(doc["rollbacks"]["immediate"]) == digest(doc["rollbacks"]["guarded"]),
            "immediate path drift")
    for index, key in enumerate(ARMS):
        expected = 0 if key == "resources" else SAMPLES
        reads = (0, 4, 3)[index] * SAMPLES
        require(tuple(r["seed"] for r in doc[key]) == SEEDS, "missing worker")
        require(all(type(r["approvals"]) is int and r["approvals"] == expected for r in doc[key]),
                "incorrect approval count")
        for i, row in enumerate(doc[key]):
            require(row["arm"] == key and type(row["order"]) is int and row["order"] == (index-i) % len(ARMS)
                    and type(row["watermark_reads"]) is int and row["watermark_reads"] == reads,
                    "wrong worker or watermark count")
    for run in doc["resources"] + doc["guarded_resources"] + doc["immediate_resources"]:
        require(all(type(run[k]) is int for k in ("seed", "samples", "dispatches", "rss_kib", "storage_bytes"))
                and all(type(n) is int for n in run["providers"].values()), "integer counts required")
        require(run["recovered_old_version"] is False and run["samples"] == SAMPLES
                and run["dispatches"] == 2 * SAMPLES
                and run["providers"] == {"canonical": SAMPLES, "utf16": SAMPLES}, "worker dispatch totals")
        for name in ("rss_kib", "storage_bytes", "cold_ms", "per_second", "p50_ms", "p95_ms",
                     "p99_ms", "cpu_p50_ms", "cpu_p95_ms", "cpu_p99_ms"):
            x = run[name]
            require(type(x) in (int, float) and isfinite(x) and x > 0, "invalid resource measurement")
        for prefix in ("", "cpu_"):
            require(run[prefix+"p50_ms"] <= run[prefix+"p95_ms"] <= run[prefix+"p99_ms"], "quantiles")
    require(digest(doc["controls"]) == digest(controls()), "controls changed")
    require(digest(doc["lifecycle"]) == digest(lifecycle()), "lifecycle changed")
    result = doc["panel"]
    require(result["accepted"] == [26, 36, 26] and result["denied"] == 272
            and result["steps"] == [20, 56, 12] and result["dispatches"] == 168, "panel counts")
    require(digest(result) == digest(doc["guarded_panel"]), "guarded reachability changed")
    approvals = doc["approvals"]
    require(approvals["accepted"] == [15, 15, 15] and approvals["denied"] == 315
            and approvals["steps"] == [5, 28, 12] and approvals["denied_dispatches"] == 0,
            "nonminimal approval")
    for key, guarded in (("parent", False), ("guarded", True)):
        row = doc["rollbacks"][key]
        require(row["control_steps"] == 4 and row["correctly_denied_without_rollback"] == 3
                and row["fresh_restore_denials"] == 3 and row["stale_steps"] == (0 if guarded else 6)
                and digest(row) == digest(missed_updates(guarded)), "reader rollback")
    require(digest(result) == digest(panel()) == digest(panel(reverse=True)), "panel changed")
    require(digest(result) == digest(panel(guarded=True)) == digest(panel(True, guarded=True)),
            "guarded panel changed")
    require(digest(approvals) == digest(approval_panel()), "approval trace changed")
    require(digest(doc["rollbacks"]["immediate"]) == digest(missed_updates(True, immediate=True)),
            "immediate lifecycle changed")
    for reverse in (False, True):
        for vary, expected in ((False, result), (True, approvals)):
            require(digest(expected) == digest(panel(reverse, guarded=True, vary_approval=vary, immediate=True)),
                    "immediate replay changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.load(sys.stdin))))
        return
    if args.write:
        require(not git("status", "--short", "--", *inputs()), "commit inputs before measuring")
        doc = measure()
    else:
        doc = json.loads(OUTPUT.read_bytes())
    verify(doc)
    if args.write:
        require(doc["source_commit"] == git("rev-parse", "HEAD") and doc["source_sha256"] == inputs(),
                "inputs changed during replay")
        data = (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        publish_json(OUTPUT, data, create_only=True)
    print(doc["panel"], doc["lifecycle"])
    print({k: max(r[k] for r in doc["resources"]) for k in ("cold_ms", "p95_ms", "p99_ms", "rss_kib")})


if __name__ == "__main__":
    main()
