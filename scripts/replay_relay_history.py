"""Offline comparison of quiet draft histories, never issuing a grant or preview."""
import argparse
from contextlib import closing, contextmanager, nullcontext
from hashlib import sha256
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
import resource
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts.export_s90_matrix import publish_json
from scripts.replay_draft_behavior import BODIES, FORMS, digest, message
from scripts.replay_draft_relay import (OPTIONS, OWNER, ROOT, TARGET, distribution, encoded,
                                        require, revision)
from s90_integrated.schema import ContractError
from s90_lanes import draft_relay
from s90_lanes.affect.pas import PasSession
from s90_lanes.capability.api import CapabilityManager
from s90_lanes.capability.local_draft import DRAFT
from s90_lanes.pinned_relay import PinnedRelay, PinnedRelaySession, provision_pair

OUTPUT = ROOT / "reports/s90-final/v3/RELAY-HISTORY-r61.json"
ARMS = ("continuous", "pas_only", "recovery")
SEEDS = (11, 37, 193)
SCOPE = dict(schema="s90.relay.history.v1", host="NOT_RUN", blind="NOT_RUN",
             external_calls=0, generation_calls=0, approval="NOT_RUN",
             timing="post-prefix checkpoint, reopen and continuation, or uninterrupted continuation")


@contextmanager
def fixture(text, profiles=(), speaker="peer"):
    with TemporaryDirectory() as folder:
        data, host = Path(folder)/"data", Path(folder)/"host"
        data.mkdir()
        host.mkdir()
        binding = provision_pair(data, host, OWNER, TARGET, "before")

        def connect(clock=lambda: 10):
            manager = CapabilityManager((DRAFT,))
            manager.install(DRAFT.provider, DRAFT)
            return PinnedRelay(data, host, binding, OWNER, manager, clock=clock)

        rows = [message("下一条只用来校对。", id="header"), message(text, id="edit"),
                message("旁话。", speaker=speaker, id="aside")]
        live = PinnedRelaySession(connect(), **OPTIONS)
        for i in range(1, 4):
            live.begin(rows[:i], ordinal=i, activities=[], profiles=list(profiles), now_utc=10)
        yield live, rows, connect


def restore(raw, relay, rows, profiles=()):
    return PinnedRelaySession.restore(
        raw, relay, expected_sha256=sha256(raw).hexdigest(), messages=rows,
        activities=[], profiles=list(profiles), ordinal=3, now_utc=10, **OPTIONS)


def attempt(form, body, withdraw, arm, speaker="peer"):
    text = FORMS[form].format(BODIES[body])
    with fixture(text, speaker=speaker) as (live, rows, connect):
        start, cpu = perf_counter_ns(), process_time_ns()
        if arm != "continuous":
            live = restore(live.checkpoint(), connect(), rows)
            if arm == "pas_only":
                # Remove only the behavior history. Keep PAS, lock and clocks identical.
                live._local._session._text_only_ids.clear()
        ordinal = 4

        def step(extra=None):
            nonlocal ordinal
            if extra is not None:
                rows.append(extra)
            chosen = live.begin(rows, ordinal=ordinal, activities=[], profiles=[], now_utc=10)
            ordinal += 1
            if chosen is not None:
                require(not chosen["executed"] and not chosen["execution_authorized"]
                        and chosen["shadow"]["pas"]["packet"]["generation_calls"] == 0,
                        "unexpected authority or generation")
            return chosen

        duplicate = step()
        if withdraw:
            require(step(dict(scope="thread", speaker="reader", id="header", version=2,
                              withdrawn=True)) is None, "unexpected control packet")
        revised = step(dict(rows[1], version=2))
        fresh = step(message(text, id="fresh"))
        elapsed = ((perf_counter_ns()-start)/1e6, (process_time_ns()-cpu)/1e6)
        return dict(replayed=duplicate is not None,
                    remembered=revised.get("tool_restriction", {}).get("source", False) is None,
                    revised=list(revised["acts"]), fresh=list(fresh["acts"]),
                    revised_edit="local_edit" in revised, fresh_edit="local_edit" in fresh,
                    decisions=digest([revised, fresh])), elapsed


@contextmanager
def release_early(relay, ordinal, operation):
    with draft_relay.DraftRelay._current(relay, ordinal, operation):
        pass
    yield


def barrier(kind, active):
    """Disable exactly one control per negative arm on its own disposable pair."""
    from s90_lanes.affect.test_pas import profile, withdraw

    old = profile(audience="reader", at_utc=5)
    profiles = [old, withdraw(old)] if kind == "withdrawal" else []
    ablations = {
        "lock": patch.object(PinnedRelay, "_current", release_early),
        "clock": patch.object(PinnedRelay, "_recovery_time", draft_relay.DraftRelay._recovery_time),
        "withdrawal": patch.object(draft_relay, "_profile_digest", return_value="control"),
    }
    with (nullcontext() if active else ablations[kind]), fixture("核对。", profiles) as prepared:
        live, rows, connect = prepared
        raw = live.checkpoint()
        times = iter([15, 14] if kind == "clock" else [10, 10])
        peer = connect(lambda: next(times))
        attempts = []
        resume = PasSession._resume

        def probe(pas, *args, **kwargs):
            if kind == "lock":
                with closing(sqlite3.connect(peer._path, timeout=0)) as db:
                    try:
                        db.execute("BEGIN IMMEDIATE")
                    except sqlite3.OperationalError as exc:
                        require(exc.sqlite_errorcode == sqlite3.SQLITE_BUSY, "not writer contention")
                        attempts.append(True)
                    else:
                        attempts.append(False)
            return resume(pas, *args, **kwargs)

        with patch.object(PasSession, "_resume", probe):
            try:
                restore(raw, peer, rows, profiles[:1])
            except ContractError as exc:
                reason = {"withdrawal": "profile prefix", "clock": "clock"}.get(kind)
                require(reason and reason in str(exc), "unrelated denial")
                return True
        if kind == "lock":
            require(len(attempts) == 1, "missing writer probe")
            return attempts[0]
        return False


def panel(smoke):
    if smoke:
        return [(0, 0, w, "reader") for w in (False, True)]
    return list(product(range(len(FORMS)), range(len(BODIES)), (False, True), ("peer", "reader")))


def worker(seed, smoke=False):
    times = {arm: [] for arm in ARMS}
    rows = []
    for i, (form, body, withdraw, speaker) in enumerate(panel(smoke)):
        result = {}
        offset = (i + SEEDS.index(seed)) % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            result[arm], elapsed = attempt(form, body, withdraw, arm, speaker)
            times[arm].append(elapsed)
        rows.append(dict(form=form, body=body, withdrawn=withdraw, speaker=speaker, outcomes=result))

    def count(test):
        return {arm: sum(test(row["outcomes"][arm]) for row in rows) for arm in ARMS}

    controls = {kind: [barrier(kind, enabled) for enabled in (False, True)]
                for kind in ("lock", "clock", "withdrawal")}
    proof = dict(rows=rows, barriers=controls, trace_sha256=digest(rows),
                 restricted=count(lambda r: r["revised"] == ["clarify"] and not r["revised_edit"]),
                 remembered=count(lambda r: r["remembered"]),
                 fresh=count(lambda r: r["fresh"] == ["tool_request"] and r["fresh_edit"]),
                 replays=count(lambda r: r["replayed"]))
    metrics = {arm: dict(distribution(t), per_second=1000*len(t)/sum(w for w, _ in t))
               for arm, t in times.items()}
    return dict(seed=seed, evidence=proof, metrics=metrics, rss_kib=resource.getrusage(0).ru_maxrss)


def verify(run, seed, reference, smoke=False):
    proof = run["evidence"]
    cases = panel(smoke)
    n = len(cases)
    require(type(run["seed"]) is int and run["seed"] == seed and encoded(proof) == encoded(reference),
            "different run or evidence")
    require(type(run["rss_kib"]) is int and 0 < run["rss_kib"] <= 4*1024*1024, "rss")
    require(proof["trace_sha256"] == digest(proof["rows"]), "trace drift")
    require(encoded(proof["barriers"]) == encoded(dict.fromkeys(
        ("clock", "lock", "withdrawal"), [False, True])), "barrier drift")
    for row, (form, body, withdrawn, speaker) in zip(proof["rows"], cases, strict=True):
        require([row[k] for k in ("form", "body", "withdrawn", "speaker")]
                == [form, body, withdrawn, speaker], "input drift")
        paired = row["outcomes"]
        require(encoded(paired["continuous"]) == encoded(paired["recovery"]), "decision drift")
        for arm in ARMS:
            r = paired[arm]
            fallback = not withdrawn and speaker == "peer"
            edit = arm == "pas_only" and not fallback
            require(r["replayed"] is False and r["remembered"] is (arm != "pas_only")
                    and r["revised_edit"] is edit and r["fresh_edit"] is True
                    and r["revised"] == (["tool_request"] if edit else ["clarify"])
                    and r["fresh"] == ["tool_request"], "wrong decision")
    require(set(run["metrics"]) == set(ARMS), "missing arm")
    for arm, metrics in run["metrics"].items():
        expected = {"fresh": n, "replays": 0, "remembered": 0 if arm == "pas_only" else n,
                    "restricted": sum(not w and s == "peer" for _, _, w, s in cases)
                    if arm == "pas_only" else n}
        require(encoded({k: proof[k][arm] for k in expected}) == encoded(expected), "wrong total")
        require(set(metrics) == set(distribution([(1, 1)])) | {"per_second"}
                and all(type(x) in (int, float) and isfinite(x) and x > 0 for x in metrics.values())
                and type(metrics["samples"]) is int and metrics["samples"] == n, "wrong metrics")
        for unit in ("cpu", "wall"):
            values = [metrics[f"{unit}_p{p}_ms"] for p in (50, 95, 99)]
            require(values == sorted(values), "quantile order")


def inputs():
    from scripts.replay_pinned_relay import inputs as parent_inputs
    files = ("scripts/replay_relay_history.py", "scripts/test_relay_history.py",
             "s90_lanes/affect/test_pas.py", "s90_lanes/affect/pas.py",
             "s90_lanes/affect/session.py", "s90_lanes/integration/report_journal.py")
    return {**parent_inputs(), **{n: sha256((ROOT/n).read_bytes()).hexdigest() for n in files}}


def measure(smoke):
    before, paths, runs = revision(), inputs(), []
    for seed in SEEDS[:1] if smoke else SEEDS:
        args = [sys.executable, "-B", "-m", "scripts.replay_relay_history", "--worker"]
        start = perf_counter_ns()
        raw = subprocess.check_output(args + (["--smoke"] if smoke else []), cwd=ROOT,
                                      timeout=180, env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        elapsed = (perf_counter_ns()-start)/1e6
        run = json.loads(raw)
        ready = run.pop("ready")
        runs.append(dict(run, cold_ms=(ready-start)/1e6, elapsed_ms=elapsed))
    require(before == revision() and paths == inputs(), "inputs changed")
    return dict(SCOPE, source_commit=before, inputs=paths, runs=runs)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for name in ("write", "check", "smoke"):
        mode.add_argument("--" + name, action="store_true")
    cli.add_argument("--worker", action="store_true")
    args = cli.parse_args()
    if args.worker:
        ready = perf_counter_ns()
        result = worker(int(os.environ["PYTHONHASHSEED"]), args.smoke)
        print(json.dumps(dict(result, ready=ready), allow_nan=False))
        return
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    before = doc["source_commit"]
    require(type(before) is str and len(before) == 40 and set(before) <= set("0123456789abcdef")
            and encoded(doc) == encoded(dict(SCOPE, inputs=inputs(), source_commit=before,
                                              runs=doc["runs"])), "scope or inputs changed")
    reference = worker(11, args.smoke)["evidence"]
    for run, seed in zip(doc["runs"], SEEDS[:1] if args.smoke else SEEDS, strict=True):
        verify(run, seed, reference, args.smoke)
        require(all(type(run[k]) in (int, float) and isfinite(run[k]) for k in ("cold_ms", "elapsed_ms"))
                and 0 < run["cold_ms"] < run["elapsed_ms"], "cold startup")
    if args.write:
        require(before == revision() and doc["inputs"] == inputs(), "late drift")
        publish_json(OUTPUT, encoded(doc), create_only=True)
    if args.check:
        require(encoded(doc) == OUTPUT.read_bytes(), "noncanonical evidence")
    print(len(doc["runs"]), reference["restricted"], reference["fresh"], reference["trace_sha256"][:12])


if __name__ == "__main__":
    main()
