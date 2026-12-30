"""Synthetic, paired stage controls. Never send, learn, or change default routes."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts.export_s90_matrix import publish_json
from s90_integrated.schema import ContractError
from s90_lanes import reflection_stages as stages
from s90_lanes.reflection import ReflectionSession
from s90_lanes.reflection_journal import StageJournal, provision
from s90_lanes.test_reflection_journal import local, member
from s90_lanes.test_reflection_stages import BINDING, PAIRS, trace

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/REFLECTION-STAGES-r51.json"
SEEDS = (11, 23, 47)
ARMS = ("label", "split_root", "split_issuer", "pair", "stages", "journal")
SCOPE = dict(schema="heart.reflection.comparison.v1", arms=list(ARMS),
             origin="synthetic normalized slot comparisons, private local journals",
             real_host="NOT_RUN", generation_calls=0, external_calls=0)
MEMBERS = dict(group="review", members=[BINDING, member("b")])
PEER = local("memory", "b")
EXPECTED = dict(difference="mismatch", equal="match", unknown="unknown", missing="missing",
                same_root="ambiguous", same_issuer="ambiguous", subject="missing",
                version="missing", attempt="missing", slot="missing", withdraw="missing",
                expiry="missing", conflict="disputed", recovered="mismatch",
                revision="retired", duplicate="mismatch", cross_slot="ambiguous")
SMOKE = (("memory", "difference"), ("execution", "no_guard"),
         ("expression", "same_root"), ("timing", "equal"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def digest(value):
    return sha256(encoded(value)).hexdigest()


def case(kind, reason):
    rows = trace(kind)
    ref, actual = rows[:2]
    tail = dict(seq=len(rows)+1, at_utc=30)
    same = 8 if kind == "timing" else "expected"
    if reason == "equal":
        actual.update(value=same)
    elif reason in ("unknown", "missing"):
        del actual["value"]
        actual.update(state=reason)
    elif reason == "same_root":
        actual.update(root=ref["root"])
    elif reason in ("same_issuer", "recovered"):
        actual.update(issuer=ref["issuer"])
        if reason == "recovered":
            rows.append(dict(ref, **tail, issuer="independent", root="separate"))
    elif reason in ("subject", "version", "attempt", "slot"):
        ref[reason] = 2 if reason == "version" else "elsewhere"
    elif reason == "withdraw":
        rows.append(dict(BINDING, **tail, action="withdraw", source=1))
    elif reason == "expiry":
        ref.update(expires_utc=40)
    elif reason == "conflict":
        rows.append(dict(actual, **tail, issuer="independent", root="separate", value=same))
    elif reason == "revision":
        rows.append(dict(BINDING, **tail, action="revise", subject="event", version=2))
    elif reason == "duplicate":
        rows.append(dict(actual, **tail))
    elif reason == "cross_slot":
        rows.append(dict(ref, **tail, slot="elsewhere"))
    elif reason == "no_guard":
        require(len(rows) == 3, "unguarded stage")
        rows.pop()
    else:
        require(reason == "difference", "unknown scenario")
    return rows


def panel(smoke):
    for kind, roles in PAIRS.items():
        cases = dict(EXPECTED)
        if len(roles) == 3:
            cases["no_guard"] = "missing"
        for reason, target in cases.items():
            if not smoke or (kind, reason) in SMOKE:
                yield kind, reason, case(kind, reason), target


def label(kind, rows):
    # The old consumer takes evidence and an explicit supporting claim.
    # Its host sees only the first reported outcome, not matched measurements.
    actual = rows[1]
    events = [dict(BINDING, seq=1, action="evidence", kind="receipt", state=actual["state"],
                   digest=actual["root"], at_utc=22),
              dict(BINDING, seq=2, action="candidate", candidate="claim", error_type=kind,
                   subject=actual["subject"], evidence=1, polarity="supports", at_utc=23)]
    packet = ReflectionSession(**BINDING).project(events, through=2, now_utc=40)
    result, = packet["candidates"]
    return "mismatch" if result["status"] == "supported" else result["status"]


def project(arm, kind, rows):
    def run(data):
        return stages.StageReflection(**BINDING).project(data, through=len(data), now_utc=40)

    if arm == "split_root":
        return run([dict(r, root=str(r["seq"])) if "root" in r else r for r in rows])
    if arm == "split_issuer":
        return run([dict(r, issuer=r["root"]) if "root" in r else r for r in rows])
    if arm == "pair":
        # Workers are single-threaded. Only the requirement for a third role changes.
        with patch.dict(stages._ROLES, {kind: stages._ROLES[kind][:2]}):
            return run(rows)
    require(arm == "stages", "unrecognized arm")
    return run(rows)


def status(view):
    hits = [r for r in view["comparisons"] if (r["subject"], r["version"], r["attempt"], r["slot"])
            == ("event", 1, "trial", "target")]
    require(len(hits) <= 1, "duplicate diagnosis")
    require(all(r in hits or r["status"] == "missing" for r in view["comparisons"]),
            "unrelated measurement completed")
    return hits[0]["status"] if hits else "retired"


def assignments():
    counts = {}
    for n in (2, 3):
        roles = list(range(n))
        feasible = 0
        for masks in product(range(16), repeat=n):
            graph = {r: {i: (r, i) for i in range(4) if masks[r] & (1 << i)} for r in roles}
            expected = any(len(set(x)) == n for x in product(*graph.values()))
            selected = stages._witnesses(roles, graph)
            require(bool(selected) == expected, "assignment mismatch")
            if selected:
                require([r for r, i in selected] == roles and len({i for r, i in selected}) == n
                        and all(i in graph[r] for r, i in selected), "invalid assignment")
                feasible += 1
        counts[str(n)] = [feasible, 16**n]
    return counts


def stored(path, creation, rows):
    data = [rows[0], *PEER, *rows[1:]]
    host = StageJournal(path, creation, **MEMBERS)
    return host.project(data, audience="owner", now_utc=40, through=len(data))


def recovery(root):
    counts = Counter()
    for kind in PAIRS:
        path = root / (kind+".db")
        creation = provision(path, **MEMBERS)
        previous = trace(kind)
        final = case(kind, "withdraw")
        require(status(stored(path, creation, previous)) == "mismatch", "missing control")
        require(status(stored(path, creation, final)) == "missing", "withdrawal overlooked")
        for stale in (previous, case(kind, "duplicate")):
            require(status(project("stages", kind, stale)) == "mismatch", "ineffective stale case")
            try:
                stored(path, creation, stale)
            except ContractError:
                counts["stale_denied"] += 1
            else:
                raise ValueError("reopened stale journal")
        require(stored(path, creation, final) == project("stages", kind, final), "retry drift")
        counts["continued"] += 1
    return dict(counts)


def distribution(times):
    result = dict(samples=len(times), per_second=len(times)*1e9/sum(x[0] for x in times))
    for i, label in enumerate(("wall", "cpu")):
        ascending = sorted(item[i] for item in times)
        for q in (50, 95, 99):
            result[f"{label}_p{q}_ms"] = ascending[ceil(q*len(times)/100)-1]/1e6
    return result


def worker(seed, smoke=False):
    require(seed in SEEDS, "unknown seed")
    times = {arm: [] for arm in ARMS}
    counts = {arm: Counter(true_mismatch=0, false_mismatch=0, missed=0, exact=0) for arm in ARMS}
    traces, cases, sizes = [], list(panel(smoke)), []
    with TemporaryDirectory() as folder:
        root = Path(folder)
        for i, (kind, reason, rows, target) in enumerate(cases):
            path = root / f"test{i}.db"
            creation = provision(path, **MEMBERS)
            offset = (i + 2*SEEDS.index(seed)) % len(ARMS)
            views, outcomes = {}, {}
            for arm in ARMS[offset:] + ARMS[:offset]:
                start, cpu = perf_counter_ns(), process_time_ns()
                if arm == "label":
                    outcomes[arm] = label(kind, rows)
                else:
                    views[arm] = (stored(path, creation, rows) if arm == "journal"
                                  else project(arm, kind, rows))
                    outcomes[arm] = status(views[arm])
                times[arm].append((perf_counter_ns()-start, process_time_ns()-cpu))
                observed = outcomes[arm]
                counts[arm]["exact"] += observed == target
                if observed == "mismatch":
                    counts[arm]["true_mismatch" if target == observed else "false_mismatch"] += 1
                elif target == "mismatch":
                    counts[arm]["missed"] += 1
            require(views["stages"] == views["journal"] and outcomes["stages"] == target,
                    f"wrong result for {kind}/{reason}")
            require(all(c["error_type"] == kind and bool(c["sources"]) == (c["status"] in ("match", "mismatch"))
                        for c in views["stages"]["comparisons"]), "wrong attribution or sources")
            traces.append(dict(stage=kind, case=reason, expected=target, outcomes=outcomes,
                               witness_sha256=digest(views)))
            sizes.append(path.stat().st_size)
        resets = recovery(root)
    evidence = dict(cases=len(cases), input_sha256=digest([cases, MEMBERS, PEER]), controls=traces,
                    counts=counts, recovery=resets, roles_verified=assignments())
    return dict(seed=seed, evidence=evidence, metrics={k: distribution(t) for k, t in times.items()},
                max_store_bytes=max(sizes), rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs(*, check_imports=False):
    inventory = "scripts/reflection_stage_inputs.txt"
    files = (ROOT/inventory).read_text().splitlines()
    require(len(files) == 39 and files == sorted(set(files)), "unexpected input inventory")
    for name in files:
        require(re.fullmatch(r"(scripts|s90_integrated|s90_lanes)/[\w/]+\.py", name)
                and not re.search(r"/(source|holdout|notice|copying|license)", name, re.I)
                and (ROOT/name).resolve() == ROOT/name, "unexpected source path")
    if check_imports:
        loaded = {str(path.relative_to(ROOT)) for module in list(sys.modules.values())
                  if getattr(module, "__file__", None)
                  and (path := Path(module.__file__).resolve()).is_relative_to(ROOT)}
        require(loaded | {"scripts/test_replay_reflection_stages.py"} == set(files),
                "changed worker imports")
    return {f: sha256((ROOT/f).read_bytes()).hexdigest() for f in [inventory, *files]}


def head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def measure(smoke):
    revision, files, runs = head(), inputs(), []
    with TemporaryDirectory() as folder:
        for seed in SEEDS[:1] if smoke else SEEDS:
            target = Path(folder) / f"worker{seed}.json"
            args = [sys.executable, "-B", "-m", "scripts.replay_reflection_stages", "--worker", str(target)]
            start = perf_counter_ns()
            subprocess.run(args + (["--smoke"] if smoke else []), cwd=ROOT,
                           env=dict(os.environ, PYTHONHASHSEED=str(seed)), check=True, timeout=120)
            elapsed = perf_counter_ns()-start
            run = json.loads(target.read_bytes())
            first = run.pop("ready_ns")
            require(run.pop("inputs") == files, "changed worker inputs")
            runs.append(dict(run, cold_ms=(first-start)/1e6, elapsed_ms=elapsed/1e6))
    require(head() == revision and inputs() == files, "changed measurement sources")
    return dict(SCOPE, source_commit=revision, inputs=files, runs=runs)


def verify(doc, reference, smoke=False):
    seeds = SEEDS[:1] if smoke else SEEDS
    require(all(encoded(doc.get(k)) == encoded(v) for k, v in SCOPE.items())
            and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]) and doc["inputs"] == inputs()
            and len(doc["runs"]) == len(seeds), "invalid scope, revision, inputs or seed count")
    n, positives = (4, 1) if smoke else (105, 18)
    require(reference["cases"] == len(reference["controls"]) == n
            and reference["roles_verified"] == {"2": [221, 256], "3": [3125, 4096]}
            and reference["recovery"] == dict(stale_denied=12, continued=6), "control panel changed")
    false_counts = (3, 1, 0, 1, 0, 0) if smoke else (75, 12, 6, 3, 0, 0)
    for arm, errors in zip(ARMS, false_counts, strict=True):
        tally = reference["counts"][arm]
        require(tally["false_mismatch"] == errors and tally["missed"] == 0
                and tally["true_mismatch"] == positives and
                (arm not in ("journal", "stages") or tally["exact"] == n), "wrong controls for " + arm)
    fields = {"samples", "per_second", *(f"{k}_p{q}_ms" for k in ("wall", "cpu") for q in (50, 95, 99))}
    for seed, result in zip(seeds, doc["runs"], strict=True):
        require(type(result["seed"]) is int and seed == result["seed"]
                and result["metrics"].keys() == set(ARMS)
                and encoded(result["evidence"]) == encoded(reference), "non-reproducible evidence")
        require(all(type(result[k]) is int and result[k] > 0 for k in ("rss_kib", "max_store_bytes"))
                and all(type(result[k]) in (float, int) and isfinite(result[k])
                        for k in ("cold_ms", "elapsed_ms"))
                and 0 < result["cold_ms"] < result["elapsed_ms"], "invalid process measurements")
        for metric in result["metrics"].values():
            require(metric.keys() == fields and type(metric["samples"]) is int and metric["samples"] == n
                    and all(type(v) in (float, int) and isfinite(v) and v > 0 for v in metric.values())
                    and all(metric[f"{k}_p50_ms"] <= metric[f"{k}_p95_ms"] <= metric[f"{k}_p99_ms"]
                            <= result["elapsed_ms"] for k in ("cpu", "wall"))
                    and n*1000/metric["per_second"] <= result["elapsed_ms"], "invalid sample or cost")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    for flag in ("smoke", "check", "write"):
        modes.add_argument("--"+flag, action="store_true")
    cli.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        ready = perf_counter_ns()
        data = worker(int(os.environ["PYTHONHASHSEED"]), args.smoke)
        publish_json(args.worker, encoded(dict(data, ready_ns=ready, inputs=inputs(check_imports=True))),
                     create_only=True)
        return
    if not (args.smoke or args.write or args.check):
        cli.error("choose --smoke, --check or --write")
    if args.write:
        require(not subprocess.check_output(["git", "status", "--short", "--", *inputs()], cwd=ROOT),
                "commit study inputs before recording results")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    reference = worker(SEEDS[0], args.smoke)["evidence"]
    verify(doc, reference, args.smoke)
    if args.write:
        require(doc["source_commit"] == head() and doc["inputs"] == inputs(), "late input drift")
        publish_json(OUTPUT, encoded(doc), create_only=True)
    if args.check:
        require(OUTPUT.read_bytes() == encoded(doc), "noncanonical report")
    print(reference["cases"], [reference["counts"][a]["false_mismatch"] for a in ARMS],
          reference["recovery"], digest(reference)[:12])


if __name__ == "__main__":
    main()
