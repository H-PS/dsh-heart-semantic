"""Paired dev-only competition between modal frames. No deployment or fitting."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from scripts import audit_research_routes as ref, audit_structured_routes as structural
from scripts.audit_research_routes import ROOT, SEEDS, THREADS, encode, require, signature

PARENT = structural.PARENT
CANDIDATES = ("local_mass", "prior")
ARMS = (*ref.ROUTES, *CANDIDATES)
OUTPUT = ROOT / "reports/s90-final/v3/FRAME-PACK-r48.json"
RUN = ref.run_worker


def controlled(arm, dialogues):
    from scripts.frame_pack import ARMS as modes, intervene
    require(arm in modes == CANDIDATES, "wrong objectives")
    with intervene(arm) as actual:
        run = RUN(PARENT, dialogues)
    with intervene(arm) as seen:
        stages, outputs = structural.trace(dialogues)
    require(encode(run["outputs"]) == encode(outputs) and actual == seen
            and len(actual) == len(dialogues), "trace mismatch")
    require(not any(stages.pop("ballots")), "unexpected vote")
    return dict(run, arm=arm, stages=stages, observed=[asdict(d) for d in actual])


def isolated(arm, dialogues):
    def execute(route, raw):
        require(route == PARENT, "wrong worker")
        return controlled(arm, raw)

    with patch.object(ref, "run_worker", execute):
        return ref.isolated(PARENT, dialogues)


def launch(arm, dialogues, seed):
    require(arm in ARMS and type(seed) is int and seed in SEEDS, "unregistered arm or seed")
    if arm in ref.ROUTES:
        return structural.launch(arm, dialogues, seed)
    with TemporaryDirectory() as folder:
        command = [sys.executable, "-B", "-X", f"pycache_prefix={folder}/cache",
                   "-m", "scripts.audit_frame_pack", "--worker", arm]
        start = perf_counter_ns()
        raw = subprocess.check_output(command, cwd=ROOT, input=encode(dialogues), timeout=120,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed), **THREADS))
        elapsed = (perf_counter_ns()-start) / 1e6
    run = json.loads(raw)
    require(run["arm"] == arm and run["seed"] == seed, "wrong response")
    return dict(run, elapsed_ms=elapsed)


def conflicts(events):
    """Independently recover unordered conflicts from the *parent's* emitted events."""
    pairs = set()
    for event in events:
        p = tuple(event["predicate"])
        for link in event["arguments"]:
            t, left, right = link["span"]
            if t != p[0]:
                continue
            for other in events:
                q = tuple(other["predicate"])
                if q != p and q[0] == t and max(left, q[1]) < min(right, q[2]):
                    pairs.add(tuple(sorted((p, q))))
    return sorted(pairs)


def ledger(rows, parent, run):
    require(parent["arm"] == PARENT and run["arm"] in CANDIDATES
            and run["stages"] == parent["stages"], "different inputs before selection")
    require(len({r["id"] for r in rows}) == len(rows), "duplicated dialogue")
    cases, total = [], Counter()
    for row, old, new, log in zip(rows, parent["outputs"], run["outputs"], run["observed"], strict=True):
        edges = conflicts(old["events"])
        kept = {tuple(e["predicate"]) for e in new["events"]}
        events = {tuple(e["predicate"]): e for e in old["events"]}
        lost = events.keys() - kept
        require(encode(log) == encode(dict(edges=edges, lost=sorted(lost))), "unverified selection")
        # A compatible set must be maximal, including in a tie at zero gain.
        require(not any(a in kept and b in kept for a, b in edges)
                and lost <= {p for edge in edges if kept.intersection(edge) for p in edge},
                "conflict solution incomplete")
        fields = {k: [e for e in old[k] if tuple(e["predicate"]) in kept] for k in ("events", "triples")}
        require(encode(new) == encode(dict(old, **fields)), "unexpected projection change")

        gold = {(tuple(e["predicate"]), role, tuple(s)) for e in row["gold"]["events"]
                for role, s in e["roles"].items()}
        predicted = {(p, a["role"], tuple(a["span"])) for p, e in events.items() for a in e["arguments"]}
        endpoints = {p for edge in edges for p in edge}
        removed = {x for x in predicted if x[0] in lost}
        counts = dict(edges=len(edges), removed_predicates=len(lost), endpoints=len(endpoints),
                      role_gold=len(gold), control_hit=len(gold & predicted), control_predicted=len(predicted),
                      removed_wrong=len(removed-gold), removed_hit=len(removed & gold),
                      endpoint_wrong=sum(x[0] in endpoints for x in predicted-gold))
        total.update(counts)
        cases.append(dict(id=row["id"], family=row["family"], input_sha256=signature(row["turns"]),
                          parent_sha256=signature(old), output_sha256=signature(new), conflicts=edges,
                          lost=sorted(lost), removed=sorted(removed), correct_removed=sorted(removed & gold),
                          **counts))
    denom = total["role_gold"] + total["control_predicted"] - total["endpoint_wrong"]
    return dict(total, cases=cases, optimistic_f1=round(2*total["control_hit"]/denom, 8) if denom else 0.)


def order(seed):
    offset = 2 * SEEDS.index(seed)
    return ARMS[offset:] + ARMS[:offset]


def verify_runs(runs, rows):
    require(set(runs) == set(map(str, SEEDS)), "missing seed")
    for seed in SEEDS:
        current = runs[str(seed)]
        require(set(current) == set(ARMS), "missing arm")
        for i, arm in enumerate(order(seed)):
            run = current[arm]
            require(type(run["order"]) is int and run["order"] == i and run["arm"] == arm
                    and type(run["seed"]) is int and run["seed"] == seed, "wrong rotation")
            ref.verify_panel_cost(arm, run, seed, rows)


def verify_reference(results):
    old = structural.prior()["measurement"]["results"]
    for arm in ref.ROUTES:
        require(encode(results[arm]["scores"]) == encode(old[arm]["scores"]), "reference drift")


def assess(rows, seed):
    from scripts.recount_structured_routes import movements, verify_flow

    dialogues = [r["turns"] for r in rows]
    runs, results, costs = {}, {}, {}
    for i, arm in enumerate(order(seed)):
        run = runs[arm] = launch(arm, dialogues, seed)
        if arm in ref.ROUTES:
            ref.verify_probe(arm, run, len(rows))
        ref.verify_panel_cost(arm, run, seed, rows)
        results[arm] = dict(scores=ref.summarize(rows, run["outputs"]), reads=run["reads"],
                            stages=run.get("stages"))
        costs[arm] = {k: run[k] for k in ("arm", "seed", "elapsed_ms", "performance")}
        costs[arm]["order"] = i
    require(encode(runs["external_b"]["outputs"]) == encode(runs["s90-integrated"]["outputs"]),
            "default diverged")
    changes = {}
    for arm in CANDIDATES:
        audit = ledger(rows, runs[PARENT], runs[arm])
        out = runs[arm]["outputs"]
        flow = movements(rows, runs[PARENT]["outputs"], out)
        verify_flow(flow, results[PARENT]["scores"], results[arm]["scores"])
        paired = {}
        for baseline in (PARENT, "s90-integrated"):
            counts = ref.paired(rows, out, runs[baseline]["outputs"], fixed_predicates=False)
            paired[baseline] = dict(counts, effect=structural.effect(counts))
        counts = paired[PARENT]
        require(not counts["added_hit"] and not counts["added_wrong"] and not counts["changed_pool"]
                and counts["lost_wrong"] == audit["removed_wrong"] and counts["lost_hit"] == audit["removed_hit"]
                and flow["lost_predicates"] == audit["removed_predicates"], "ledger mismatch")
        changes[arm] = dict(ledger=audit, paired=paired, movements=flow)
    return dict(results=results, changes=changes), costs


def replicate(rows):
    common, runs = None, {}
    for seed in SEEDS:
        measured, runs[str(seed)] = assess(rows, seed)
        if common is None:
            common = measured
        require(encode(measured) == encode(common), "projection, ledger or read drift")
    verify_runs(runs, rows)
    return common, runs


def resources(results, runs, arm):
    def worst(key):
        return max(r[arm]["performance"][key] / r[PARENT]["performance"][key] for r in runs.values())
    p95, p99 = worst("cpu_ms_p95"), worst("cpu_ms_p99")
    rss = max(r[arm]["performance"]["peak_rss_bytes"] for r in runs.values())
    width = results[arm]["scores"]["argument_width_p95"] / results[PARENT]["scores"]["argument_width_p95"]
    return dict(max_p95_ratio=p95, max_p99_ratio=p99, max_rss_bytes=rss, width_ratio=width,
                within_limits=p95 <= 1.5 and p99 <= 2 and rss <= 4*1024**3 and width <= 1.5)


def sources():
    extra = structural.sources()
    extra.update(ref.files({"scripts/" + name + ".py" for name in (
        "frame_pack", "test_frame_pack", "audit_frame_pack", "test_audit_frame_pack",
        "recount_structured_routes")}))
    return extra


def report(rows, checks, revision, measurement, runs):
    results = measurement["results"]
    verify_reference(results)
    doc = ref.report(rows, checks, revision, measurement, runs)
    require(doc["panel"] == structural.prior()["panel"], "panel mismatch")
    doc["source_sha256"].update(sources())
    ref.committed(revision, doc["source_sha256"])
    return dict(doc, schema="s90.frame.pack.v1", parent=PARENT, candidate="local_mass", ablation="prior",
                objective="micro role F1", activation=False, contrast="arm minus named baseline",
                resources={arm: resources(results, runs, arm) for arm in CANDIDATES})


def verify(doc, rows, checks):
    verify_runs(doc["runs"], rows)
    require(signature(doc["runs"]) == doc["runs_sha256"], "cost digest changed")
    measurement, _ = assess(rows, SEEDS[-1])
    require(encode(report(rows, checks, doc["source_commit"], measurement, doc["runs"])) == encode(doc),
            "frame replay mismatch")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--worker", choices=CANDIDATES, help=argparse.SUPPRESS)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if args.worker:
        data = isolated(args.worker, json.load(sys.stdin))
    elif args.smoke:
        from s90_lanes.eval.dataset import read_rows
        train = read_rows("train")
        measurement, _ = assess([train[i] for i in (0, 1, 16, 45)], SEEDS[0])
        data = {k: [v["scores"][field] for field in ("role_hit", "role_predicted", "risks")]
                for k, v in measurement["results"].items()}
    else:
        rows, checks = ref.inputs()
        if args.write:
            from scripts.export_s90_matrix import publish_json
            require(not OUTPUT.exists(), "report already exists")
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            ref.committed(revision, sources())
            measurement, runs = replicate(rows)
            data = report(rows, checks, revision, measurement, runs)
            require(ref.inputs() == (rows, checks), "input drift")
            publish_json(OUTPUT, encode(data), create_only=True)
        else:
            raw = OUTPUT.read_bytes()
            data = json.loads(raw)
            require(encode(data) == raw, "noncanonical evidence")
            verify(data, rows, checks)
    sys.stdout.buffer.write(encode(data))


if __name__ == "__main__":
    main()
