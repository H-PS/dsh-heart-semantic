"""Cross-check independent evidence using displayed feedback and reviewed editions."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import ceil, isfinite
import os
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.evolution_feedback import FeedbackEvolution
from s90_lanes.personality_evolution import PersonalityEvolution
from scripts.calibrate_evolution_feedback import (BASE, CASES, DAY, NOW, REVIEWER, SCOPE,
                                                 batch, declared, example, feedback, record)
from scripts.export_s90_matrix import publish_json
from scripts.replay_evolution27 import ROOT, SEEDS, inputs as evolution_files
from scripts.replay_feedback_recovery import inputs as feedback_files

ARMS = ("declared", "verified", "original", "joined")
TAILS = ("other", "undo", "invalid", "objection", "more")
AXES = ("tone", "length")
VARIANTS = ("active", "undo", "invalid", "expires", "span", "objection")
OUTPUT = ROOT / "reports/s90-final/v3/EVOLUTION-FEEDBACK-r54.json"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def encode(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def digest(data):
    return sha256(encode(data)).hexdigest()


def cases():
    yield from product(AXES, (DAY-1, DAY, DAY+1), (False, True), (False, True), VARIANTS)


def objection(rows):
    return [dict(rows[5], seq=15, id="other", at_utc=NOW),
            dict(rows[6], seq=16, source=15, at_utc=NOW, assessment="reject")]


def make(axis, distance, same_root, same_context, variant):
    options = dict(trait=axis, value="warm" if axis == "tone" else "brief")
    rows = batch(1, 0, "home", **options)
    rows.extend(batch(8, distance-7, "home" if same_context else "work",
                      parent=6 if same_root else None, **options))
    rows[-1]["at_utc"] = DAY+14
    if variant == "undo":
        rows.append(record(15, "undo", claim=7, actor="owner", at_utc=NOW))
    elif variant == "invalid":
        rows.append(record(15, "invalidate", receipt=5, evidence="stop", at_utc=NOW))
    elif variant == "expires":
        rows[5]["expires_utc"] = NOW
    elif variant == "span":
        rows[4]["right"] = 4
    elif variant == "objection":
        rows.extend(objection(rows))
    return rows


def session():
    return FeedbackEvolution(**SCOPE, reviewer=REVIEWER, initial_traits=BASE["initial_traits"])


def project(book, rows, now=NOW, **command):
    return book.project(rows, through=len(rows), now_utc=now, command=command or None)


def nominate(arm, rows):
    if arm == "joined":
        view = project(session(), rows)
        require(view["current"]["revision"] == 1, "automatic publication")
        return len(view["pending"])
    if arm == "declared":
        selected = [r["seq"] for r in rows if r["action"] == "feedback" and r["assessment"] == "approve"]
    else:
        approved = feedback(rows)["feedback"]
        selected = []
        for item in approved:
            label = rows[item["display"]-1]
            if item["assessment"] != "approve":
                return 0
            if item["target"]["span_utf16"] == [label["left"], label["right"]]:
                selected.append(item["claim"])
    if not selected:
        return 0
    evidence = declared(rows, selected, original=arm == "original")
    book = PersonalityEvolution(**BASE)
    try:
        result = book.propose(evidence, audience=SCOPE["audience"], now_utc=NOW)
    except ContractError as exc:
        require(str(exc) == "personality change needs independent contexts"
                and len({r["context"] for r in evidence}) == 1, "unexpected parent rejection")
        return 0
    return len(result["candidates"])


def decision(axis, action, stepped):
    rows = make(axis, DAY, False, False, "active")
    book = session()
    pending, = project(book, rows)["pending"]
    cmd = dict(proposal=pending["id"], reviewer=REVIEWER)
    reviewed = project(book, rows, action="review", decision="approve", **cmd)
    require(reviewed["current"]["revision"] == 1, "publication on approval")
    if action == "undo":
        extra = [record(15, "undo", claim=7, actor="owner", at_utc=NOW)]
    elif action == "invalid":
        extra = [record(15, "invalidate", receipt=5, evidence="changed", at_utc=NOW)]
    elif action == "other":
        extra = [dict(rows[5], seq=15, id="other", at_utc=NOW)]
    else:
        extra = (objection(rows) if action == "objection" else
                 batch(15, NOW, "third", trait=axis, value=pending["value"]))
        extra.append(record(15+len(extra), "undo", claim=14+len(extra), actor="owner", at_utc=NOW+30))
    if stepped:
        for i, event in enumerate(extra, 1):
            project(book, rows+extra[:i], event["at_utc"])
    tail = rows + extra
    status = "published"
    try:
        project(book, tail, NOW+30, action="publish", **cmd)
    except ContractError as exc:
        status = str(exc)
    expected = {"other": "published", "invalid": "missing independent support",
                "undo": "missing independent support"}.get(action, "approved review required")
    view = project(book, tail, NOW+30)
    require(status == expected and view["current"]["revision"] == 1+(action == "other"),
            "incorrect review outcome")
    return dict(axis=axis, action=action, status=status, input_sha256=digest(tail), result_sha256=digest(view))


def controls(smoke):
    if smoke:
        for name in CASES:
            yield [name], example(name), name == "independent"
    else:
        for case in cases():
            axis, distance, same_root, same_context, kind = case
            expected = distance >= DAY and not same_root and not same_context and kind == "active"
            yield list(case), make(*case), expected


def percentiles(series):
    values = sorted(series)
    return [values[ceil(len(series)*q)-1] for q in (.50, .95, .99)]


def worker(seed=11, smoke=False, reverse=False):
    reports, decisions = [], []
    samples = {name: [] for name in ARMS}
    for index, (case, rows, expected) in enumerate(controls(smoke)):
        offset = (index + SEEDS.index(seed)) % len(ARMS)
        order = ARMS[offset:] + ARMS[:offset]
        original = digest(rows)
        outputs = {}
        for name in order[::-1] if reverse else order:
            start, cpu = perf_counter_ns(), process_time_ns()
            outputs[name] = nominate(name, rows)
            samples[name].append(((perf_counter_ns()-start)/1e6, (process_time_ns()-cpu)/1e6))
        require(original == digest(rows) and outputs["joined"] == int(expected)
                and all(type(v) is int and 0 <= v <= 1 for v in outputs.values()), "nomination mismatch")
        reports.append(dict(case=case, input_sha256=original, expected=expected, outputs=outputs))
    for axis, action in product(AXES, TAILS):
        left = decision(axis, action, reverse)
        right = decision(axis, action, not reverse)
        require(encode(left) == encode(right), "arrival order changed old approval")
        decisions.append(left)
    costs = {}
    for arm, values in samples.items():
        wall, cpu = zip(*values)
        costs[arm] = dict(cpu=percentiles(cpu), wall=percentiles(wall), samples=len(values),
                          per_second=1000*len(wall)/sum(wall))
    proof = dict(cases=reports, decisions=decisions, trace_sha256=digest([reports, decisions]),
                 published=sum(row["status"] == "published" for row in decisions),
                 nominated=[sum(r["outputs"][a] for r in reports) for a in ARMS],
                 valid=[sum(r["outputs"][a] for r in reports if r["expected"]) for a in ARMS])
    return dict(evidence=proof, seed=seed, costs=costs, rss_kib=resource.getrusage(0).ru_maxrss)


def positive(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def verify(run, proof, smoke):
    n = 4 if smoke else 144
    require(encode(run["evidence"]) == encode(proof) and len(proof["cases"]) == n
            and len({r["input_sha256"] for r in proof["cases"]}) == n
            and proof["trace_sha256"] == digest([proof["cases"], proof["decisions"]])
            and [r["case"] for r in proof["cases"]] == [key for key, _, _ in controls(smoke)]
            and [(r["axis"],r["action"]) for r in proof["decisions"]] == list(product(AXES, TAILS)),
            "trace drift")
    expected = [4, 3, 2, 1] if smoke else [72, 12, 8, 4]
    require(encode(proof["nominated"]) == encode(expected)
            and encode(proof["valid"]) == encode([expected[-1]]*4)
            and proof["published"] == 2, "counts changed")
    require(type(run["rss_kib"]) is int and run["rss_kib"] > 0 and set(run["costs"]) == set(ARMS),
            "missing cost")
    for m in run["costs"].values():
        require(type(m["samples"]) is int and m["samples"] == n and positive(m["per_second"])
                and all(len(v) == 3 and v == sorted(v) and all(positive(x) for x in v)
                        for v in (m["cpu"], m["wall"]))
                and m["wall"][-1] <= 1000*n/m["per_second"], "cost drift")


META = dict(schema="s90.evolution.feedback.v1", parent="22c0132", implementation="59eafa7",
            arms=list(ARMS), host="NOT_RUN", external_calls=0, generation_calls=0,
            scope="synthetic host display annotations, original UTC and local review only")


def inputs():
    paths = ("s90_lanes/evolution_feedback.py", "s90_lanes/test_evolution_feedback.py",
             "scripts/calibrate_evolution_feedback.py", "scripts/replay_evolution_feedback.py",
             "scripts/test_replay_evolution_feedback.py")
    return {**evolution_files(), **feedback_files(),
            **{key:sha256((ROOT/key).read_bytes()).hexdigest() for key in paths}}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def spawn(seed, smoke=False):
    args = [sys.executable, "-B", "-m", "scripts.replay_evolution_feedback", "--worker"]
    if smoke:
        args.append("--smoke")
    start = perf_counter_ns()
    raw = subprocess.check_output(args, env=dict(os.environ, PYTHONHASHSEED=str(seed)), cwd=ROOT, timeout=90)
    elapsed = (perf_counter_ns()-start)/1e6
    run = json.loads(raw)
    run.update(cold_ms=(run.pop("ready")-start)/1e6, elapsed_ms=elapsed)
    return run


def verify_process(run, reference, seed, smoke):
    verify(run, reference, smoke)
    require(type(run["seed"]) is int and run["seed"] == seed and positive(run["cold_ms"])
            and positive(run["elapsed_ms"]) and all(v["cpu"][-1] < run["elapsed_ms"]
                                                    for v in run["costs"].values())
            and run["cold_ms"] + sum(v["samples"]*1000/v["per_second"] for v in run["costs"].values())
            < run["elapsed_ms"], "process drift")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    for name in ("write", "check", "smoke"):
        mode.add_argument("--"+name, action="store_true")
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        if args.write or args.check:
            cli.error("workers cannot publish")
        ready = perf_counter_ns()
        data = worker(int(os.environ["PYTHONHASHSEED"]), smoke=args.smoke)
        print(json.dumps(dict(data, ready=ready), allow_nan=False))
        return
    if args.smoke:
        reference = worker(smoke=True, reverse=True)["evidence"]
        verify_process(spawn(11, True), reference, 11, True)
    elif args.write or args.check:
        if args.write:
            files, head = inputs(), git("rev-parse", "HEAD")
            require(not git("status", "--short", "--", *files), "commit inputs first")
            doc = dict(META, inputs=files, source_commit=head, runs=[spawn(seed) for seed in SEEDS])
        else:
            doc = json.loads(OUTPUT.read_bytes())
        require(set(doc) == set(META) | {"inputs", "source_commit", "runs"}
                and all(encode(doc[k]) == encode(v) for k, v in META.items())
                and inputs() == doc["inputs"] and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]),
                "changed scope or inputs")
        reference = worker(reverse=True)["evidence"]
        for run, seed in zip(doc["runs"], SEEDS, strict=True):
            verify_process(run, reference, seed, False)
        if args.write:
            require(inputs() == files and git("rev-parse", "HEAD") == head, "late drift")
            publish_json(OUTPUT, encode(doc), create_only=True)
        require(OUTPUT.read_bytes() == encode(doc), "noncanonical report")
    else:
        cli.error("choose --smoke, --check or --write")
    print(len(reference["cases"]), reference["nominated"], reference["valid"], reference["published"],
          reference["trace_sha256"][:12])


if __name__ == "__main__":
    main()
