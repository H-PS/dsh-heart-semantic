"""Locked whole-dialogue dev controls for structural C. No serving or promotion path."""
import argparse
from contextlib import nullcontext
from collections import Counter
from hashlib import sha256
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from scripts import audit_research_routes as reference
from scripts.audit_research_routes import ROOT, SEEDS, THREADS, encode, require, signature

PARENT = reference.ROUTES[-1]
CONTROLS = ("no_predicate", "no_argument", "no_state", "no_feedback", "no_joint", "fusion_bc")
REFERENCES = (*reference.ROUTES, "d", "e")
ARMS = (*REFERENCES, *CONTROLS)
OUTPUT = ROOT / "reports/s90-final/v3/G4-C-r46.json"
RUN = reference.run_worker


def trace(dialogues):
    """Second pass only. Digest full inputs, before joint boosts or post-selection projection."""
    from s90_lanes.eval.worker import measure
    from s90_lanes.joint import api as joint
    from scripts.structured_controls import B_VOTE
    decode, normalize = joint.decode, joint._normalise_arguments
    stages = {k: [] for k in ("predicates", "arguments", "context", "options", "pool")}
    ballots = []

    def capture(turns, candidates, argument_candidates, context_info=None, **kw):
        ballots.append([c["span"] for c in candidates if B_VOTE in c["evidence"]])
        for key, value in (("predicates", candidates), ("arguments", argument_candidates),
                           ("context", context_info), ("options", kw)):
            stages[key].append(signature(value))
        return decode(turns, candidates, argument_candidates, context_info=context_info, **kw)

    def pool(*args, **kwargs):
        items = normalize(*args, **kwargs)
        stages["pool"].append(signature(items))
        return items

    with patch.object(joint, "decode", capture), patch.object(joint, "_normalise_arguments", pool):
        outputs = measure(dialogues, route=PARENT)["outputs"]
    require(all(len(v) == len(dialogues) for v in stages.values()), "incomplete trace")
    return dict({k: signature(v) for k, v in stages.items()}, ballots=ballots), outputs


def controlled(arm, dialogues):
    from scripts import structured_controls as switches
    require(switches.CONTROLS == CONTROLS and arm in (PARENT, *CONTROLS), "wrong control")

    def scope():
        return nullcontext({}) if arm == PARENT else switches.intervene(arm)

    with scope() as observed:
        run = RUN(PARENT, dialogues)
    with scope() as replay:
        stages, outputs = trace(dialogues)
    require(encode(outputs) == encode(run["outputs"]) and encode(observed) == encode(replay),
            "trace changed projection or probe")
    ballots = stages.pop("ballots")
    require(arm == "fusion_bc" or not any(ballots), "unexpected B vote")
    return dict(run, arm=arm, observed=observed, stages=stages, ballots=ballots)


def isolated(arm, dialogues):
    # Install R44's read barrier before importing any predictor or intervention.
    def execute(route, raw):
        require(route == PARENT, "wrong worker")
        return controlled(arm, raw)

    with patch.object(reference, "run_worker", execute):
        return reference.isolated(PARENT, dialogues)


def launch(arm, dialogues, seed):
    require(arm in ARMS and type(seed) is int and seed in SEEDS, "unregistered experiment")
    if arm in REFERENCES and arm != PARENT:
        return reference.launch(arm, dialogues, seed)
    with TemporaryDirectory() as folder:
        command = [sys.executable, "-B", "-X", f"pycache_prefix={folder}/cache",
                   "-m", "scripts.audit_structured_routes", "--worker", arm]
        start = perf_counter_ns()
        raw = subprocess.check_output(command, cwd=ROOT, input=encode(dialogues), timeout=120,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed), **THREADS))
        elapsed = (perf_counter_ns()-start) / 1e6
    run = json.loads(raw)
    require(run["arm"] == arm and run["seed"] == seed, "wrong response")
    return dict(run, elapsed_ms=elapsed)


def validate_control(arm, run, parent):
    require(arm in CONTROLS and run["arm"] == arm and parent["arm"] == PARENT, "wrong arms")
    control, original = run["outputs"], parent["outputs"]
    count = len(original)
    width = sum(len(out["candidates"]) for out in original)
    removed = width - sum(len(out["candidates"]) for out in control)
    fixed = ["options"]
    if arm not in ("no_predicate", "fusion_bc"):
        fixed.extend(("predicates", "arguments", "context"))
    if arm in ("no_joint", "no_feedback"):
        fixed.append("pool")
    require(all(run["stages"][k] == parent["stages"][k] for k in fixed), "changed upstream stage")
    for new, old in zip(control, original, strict=True):
        if arm == "no_predicate":
            require(all(item in old["candidates"] for item in new["candidates"]), "new predicate")
        else:
            require(new["candidates"] == old["candidates"], "changed lattice")
        if "pool" in fixed:
            require(new["argument_candidates"] == old["argument_candidates"], "changed pool")
        if arm == "no_state":
            require(all(a["span"][0] == a["predicate"][0] for k in ("argument_candidates", "triples")
                        for a in new[k]), "history survived intervention")
    observed = run["observed"]
    if arm == "fusion_bc":
        votes = observed["b_votes"]
        require(type(votes) is int and 0 <= votes <= width and len(run["ballots"]) == count
                and sum(map(len, run["ballots"])) == votes, "bad vote count")
        expected = dict(b_calls=count, b_votes=votes)
    elif arm == "no_predicate":
        expected = dict(predicate_calls=count, removed_predicates=removed)
    elif arm in ("no_state", "no_argument"):
        expected = {arm[3:] + "_calls": count}
    else:
        expected = dict(frame_calls=width)
        if arm == "no_joint":
            expected["greedy_calls"] = width
    require(encode(observed) == encode(expected), "unexpected control calls")


def vote_effect(rows, fusion, baseline, parent):
    counts = Counter()
    for row, raw, new, b, old in zip(rows, fusion["ballots"], fusion["outputs"], baseline["outputs"],
                                    parent["outputs"], strict=True):
        votes = set(map(tuple, raw))
        offered = {tuple(c["predicate"]) for c in old["candidates"]}
        endorsed = {tuple(e["predicate"]) for e in b["events"]
                    if any(a["span"][0] == e["predicate"][0] for a in e["arguments"])}
        require(len(votes) == len(raw) and votes <= offered & endorsed, "unmatched B vote")
        selected = votes & {tuple(e["predicate"]) for e in new["events"]}
        gold = {tuple(e["predicate"]) for e in row["gold"]["events"]}
        wrong = reference.risks(row, new)["false_assertion"] - reference.risks(row, old)["false_assertion"]
        counts.update(votes=len(votes), selected=len(selected), correct=len(selected & gold),
                      gold_votes=len(votes & gold), added_assertions=len(votes & wrong),
                      added_assertions_elsewhere=len(wrong - votes))
    return dict(counts, ballot_sha256=signature(fusion["ballots"]))


def order(seed):
    offset = SEEDS.index(seed)*3
    return ARMS[offset:] + ARMS[:offset]


def verify_runs(runs, rows):
    require(set(runs) == set(map(str, SEEDS)), "missing seed")
    for seed in SEEDS:
        current = runs[str(seed)]
        require(set(current) == set(ARMS), "missing arm")
        for i, arm in enumerate(order(seed)):
            cost = current[arm]
            require(type(cost["order"]) is int and cost["order"] == i and cost["arm"] == arm
                    and type(cost["seed"]) is int and cost["seed"] == seed, "wrong cost order")
            reference.verify_panel_cost(arm, cost, seed, rows)


def prior():
    from scripts.recount_research_routes import PIN
    raw = reference.OUTPUT.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "wrong reference digest")
    return json.loads(raw)


def verify_reference(results):
    old = prior()["measurement"]["results"]
    for arm in REFERENCES:
        require(encode(results[arm]["scores"]) == encode(old[arm]["scores"]),
                "reference scoring or projection drift")


def effect(change):
    """Recompute micro F1 from counts. A family with no gold or predictions scores zero."""
    def delta(counts):
        def score(prefix):
            n = counts[prefix + "_predicted"] + counts["role_gold"]
            return 2 * counts[prefix + "_hit"] / n if n else 0.
        return round(score("role") - score("control"), 8)

    families = change["families"]
    sums = Counter()
    for counts in families.values():
        sums.update(counts)
    local = {k: delta(v) for k, v in families.items()}
    excluded = {}
    for name, counts in families.items():
        rest = sums.copy()
        rest.subtract(counts)
        excluded[name] = delta(rest)
    return dict(delta=delta(sums), improved=sum(v > 0 for v in local.values()),
                declined=sum(v < 0 for v in local.values()), local=local, excluded=excluded)


def assess(rows, seed):
    dialogues = [r["turns"] for r in rows]
    runs, results, costs = {}, {}, {}
    for index, arm in enumerate(order(seed)):
        run = runs[arm] = launch(arm, dialogues, seed)
        if arm in REFERENCES:
            reference.verify_probe(arm, run, len(rows))
        reference.verify_panel_cost(arm, run, seed, rows)
        results[arm] = dict(scores=reference.summarize(rows, run["outputs"]), reads=run["reads"],
                            observed=run["observed"], stages=run.get("stages"))
        costs[arm] = {k: run[k] for k in ("arm", "seed", "elapsed_ms", "performance")}
        costs[arm]["order"] = index
    require(encode(runs["external_b"]["outputs"]) == encode(runs["s90-integrated"]["outputs"]),
            "default diverged")
    for arm in CONTROLS:
        validate_control(arm, runs[arm], runs[PARENT])
    changes = {}
    for arm in ARMS:
        if arm == PARENT:
            continue
        change = reference.paired(rows, runs[arm]["outputs"], runs[PARENT]["outputs"], fixed_predicates=False)
        changes[arm] = dict(change, role_f1=effect(change))
    # Isolate the additional effect of greedy selection once feedback is removed.
    greedy = reference.paired(rows, runs["no_joint"]["outputs"], runs["no_feedback"]["outputs"])
    votes = vote_effect(rows, runs["fusion_bc"], runs["external_b"], runs[PARENT])
    return dict(results=results, versus_modal=changes, greedy_given_independent=greedy, votes=votes), costs


def replicate(rows):
    common, runs = None, {}
    for seed in SEEDS:
        measurement, runs[str(seed)] = assess(rows, seed)
        if common is None:
            common = measurement
        require(encode(common) == encode(measurement), "projection or stage drift")
    verify_runs(runs, rows)
    return common, runs


def sources():
    extra = reference.files({"scripts/" + name + ".py" for name in (
        "structured_controls", "test_structured_controls", "audit_structured_routes",
        "test_audit_structured_routes", "recount_research_routes")})
    prior()
    extra[reference.OUTPUT.relative_to(ROOT).as_posix()] = sha256(reference.OUTPUT.read_bytes()).hexdigest()
    return extra


def report(rows, checks, revision, measurement, runs):
    verify_reference(measurement["results"])
    doc = reference.report(rows, checks, revision, measurement, runs)
    require(doc["panel"] == prior()["panel"], "panel mismatch")
    doc["source_sha256"].update(sources())
    reference.committed(revision, doc["source_sha256"])
    return dict(doc, schema="s90.structural.controls.v1", parent=PARENT, fusion_status="REJECTED_TRAIN",
                activation=False, contrast="arm minus modal", diagnostic_pass="separate from first-call CPU")


def verify(doc, rows, checks):
    verify_runs(doc["runs"], rows)
    require(signature(doc["runs"]) == doc["runs_sha256"], "cost digest changed")
    current, _ = assess(rows, SEEDS[-1])
    require(encode(report(rows, checks, doc["source_commit"], current, doc["runs"])) == encode(doc),
            "structural replay mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--worker", choices=(PARENT, *CONTROLS), help=argparse.SUPPRESS)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.worker:
        data = isolated(args.worker, json.load(sys.stdin))
    elif args.smoke:
        from s90_lanes.eval.dataset import read_rows
        train = read_rows("train")
        measured, _ = assess([train[i] for i in (0, 60, 145)], SEEDS[0])
        data = {k: dict(hit=v["scores"]["role_hit"], calls=v["observed"] if k in CONTROLS else {})
                for k, v in measured["results"].items()}
    else:
        rows, checks = reference.inputs()
        if args.write:
            from scripts.export_s90_matrix import publish_json
            require(not OUTPUT.exists(), "report already exists")
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
            reference.committed(revision, sources())
            measurement, runs = replicate(rows)
            data = report(rows, checks, revision, measurement, runs)
            require(reference.inputs() == (rows, checks), "input drift")
            publish_json(OUTPUT, encode(data), create_only=True)
        else:
            raw = OUTPUT.read_bytes()
            data = json.loads(raw)
            require(encode(data) == raw, "noncanonical evidence")
            verify(data, rows, checks)
    sys.stdout.buffer.write(encode(data))


if __name__ == "__main__":
    main()
