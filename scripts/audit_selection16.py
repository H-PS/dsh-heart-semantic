"""Reproduce SELECTION12 and audit the pinned segment-empty candidate, aggregate only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

if __package__:
    from . import eval_selection12 as probe
else:
    import eval_selection12 as probe


FREEZE = "2240d702af2d4e00857c704b7a9f7f7ec6f1ef431b8cda4d1aa317bf7c9ebcb4"
BASE = "1aa1c2a560924df8a6ba78dbf499b49cbab1356545e8695789fdb1abe9eec916"
REVISION = "f63d8bcf7b42afd70f5e9e7ad54bb608d3bfbec5"
CANDIDATE = "e0140a4dd64d71177a6705a85adb741a95d32aba60690cbb8591a33134425cbc"
SEGMENTS = [probe.SEGMENT_CODE, probe.SEGMENT_MODEL]
RUN = probe.DIR / "SELECTION16-run.json"
AUDIT = probe.DIR / "SELECTION16-audit.json"
PROFILE = probe.DIR / "SELECTION16-profile.json"


def frozen():
    locked, archived = probe.LOCK.read_bytes(), probe.BASE.read_bytes()
    probe.require(probe.digest(locked) == FREEZE and probe.digest(archived) == BASE)
    lock, base = json.loads(locked), json.loads(archived)
    rows = probe.verify(probe.CASES.read_bytes(), lock)
    probe.require(base["freeze_sha256"] == FREEZE and base["engine"] == lock["baseline"])
    return rows, lock, base


def stage_candidate(root):
    """Read only the pinned semantic modules, lexicon and weights, even on a newer checkout."""
    for name in probe.REFERENCE_FILES + SEGMENTS:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(
            ["git", "cat-file", "blob", f"{REVISION}:{name}"], cwd=probe.ROOT))
    probe.require(probe.fingerprint(root)["files_sha256"] == CANDIDATE)


def inventory(root, candidate):
    names = probe.REFERENCE_FILES + (SEGMENTS if candidate else [])
    hashes = {name: probe.digest((root / name).read_bytes()) for name in names}
    identity = probe.fingerprint(root)
    probe.require(identity["adapter"] is None)
    probe.require(identity["files_sha256"] == probe.digest(probe.canonical([None, hashes])))
    probe.require(identity["weight_bytes"] == sum((root / name).stat().st_size for name in names
                                                  if name.endswith(".json")))
    return hashes


WORKER = r"""
import contextlib, json, sys
from pathlib import Path
root = Path.cwd()
reads = set()
def observe(event, args):
    if event == 'open' and isinstance(args[0], str) and args[0].endswith(('.py', '.json', '.txt')):
        path = Path(args[0]).absolute()
        if path.is_relative_to(root):
            reads.add(str(path.relative_to(root)))
sys.addaudithook(observe)
results = []
with contextlib.redirect_stdout(sys.stderr):
    from s90_integrated import decode_dialogue
    for request in json.load(sys.stdin):
        original = json.dumps(request, sort_keys=True)
        result = decode_dialogue(request['turns'], route='s90-engine')
        if original != json.dumps(request, sort_keys=True):
            raise RuntimeError('input mutation')
        results.append({key: result[key] for key in ('engine_version', 'diagnostics', 'schema',
                        'events', 'triples', 'candidates', 'argument_candidates')})
json.dump([results, sorted(reads)], sys.stdout, ensure_ascii=False, allow_nan=False)
"""


def check_route(output, candidate):
    diag = output["diagnostics"]
    probe.require(output["engine_version"] == ("s90-engine/1.4.0" if candidate else "s90-engine/1.3.0"))
    probe.require(diag["route"] == "s90-engine" and diag["mode"] == "primary")
    probe.require(diag["selected"] == diag["route_mode"] == "candidate")
    probe.require(not any(diag[key] for key in ("errors", "missing_modules", "input_mutations")))
    probe.require(all(diag["stages"][stage] == "RUN" for stage in ("predicate", "argument", "crossturn", "joint")))
    probe.require(diag["predicate_decoder"] == "rank:competition" and diag["role_decoder"] == "rank:role-v3")
    probe.require(diag.get("segment_decoder") == ("rank:segment-empty" if candidate else None))
    probe.require(all(type(item["memory_eligible"]) is bool for item in output["events"]))


def isolated(rows, root, report, candidate):
    hashes = inventory(root, candidate)
    probe.require(probe.fingerprint(root) == report["engine"])
    env = dict(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PATH=os.defpath, LANG="C.UTF-8")
    child = subprocess.run([sys.executable, "-B", "-c", WORKER], cwd=root, env=env,
                           input=probe.canonical(probe.inputs(rows)), capture_output=True,
                           timeout=300, check=True)
    outputs, reads = json.loads(child.stdout)
    probe.require(inventory(root, candidate) == hashes and set(reads) == set(hashes))
    for output in outputs:
        check_route(output, candidate)
        probe.require(output["engine_version"] == report["engine_version"])
    scores = probe.score(rows, outputs)
    probe.require(scores == {key: report[key] for key in scores})
    return outputs, hashes


def buckets(row, output):
    turns = row["turns"]
    truth = probe.frames(row["events"], turns)
    frames = probe.frames(output["events"], turns)
    proposals = probe.pools(output, turns, "candidates")
    pool = probe.pools(output, turns, "argument_candidates")
    actual = probe.pools(output, turns, "triples")
    gold = probe.links(truth)
    old, predicted = probe.historical(gold), probe.historical(actual)
    wrong = predicted - old
    selected, expected = set(frames), set(truth)
    extra = selected - expected
    eligible = {tuple(item["predicate"]) for item in output["events"] if item["memory_eligible"]} & selected
    tagged = {tuple(item["predicate"]) for item in output["candidates"]
              if "rank:segment" in item["evidence"]}
    active = {tuple(item["predicate"]) for item in output["candidates"]
              if "rank:segment" in item["evidence"] and "fusion:alternative" not in item["evidence"]}
    reachable = {link for link in gold & pool if link[0] in selected}
    matched = selected & expected
    complete = {key for key in matched if frames[key][0] == truth[key][0]}
    strict = {key for key in matched if frames[key] == truth[key]}
    bad_facts = {key for key in matched if frames[key][1] != truth[key][1]}
    false_pred = {link for link in wrong if link[0] in extra}
    slots = {link[:2] for link in gold}
    wrong_span = {link for link in wrong if link[:2] in slots}
    flagged = dict(turn_exact=frames == truth, false_alarm=not truth and bool(frames),
                   rejected=bool(truth) and not frames, false_history=not old and bool(predicted),
                   tagged_turns=bool(tagged & proposals), active_turns=bool(active & proposals),
                   prior_active_turns=bool(active - proposals))
    groups = {key: {True} if value else set() for key, value in flagged.items()}
    groups.update(proposals=proposals, pool=pool, predicates=selected, matched=matched, extra=extra,
                  complete=complete, strict=strict, bad_facts=bad_facts, eligible=eligible,
                  extra_asserted={key for key in extra if frames[key][1][0] == "asserted"},
                  extra_eligible=extra & eligible, eligible_not_strict=eligible - strict,
                  roles=actual, hit=gold & actual, wrong_roles=actual - gold, reachable=reachable, oracle_hit=gold & pool,
                  history_hit=old & predicted, history_pool=old & pool, history_reachable=old & reachable,
                  wrong=wrong, wrong_predicate=false_pred, wrong_span=wrong_span,
                  extra_slot=wrong - false_pred - wrong_span,
                  wrong_eligible={link for link in wrong if link[0] in eligible},
                  tagged=tagged & proposals, active=active & proposals, emitted_active=active & selected)
    missing = old - predicted
    groups["history_no_proposal"] = {link for link in missing if link[0] not in proposals}
    missing -= groups["history_no_proposal"]
    groups["history_rejected"] = {link for link in missing if link[0] not in selected}
    missing -= groups["history_rejected"]
    groups.update(history_no_link=missing - pool, history_wrong_selection=missing & pool)
    return groups


def paired(rows, before, after):
    totals = defaultdict(Counter)
    lengths = defaultdict(Counter)
    activation = defaultdict(Counter)
    families = defaultdict(Counter)
    changes = Counter()
    for row, left, right in zip(rows, before, after, strict=True):
        base, new = buckets(row, left), buckets(row, right)
        size = len(row["turns"])
        group = lengths["1" if size == 1 else "2-19" if size < 20 else "20+"]
        group["turns"] += 1
        for key, prior in base.items():
            current = new[key]
            delta = len(current) - len(prior)
            totals[key].update(base=len(prior), candidate=len(current), delta=delta,
                               added=len(current - prior), removed=len(prior - current))
            if key in ("turn_exact", "false_alarm", "wrong", "hit", "strict", "predicates"):
                group[key + "_delta"] += delta
                families[row["family"]][key] += delta
        added = new["predicates"] - base["predicates"]
        exposure = "last" if new["active"] else "earlier_only" if new["prior_active_turns"] else "neither"
        activation[exposure].update(turns=1, added_predicates=len(added),
                                    changed_roles=int(base["roles"] != new["roles"]),
                                    wrong_added=len(new["wrong"] - base["wrong"]),
                                    wrong_removed=len(base["wrong"] - new["wrong"]),
                                    false_history_added=len(new["false_history"] - base["false_history"]))
        changes.update(new_active=len(added & new["active"]), new_on_silent=len(added) if not base["predicates"] else 0,
                       new_wrong_on_new_predicate=sum(link[0] in added for link in new["wrong"] - base["wrong"]),
                       new_hit_on_new_predicate=sum(link[0] in added for link in new["hit"] - base["hit"]))
    directions = defaultdict(Counter)
    for family in families.values():
        for key, delta in family.items():
            directions[key]["up" if delta > 0 else "down" if delta < 0 else "same"] += 1
    return dict(paired=dict(totals), by_turn_count=dict(lengths), activation=dict(activation),
                attribution=changes, family_directions=dict(directions))


def reconcile(summary, paired_counts, arm):
    counts = Counter({key: pair[arm] for key, pair in paired_counts.items()})
    for pair in paired_counts.values():
        probe.require(pair["added"] - pair["removed"] == pair["delta"] == pair["candidate"] - pair["base"])
    for key in ("strict", "complete", "turn_exact", "wrong", "false_alarm", "false_history", "rejected"):
        probe.require(counts[key] == summary[key])
    for key, metric, field in (("proposals", "candidate", "pred"), ("pool", "oracle", "pred"), ("oracle_hit", "oracle", "tp"),
                               ("predicates", "predicate", "pred"), ("matched", "predicate", "tp"),
                               ("roles", "role", "pred"), ("hit", "role", "tp"), ("history_hit", "history", "tp")):
        probe.require(counts[key] == summary[metric][field])
    probe.require(counts["wrong"] == counts["wrong_predicate"] + counts["wrong_span"] + counts["extra_slot"])
    probe.require(counts["wrong"] + counts["history_hit"] == summary["history"]["pred"])
    probe.require(counts["wrong_roles"] + counts["hit"] == counts["roles"])
    probe.require(counts["matched"] + counts["extra"] == counts["predicates"])
    probe.require(counts["history_hit"] <= counts["history_reachable"] <= counts["history_pool"])
    probe.require(counts["hit"] <= counts["reachable"] <= counts["oracle_hit"])
    probe.require(summary["history"]["gold"] == sum(counts["history_" + name] for name in
                  ("hit", "no_proposal", "rejected", "no_link", "wrong_selection")))


def difference(base, new):
    if isinstance(base, dict) and isinstance(new, dict):
        return {key: difference(base.get(key), new.get(key)) for key in base.keys() | new.keys()}
    return None if base is None or new is None else round(new - base, 6)


def stable(report):
    return {key: value for key, value in report.items() if key not in ("runtime", "base_runtime")}


def evaluate(stage):
    rows, lock, base = frozen()
    stage_candidate(stage)
    with probe.reference_root() as reference:
        replay = probe.evaluate(rows, lock, FREEZE, reference)
        probe.require(stable(replay) == stable(base))
        before, original = isolated(rows, reference, replay, False)
    run = probe.evaluate(rows, lock, FREEZE, stage, expected=CANDIDATE)
    after, current = isolated(rows, stage, run, True)
    changes = paired(rows, before, after)
    for arm, report in (("base", base), ("candidate", run)):
        reconcile(report["overall"], changes["paired"], arm)
    probe.require(frozen() == (rows, lock, base))
    evidence = dict(freeze_sha256=FREEZE, base_sha256=BASE, reference=probe.REFERENCE, revision=REVISION,
                    base_prediction_sha256=base["prediction_sha256"], prediction_sha256=run["prediction_sha256"],
                    base_engine=base["engine"], engine=run["engine"], base_runtime=replay["runtime"],
                    isolated_reads=dict(base=len(original), candidate=len(current)), route_checks_per_arm=len(rows),
                    changed_files={name: dict(base=original.get(name), candidate=value)
                                   for name, value in current.items() if original.get(name) != value},
                    delta={key: difference(base[key], run[key]) for key in ("overall", "conditions", "domains")},
                    **changes)
    return base, run, evidence


def audit(record=False):
    if record:
        probe.require(not RUN.exists() and not AUDIT.exists())
    with tempfile.TemporaryDirectory(prefix="selection16-") as stage:
        base, run, evidence = evaluate(Path(stage))
    for path, value in ((RUN, run), (AUDIT, evidence)):
        if record:
            with path.open("x", encoding="utf-8") as out:
                json.dump(value, out, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
                out.write("\n")
        else:
            archived = json.loads(path.read_bytes())
            probe.require(stable(archived) == stable(value))
    return dict(recorded=record, reproduced=not record, route_checks_per_arm=evidence["route_checks_per_arm"],
                base_prediction_sha256=base["prediction_sha256"], prediction_sha256=run["prediction_sha256"])


def profile():
    """Avoid carrying retained prediction buffers into the second arm's Linux peak RSS."""
    rows, _, base = frozen()
    run = json.loads(RUN.read_bytes())
    probe.require(run["engine"]["files_sha256"] == CANDIDATE and run["freeze_sha256"] == FREEZE)
    measurements = []
    with tempfile.TemporaryDirectory(prefix="selection16-") as directory, probe.reference_root() as reference:
        stage = Path(directory)
        stage_candidate(stage)
        for arm in ("base", "candidate", "candidate", "base"):
            folder, target = (reference, base) if arm == "base" else (stage, run)
            command = [sys.executable, "-B", str(probe.SCRIPT), "run", "--engine-root", str(folder)]
            if arm == "candidate":
                command.extend(("--engine-sha256", CANDIDATE))
            start = perf_counter_ns()
            child = subprocess.run(command, cwd=probe.ROOT, capture_output=True, check=True,
                                   env=dict(PATH=os.defpath, LANG="C.UTF-8", PYTHONHASHSEED="0"), timeout=300)
            seconds = (perf_counter_ns() - start) / 1e9
            actual = json.loads(child.stdout)
            probe.require(stable(actual) == stable(target))
            measurements.append(dict(arm=arm, prediction_sha256=actual["prediction_sha256"],
                                     evaluator_dialogues_per_s=round(len(rows) / seconds, 3),
                                     evaluator_wall_s=round(seconds, 6), runtime=actual["runtime"]))
    probe.require(frozen()[0] == rows)
    return dict(freeze_sha256=FREEZE, dialogues_per_run=len(rows), measurements=measurements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "replay", "profile"))
    args = parser.parse_args()
    try:
        result = profile() if args.action == "profile" else audit(args.action == "record")
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    except Exception as exc:
        # Suppress worker data and case-level errors, even when a preflight or checksum fails.
        sys.exit("SELECTION16 failed: " + type(exc).__name__)
