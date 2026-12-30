"""Pair continuous delivery with same-clock recovery and two memory ablations."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.personality_epoch import pin
from s90_lanes.personality_preference import Approval, binding
from s90_lanes.preference_recovery import checkpoint, restore
from s90_lanes.test_personality_preference import guarded, message, project
from scripts import audit_preference_history as history
from scripts.export_s90_matrix import publish_json
from scripts.replay_personality98 import BINDING, decision, publication
from scripts.replay_personality_epoch import SEEDS, encoded, git
from scripts.replay_personality_recovery import ROOT, digest, require

CASES = ("control", "late_denial", "late_change")
ARMS = ("continuous", "restored", "drop_denials", "drop_revisions")
COUNTS = (7, 52)
OUT = history.OUT.with_name("PERSON-PREFERENCE-handoff-r69.json")


def _attempt(live, messages, rows, reads):
    reads.clear()
    try:
        result = project(live, messages, rows)
    except ContractError as exc:
        return dict(reason=str(exc), reads=reads.copy(), packet=None, source=None)
    return dict(reason=None, reads=reads.copy(), packet=digest(result) if result else None,
                source=result["selected"]["sources"]["length"] if result else None)


def _follow(live, messages, rows, reads):
    events = dict(retry=_attempt(live, messages, rows, reads))
    for name, options in (("work", dict(occasion="work")), ("override", dict(length="normal")),
                          ("fresh", {})):
        n = len(rows) + 1
        messages.append(message(n))
        rows.append(decision(n, **options))
        events[name] = _attempt(live, messages, rows, reads)
    return events


def trial(fault, count, timings=None, copies=None):
    require(fault in CASES and type(count) is int and count in COUNTS, "invalid handoff case")
    messages, rows, stamps, reads, prefix = [], [], {}, [], []
    inject = False

    def latest(seq):
        reads.append(seq)
        if inject and len(reads) == 2 and seq == 2:
            if fault == "late_denial":
                return None
            if fault == "late_change":
                return stamps[seq]._replace(revision=2)
        return stamps[seq]

    live = guarded(latest)
    for occasion in ("daily", "work"):
        n = len(rows) + 1
        source = message(n, text=f"以后在{occasion}场合简短些。", long_term_intent=True)
        messages.append(source)
        rows.append(decision(n, occasion=occasion))
        require(project(live, messages, rows) and not reads, "invalid preference turn")
        rows.append(decision(n+1, "review", occasion=occasion, length="brief"))
        stamps[n+1] = Approval(1, n, binding(publication(), source, *rows[-2:]))
        require(project(live, messages, rows) is None and not reads, "invalid control")
    for i in range(2, count):
        n, override = len(rows)+1, i % 3 == 0
        messages.append(message(n, text="这次完整说。" if override else "继续。"))
        rows.append(decision(n, occasion="work" if i % 2 else "daily", length="normal" if override else None))
        prefix.append(digest(project(live, messages, rows)))
    messages.append(message(len(rows)+1, text="继续说。"))
    rows.append(decision(len(rows)+1))
    inject = True
    first = _attempt(live, messages, rows, reads)
    inject = False
    raw = checkpoint(live)
    head = 8, pin(raw, epoch=8)
    if copies is not None:
        payload = dict(messages=messages, rows=rows, raw=raw.decode(), settings=live._live._settings)
        copies[f"{count}/{fault}"] = payload, head
    arms = {}
    for arm in ARMS:
        candidate = live
        if arm != "continuous":
            reads.clear()
            start = perf_counter_ns()
            candidate = restore(raw, source_epoch=8, read_head=lambda: head, latest=latest,
                                messages=messages, decisions=rows, activities=[], through=len(rows),
                                now_utc=len(rows), **BINDING, **live._live._settings, count_tokens=len)
            elapsed = perf_counter_ns() - start
            require(not reads, "unexpected approval read while restoring")
            if arm == "restored" and timings is not None:
                timings.append(elapsed)
            # Ablate only the loaded observation, never the live approval reader or PAS.
            if arm in ("drop_denials", "drop_revisions"):
                seen = candidate._live.observed
                candidate._live.observed = {k: v for k, v in seen.items()
                                            if (v is None) != (arm == "drop_denials")}
        arms[arm] = _follow(candidate, messages.copy(), rows.copy(), reads)
    return dict(prefix=digest(prefix), first=first, arms=arms)


def score(rows, count):
    require(type(count) is int and count in COUNTS and set(rows) == set(CASES), "missing case")
    prior = json.loads(history.OUT.read_bytes())["runs"]
    reference = prior[0]["measurements"][str(count)]["stories"]
    history.summarize(reference, count)
    require(len(prior) == len(SEEDS) and all(
        encoded(run["measurements"][str(count)]["stories"]) == encoded(reference)
        for run in prior), "inconsistent R68 replay")
    baseline = rows["control"]["arms"]["continuous"]
    for name in ("work", "override", "fresh"):
        require(re.fullmatch("[0-9a-f]{64}", baseline[name]["packet"] or ""), "missing legal fingerprint")
    stale = dict.fromkeys(ARMS, 0)
    duplicates = work = fresh = matches = 0
    refused = dict(reason="stale preference approval", reads=[2], source=None, packet=None)
    consumed = dict(reason=None, reads=[2, 2], source=None, packet=None)
    for fault, row in rows.items():
        old = reference[fault]
        first = dict(reason=old["first_reason"], reads=old["first_reads"],
                     source=2 if fault == "control" else None, packet=old["first_packet"])
        require(set(row) == {"prefix", "first", "arms"} and row["prefix"] == old["prefix"]
                and encoded(row["first"]) == encoded(first) and set(row["arms"]) == set(ARMS),
                "wrong first delivery or prefix")
        arms = row["arms"]
        matches += encoded(arms["continuous"]) == encoded(arms["restored"])
        for arm, observed in arms.items():
            vulnerable = (fault, arm) in {("late_denial", "drop_denials"),
                                          ("late_change", "drop_revisions")}
            blocked = fault != "control" and not vulnerable
            expected = dict(retry=refused if blocked else consumed,
                            work=dict(reason=None, reads=[4, 4], source=4, packet=baseline["work"]["packet"]),
                            override=dict(reason=None, reads=[], source="turn", packet=baseline["override"]["packet"]),
                            fresh=refused if blocked else dict(reason=None, reads=[2, 2], source=2,
                                                               packet=baseline["fresh"]["packet"]))
            require(encoded(observed) == encoded(expected), f"incorrect outcome at {count}/{fault}/{arm}")
            duplicates += observed["retry"]["packet"] is not None
            work += bool(observed["work"]["packet"] and observed["override"]["packet"])
            if observed["fresh"]["packet"]:
                if fault == "control":
                    fresh += 1
                else:
                    stale[arm] += 1
    return dict(stale=stale, duplicates=duplicates, work_and_override=work, legitimate_fresh=fresh,
                restored_matches=matches)


def reopen(payloads, read_head):
    """Use only the private transfer and independently read simulated keeper."""
    receipts = {}
    for key, payload in payloads.items():
        messages, rows = payload["messages"], payload["rows"]
        reads = []

        def latest(seq):
            reads.append(seq)
            turn, review = rows[seq-2:seq]
            source = next(m for m in messages if m["id"] == turn["id"])
            return Approval(1, seq-1, binding(publication(), source, turn, review))

        def mount(record):
            return restore(record.encode(), source_epoch=8, read_head=lambda: read_head(key), latest=latest,
                           messages=messages, decisions=rows, activities=[], through=len(rows),
                           now_utc=len(rows), **BINDING, **payload["settings"], count_tokens=len)

        live = mount(payload["raw"])
        count, name = key.split("/")
        other = "late_change" if name != "late_change" else "late_denial"
        try:
            mount(payloads[count + "/" + other]["raw"])
        except ContractError as exc:
            require(str(exc) == "stale personality head", "refused for the wrong reason")
        else:
            raise ValueError("swapped record accepted")
        require(not reads, "approval queried during handoff")
        events = _follow(live, messages.copy(), rows.copy(), reads)
        receipts[key] = dict(wrong_pin_denied=True, result=digest(events))
    return receipts


def isolated(copies):
    payloads = {key: value[0] for key, value in copies.items()}
    heads = {key: value[1] for key, value in copies.items()}
    with TemporaryDirectory() as directory:
        path = Path(directory) / "pins.json"
        path.write_bytes(encoded(heads))
        data = subprocess.check_output([sys.executable, "-B", "-m", "scripts.audit_preference_handoff",
                                        "--receiver", str(path)], input=encoded(payloads), cwd=ROOT, timeout=120)
    return json.loads(data)


def worker(seed):
    wall, cpu = perf_counter_ns(), process_time_ns()
    panel, costs, copies = {}, {}, {}
    for count in COUNTS:
        costs[str(count)] = timings = []
        rows = {fault: trial(fault, count, timings, copies) for fault in CASES}
        panel[str(count)] = dict(stories=rows, summary=score(rows, count))
    receipts = isolated(copies)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return dict(seed=seed, observations=panel, reopened=receipts, restore_ns=costs, wall_ns=perf_counter_ns()-wall,
                child_cpu_ns=int((child.ru_utime + child.ru_stime)*1e9), child_rss_kib=child.ru_maxrss,
                cpu_ns=process_time_ns()-cpu, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def validate(run, reference, seed):
    costs = {name: run[name] for name in ("wall_ns", "cpu_ns", "rss_kib", "child_cpu_ns", "child_rss_kib")}
    times = run["restore_ns"]
    keys = {str(n) for n in COUNTS}
    require(set(reference) == keys and type(times) is dict and set(times) == keys
            and all(type(v) is int and v > 0 for v in costs.values()), "invalid resources")
    for key, values in times.items():
        require(type(values) is list and len(values) == len(CASES)
                and all(type(v) is int and v > 0 for v in values), "missing restore timings")
        stories = reference[key]["stories"]
        require(encoded(reference[key]) == encoded(dict(stories=stories, summary=score(stories, int(key)))),
                "incorrect totals")
    require(sum(map(sum, times.values())) <= costs["wall_ns"], "restore times exceed total")
    reopened = {f"{key}/{fault}": dict(wrong_pin_denied=True, result=digest(row["arms"]["continuous"]))
                for key, group in reference.items() for fault, row in group["stories"].items()}
    expected = dict(seed=seed, observations=reference, restore_ns=times, reopened=reopened, **costs)
    require(encoded(expected) == encoded(run), "inconsistent worker")


def inputs():
    files = history.inputs()
    for name in ("s90_lanes/preference_recovery.py", "s90_lanes/test_preference_recovery.py",
                 "scripts/audit_preference_handoff.py", "scripts/test_preference_handoff.py",
                 history.OUT.relative_to(ROOT).as_posix()):
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("worker", "write", "check"):
        modes.add_argument("--" + name, action="store_true")
    modes.add_argument("--receiver", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.receiver:
        receipts = reopen(json.load(sys.stdin), lambda key: tuple(json.loads(args.receiver.read_bytes())[key]))
        sys.stdout.buffer.write(encoded(receipts))
        return
    if args.worker:
        sys.stdout.buffer.write(encoded(worker(int(os.environ["PYTHONHASHSEED"]))))
        return

    files, head = inputs(), git("rev-parse", "HEAD")
    require(not git("status", "--short", "--", *files), "uncommitted handoff inputs")
    if args.write:
        require(not OUT.exists(), "immutable comparison already exists")
        revision = head
        runs = [json.loads(subprocess.check_output(
            [sys.executable, "-B", "-m", "scripts.audit_preference_handoff", "--worker"],
            env=dict(os.environ, PYTHONHASHSEED=str(seed)), cwd=ROOT, timeout=300)) for seed in SEEDS]
        reference = runs[0]["observations"]
    else:
        saved = json.loads(OUT.read_bytes())
        revision, runs = saved["source_commit"], saved["runs"]
        repeated = worker(0)
        reference = repeated["observations"]
        validate(repeated, reference, 0)
    require(type(revision) is str and re.fullmatch("[a-f0-9]{40}", revision)
            and not git("diff", "--name-only", revision, "--", *files), "wrong source revision")
    for seed, run in zip(SEEDS, runs, strict=True):
        validate(run, reference, seed)
    require(head == git("rev-parse", "HEAD") and files == inputs(), "late drift")
    raw = encoded(dict(schema="s90.preference.handoff.v1", source_commit=revision, sources=files,
                       synthetic=True, host="NOT_RUN", generation_calls=0, runs=runs,
                       scope="single writer, same clock, simulated independent pin, complete delivery",
                       arms=ARMS, cases=CASES, counts=COUNTS, restore_ns_order=CASES))
    if args.write:
        publish_json(OUT, raw, create_only=True)
    require(OUT.read_bytes() == raw, "handoff evidence drift")
    for count, group in reference.items():
        print(count, group["summary"])
    for run in runs:
        print(run["seed"], round(run["wall_ns"]/1e9, 3), len(run["reopened"]), run["rss_kib"], run["child_rss_kib"])


if __name__ == "__main__":
    main()
