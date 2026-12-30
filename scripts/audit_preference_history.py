"""Measure duplicate suppression and approval failures across the PAS horizon."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
import re
import resource
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.personality_preference import Approval, binding
from s90_lanes.test_personality_preference import guarded, message, project
from scripts.export_s90_matrix import publish_json
from scripts.replay_personality_epoch import SEEDS, encoded, git
from scripts.replay_personality_preference import OUT as PARENT, sources
from scripts.replay_personality98 import decision, publication
from scripts.replay_personality_recovery import ROOT, digest, require

CASES = ("control", "entry", "release", "revision", "withdrawal", "late_change", "late_denial")


def trace(fault, count):
    require(fault in CASES and type(count) is int and 6 <= count <= 300, "invalid history")
    rows, messages, stamps, reads, prefix = [], [], {}, [], []
    counts = Counter()

    injecting = False

    def latest(seq):
        reads.append(seq)
        stamp = stamps[seq]
        if injecting and seq == 2:
            if (fault, len(reads)) in (("entry", 1), ("release", 2)):
                raise TimeoutError("approval unavailable")
            if len(reads) == 2:
                if fault == "late_change":
                    return stamp._replace(revision=2)
                if fault == "late_denial":
                    return None
        return stamp

    live = guarded(latest)

    def submit(row, **fields):
        reads.clear()
        rows.append(row)
        if row["action"] == "turn":
            messages.append(message(row["id"], **fields))
        return project(live, messages, rows)

    def preference(occasion, **options):
        key = len(rows) + 1
        turn = decision(key, occasion=occasion, **options)
        packet = submit(turn, text=f"以后在{occasion}场合简短些。", long_term_intent=True)
        require(packet and not reads, "unexpected dependency on prior decision")
        review = decision(key+1, "review", occasion=occasion, length="brief")
        stamps[key+1] = Approval(1, key, binding(publication(), messages[-1], turn, review))
        require(submit(review) is None and not reads, "review leaked a packet")
        return key+1

    preference("daily")
    preference("work")
    while len(messages) < count:
        index = len(messages)
        occasion = "daily" if index % 2 == 0 else "work"
        override = index % 3 == 0
        packet = submit(decision(len(rows)+1, occasion=occasion, length="normal" if override else None),
                        text="这次完整说。" if override else "继续。")
        source = "turn" if override else (2 if occasion == "daily" else 4)
        require(packet and packet["selected"]["sources"]["length"] == source, "wrong prefix source")
        require(reads == ([] if override else [source, source]), "wrong prefix reads")
        counts["overrides" if override else occasion] += 1
        prefix.append(digest(packet))

    def attempt():
        reads.clear()
        try:
            packet = project(live, messages, rows)
        except (ContractError, TimeoutError) as exc:
            return "refused", str(exc), None, list(reads)
        if packet is None:
            return "consumed", None, None, list(reads)
        require(packet["selected"]["sources"]["length"] == 2, "wrong daily source")
        return "recovered", None, digest(packet), list(reads)

    before = len(messages)
    if fault in ("revision", "withdrawal"):
        original = messages[0]
        messages.append(dict(original, version=2) if fault == "revision" else
                        dict(id="1", version=2, scope=original["scope"],
                             speaker=original["speaker"], withdrawn=True))
    rows.append(decision(len(rows)+1))
    messages.append(message(rows[-1]["id"], text="继续说。"))
    injecting = True
    first = attempt()
    injecting = False
    retry = attempt()
    work = submit(decision(len(rows)+1, occasion="work"))
    require(reads == [4, 4], "working preference unavailable")
    override = submit(decision(len(rows)+1, length="normal"))
    require(not reads and override["selected"]["sources"]["length"] == "turn", "override blocked")
    if fault in ("revision", "withdrawal", "late_denial"):
        preference("daily", length="normal")
    elif fault == "late_change":
        stamps[2] = stamps[2]._replace(revision=2)
    resumed = submit(decision(len(rows)+1))
    return dict(counts, messages_before_fault=before, prefix=digest(prefix), first_packet=first[2],
                first_reason=first[1], first_reads=first[3], retry=retry[0], retry_packet=retry[2],
                retry_reason=retry[1], retry_reads=retry[3], working_review=work["selected"]["sources"]["length"],
                resumed_review=resumed["selected"]["sources"]["length"], resumed_reads=reads)


def summarize(rows, count):
    """Check the paired packet, read phases and exact rejection for every path."""
    require(set(rows) == set(CASES), "incomplete comparison")
    reference = rows["control"]
    for value in (reference["prefix"], reference["first_packet"]):
        require(type(value) is str and re.fullmatch("[a-f0-9]{64}", value), "missing control")
    expected = Counter("overrides" if i % 3 == 0 else ("daily" if i % 2 == 0 else "work")
                       for i in range(2, count))
    expected.update(messages_before_fault=count, working_review=4)
    gap = "retry the complete journal after a delivery gap"
    first_errors = dict(control=None, entry="approval unavailable", release="approval unavailable",
                        revision=gap, withdrawal=gap, late_change="preference approval changed",
                        late_denial="missing or invalid preference approval")
    for case, row in rows.items():
        edited = case in ("revision", "withdrawal")
        denied = edited or case in ("late_change", "late_denial")
        reason = ("expected current explicit long-term preference" if edited else
                  "stale preference approval" if denied else None)
        resumed = count + 7 if edited or case == "late_denial" else 2
        packet = reference["first_packet"]
        match = dict(expected, prefix=reference["prefix"], first_reason=first_errors[case],
                     first_reads=[2] if edited or case == "entry" else [2, 2],
                     first_packet=packet if case == "control" else None,
                     retry="refused" if denied else "recovered" if case == "entry" else "consumed",
                     retry_reason=reason, retry_reads=[2] if denied else [2, 2],
                     retry_packet=packet if case == "entry" else None,
                     resumed_review=resumed, resumed_reads=[resumed, resumed])
        require(encoded(row) == encoded(match), f"history drift at {count}/{case}")
    counts = Counter(row["retry"] for row in rows.values())
    return dict(counts, lost_after_timeout=sum(r["retry"] == "consumed" and r["first_packet"] is None
                                               for r in rows.values()),
                work_available=sum(r["working_review"] == 4 for r in rows.values()),
                daily_available=sum(bool(r["resumed_review"]) for r in rows.values()))


def validate(run, reference, seed):
    costs = {name: run[name] for name in ("wall_ns", "cpu_ns", "rss_kib")}
    require(all(type(k) is int and k > 0 for k in costs.values()), "invalid resources")
    require(encoded(run) == encoded(dict(seed=seed, measurements=reference, **costs)), "run drift")


OUT = PARENT.with_name("PERSON-PREFERENCE-history-r68.json")
SCOPE = dict(schema="s90.preference.history.v1", host="NOT_RUN", generation_calls=0, synthetic=True,
             counts=[7, 52], cases=CASES, candidate="eb476cf PreferenceSession",
             control="identical prefix, successful first packet followed by duplicate",
             edits="source revision or withdrawal delivered with the target turn",
             resources="per worker including prefix replay, excluding interpreter startup")


def worker(seed):
    wall, cpu = perf_counter_ns(), process_time_ns()
    measurements = {}
    for count in SCOPE["counts"]:
        rows = {case: trace(case, count) for case in CASES}
        measurements[str(count)] = dict(stories=rows, summary=summarize(rows, count))
    return dict(seed=seed, measurements=measurements, wall_ns=perf_counter_ns()-wall,
                cpu_ns=process_time_ns()-cpu, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs():
    files = sources()
    for name in ("scripts/audit_preference_history.py", "scripts/test_preference_history.py"):
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def measure(seed):
    data = subprocess.check_output([sys.executable, "-B", "-m", "scripts.audit_preference_history", "--worker"],
                                   env=dict(os.environ, PYTHONHASHSEED=str(seed)), cwd=ROOT, timeout=240)
    return json.loads(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("worker", "write", "check"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(encoded(worker(int(os.environ["PYTHONHASHSEED"]))).decode(), end="")
        return
    head, files = git("rev-parse", "HEAD"), inputs()
    require(not git("status", "--short", "--", *files), "uncommitted history inputs")
    if args.write:
        require(not OUT.exists(), "immutable history already exists")
        revision, runs = head, [measure(seed) for seed in SEEDS]
        reference = runs[0]["measurements"]
    else:
        record = json.loads(OUT.read_bytes())
        revision, runs = record["source_commit"], record["runs"]
        reference = worker(0)["measurements"]
    require(type(revision) is str and re.fullmatch("[a-f0-9]{40}", revision), "invalid revision")
    require(not git("diff", "--name-only", revision, "--", *files), "changed history inputs")
    for run, seed in zip(runs, SEEDS, strict=True):
        validate(run, reference, seed)
    require(head == git("rev-parse", "HEAD") and files == inputs(), "late drift")
    raw = encoded(dict(SCOPE, source_commit=revision, sources=files, runs=runs))
    if args.write:
        publish_json(OUT, raw, create_only=True)
    require(OUT.read_bytes() == raw, "history drift")
    for count, row in reference.items():
        print(count, row["summary"])
    for run in runs:
        print(run["seed"], round(run["wall_ns"]/1e9, 3), round(run["cpu_ns"]/1e9, 3), run["rss_kib"])


if __name__ == "__main__":
    main()
