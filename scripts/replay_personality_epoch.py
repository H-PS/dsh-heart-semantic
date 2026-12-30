"""Paired, offline replay of R30 in a host clock domain and two replacements."""
import argparse
from hashlib import sha256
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

from s90_integrated.schema import ContractError
from s90_lanes import personality_epoch as epoch
from s90_lanes.integration import association
from s90_lanes.personality import PersonalitySession, _encode
from scripts import replay_personality_recovery as old
from scripts.export_s90_matrix import publish_json
from scripts.replay_personality98 import decision, session
from scripts.replay_personality_recovery import CONFIG, ROOT, digest, require

OUT = ROOT / "reports/s90-final/v3/PERSON-EPOCH-r47.json"
PAIRED_OUT = OUT.with_name("PERSON-EPOCH-r59.json")
BASE = OUT.with_name("PERSON98-r30.json")
FILES = Path("scripts/personality_epoch_inputs.txt")
SEEDS = (11, 23, 47)
ARMS = ("legacy", "lower", "higher")
CLOCKS = {"legacy": 32, "lower": 4, "higher": 32}
PAIRED_CLOCKS = dict(CLOCKS, json_lower=4, json_higher=32)
SCOPE = dict(schema="s90.personality.epoch.v1", host="NOT_RUN", model_blind="NOT_RUN",
             generation_calls=0, scope="synthetic R30 prefixes, single writer, simulated clocks",
             source_epoch=3, source_clock=30, target_epoch=4, clocks=CLOCKS)
PAIRED_SCOPE = dict(SCOPE, schema="s90.personality.epoch.paired.v1", clocks=PAIRED_CLOCKS,
                    parent="R47 canonical journal comparison at each host read",
                    columns=["ordinal", "wall_ns", "cpu_ns"])


def encoded(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def git(*args):
    return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()


def sources(paired=False):
    files = (ROOT / FILES).read_text().splitlines()
    require(files == sorted(set(files)) and len(files) == 83, "invalid replay manifest")
    for name in files:
        path = ROOT / name
        require(re.fullmatch(r"(?:baselines|s90_lanes|s90_integrated|scripts)/[\w/]+\.(py|json|txt)", name)
                and not re.search(r"/(holdout|source|license|notice|copying)", name, re.I)
                and path.resolve() == path, "unexpected input")
    files.extend([str(FILES), "scripts/replay_personality_epoch.py",
                  "scripts/test_replay_personality_epoch.py", str(BASE.relative_to(ROOT))])
    if paired:
        files.append(str(OUT.relative_to(ROOT)))
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in files}


def accepted(call):
    try:
        call()
    except ContractError:
        return False
    return True


def recover(blob, args, seal, target, *, reader=None, count=len):
    config = dict(CONFIG, count_tokens=count)
    if target is None:
        return PersonalitySession.restore(blob, expected_sha256=seal, **args, **config)
    return epoch.restore(blob, source_epoch=3, read_head=reader or (lambda: (target, seal)),
                         **args, **config)


def seals(blob):
    return [sha256(blob).hexdigest(), epoch.pin(blob, epoch=3)]


def deadline_controls():
    """Acceptability only. A legacy call with a different clock is outside its contract."""
    results = []
    for deadline in (0, 30, 50, 1e15):
        for withdrawn in (False, True):
            stages = iter(old.deliveries(8, "keep", True))
            with patch.object(association, "monotonic", lambda: 30):
                live = session()
                live.begin(**next(stages)[0])
                args = next(stages)[0]
                args["messages"][0]["expires_at"] = deadline
                live.begin(**args)
                if withdrawn:
                    args["messages"].append(dict(scope="local-room", speaker="reader", id="1",
                                                 version=2, withdrawn=True))
                    args["decisions"].append(decision(3, "revoke", review=1))
                    args.update(now_utc=3, through=3)
                    require(live.begin(**args) is None, "withdrawal produced reply")
                raw = live.checkpoint()
            legacy, pin = seals(raw)
            erased = dict(args, messages=[{k: v for k, v in row.items() if k != "expires_at"}
                                          for row in args["messages"]])
            record = dict(deadline=deadline, withdrawn=withdrawn, legacy=[], same=[], changed=[], erased=[])
            for now in (4, 32):
                with patch.object(association, "monotonic", lambda: now):
                    record["legacy"].append(accepted(lambda: recover(raw, args, legacy, None)))
                    record["same"].append(accepted(lambda: recover(raw, args, pin, 3)))
                    record["changed"].append(accepted(lambda: recover(raw, args, pin, 4)))
                    record["erased"].append(accepted(lambda: recover(raw, erased, pin, 4)))
            results.append(record)
    return results


def prepare(directory, smoke):
    with patch.object(association, "monotonic", lambda: 30):
        ctrl, hashes = old.reference(directory, smoke)
    if not smoke:
        require(encoded(ctrl) == encoded(json.loads(BASE.read_bytes())["controls"]), "R30 output drift")
    pins = [seals((directory / str(i)).read_bytes()) for i in range(ctrl["prefixes"])]
    require([v[0] for v in pins] == [v for group in hashes for v in group], "writer pin drift")
    return ctrl, pins


def rebased(blob, now):
    """Independent expected v1 bytes. The report clock is the only allowed delta."""
    data = json.loads(blob)
    if data["pas"]["report"] is not None:
        report = json.loads(data["pas"]["report"])
        require(report["watermark"] == 30, "source clock drift")
        report["watermark"] = now
        data["pas"]["report"] = json.dumps(report, ensure_ascii=True, sort_keys=True,
                                            separators=(",", ":"), allow_nan=False)
    return _encode(data)


def quote_controls():
    """Supplementary paired trials. Keep the original R30 denominator unchanged."""
    records = []
    for opening, closing in zip('“‘「『＂"', '”’」』＂"', strict=True):
        stages = iter(old.deliveries(8, "keep", True))
        with patch.object(association, "monotonic", lambda: 30):
            live = session()
            live.begin(**next(stages)[0])
            args, following = next(stages)[0], next(stages)[0]
            args["messages"][0]["text"] = "🌱她说：" + opening
            following["messages"][-1]["text"] = "我买了茶。" + closing
            live.begin(**args)
            blob = live.checkpoint()
            require(json.loads(json.loads(blob)["pas"]["report"])["closing"] == [closing], "missing quote")
            seal = epoch.pin(blob, epoch=3)
            expected = live.begin(**following)
            closed = live.checkpoint()
            closures = json.loads(json.loads(closed)["pas"]["report"])["closures"]
            require(closures == [1] and expected is not None, "quote did not close")
            row = dict(opening=opening, closures=closures, continuous=digest(expected))
        for key in ("lower", "higher"):
            with patch.object(association, "monotonic", lambda: CLOCKS[key]):
                recovered = recover(blob, args, seal, 4)
                require(recovered.checkpoint() == rebased(blob, CLOCKS[key]) and recovered.begin(**args) is None,
                        "lost open quote or duplicate")
                row[key] = digest(recovered.begin(**following))
                require(row[key] == row["continuous"] and recovered.checkpoint() == rebased(closed, CLOCKS[key]),
                        "quote continuation drift")
        records.append(row)
    return records


def distribution(timings):
    fields = {"samples": len(timings)}
    for name, xs in zip(("wall", "cpu"), zip(*timings, strict=True), strict=True):
        ordered = sorted(xs)
        for p in (50, 95, 99):
            fields[f"{name}_p{p}_ms"] = ordered[ceil(p * len(ordered) / 100) - 1] / 1e6
    return fields


def parent_gate(inputs, snapshot, before):
    """R47 comparison. All other operations use the identical recovery path."""
    return _encode(inputs) == before


def verify_samples(samples, costs, order, elapsed_ms):
    require(type(samples) is dict and samples.keys() == costs.keys() == PAIRED_CLOCKS.keys(),
            "missing paired arm")
    for arm, rows in samples.items():
        require(type(rows) is list and len(rows) == len(order), "wrong paired sample count")
        for row, ordinal in zip(rows, order, strict=True):
            require(type(row) is list and len(row) == 3 and all(type(v) is int for v in row)
                    and row[0] == ordinal and min(row[1:]) > 0, "invalid ordinal or timing")
        require(encoded(distribution([row[1:] for row in rows])) == encoded(costs[arm]),
                "percentiles disagree with samples")
    total_wall_ns = sum(row[1] for rows in samples.values() for row in rows)
    require(total_wall_ns <= elapsed_ms * 1e6, "samples exceed worker lifetime")


def worker(directory, smoke, pins, seed, paired=False):
    clocks = PAIRED_CLOCKS if paired else CLOCKS
    arms = tuple(clocks)
    schedule = []
    for case in old.cases(smoke):
        batches = [args for args, _ in old.deliveries(*case)]
        for index, args in enumerate(batches):
            schedule.append((args, batches[index-1] if index else None,
                             batches[index+1] if index+1 < len(batches) else None))
    require(len(schedule) == len(pins), "wrong pin count")
    measurements = {key: [] for key in arms}
    packets = {key: {} for key in arms}
    tally = {key: dict(suppressed=0, stale=0, retire=0, identical_state=0) for key in arms}
    late = rollback = old_low = 0
    rotation = SEEDS.index(seed)
    order = list(range(len(schedule)))
    if rotation == 1:
        order.reverse()
    if rotation == 2:
        order = order[1::2] + order[::2]
    for i in order:
        args, previous, following = schedule[i]
        blob = (directory / str(i)).read_bytes()
        require(seals(blob) == pins[i], "wrong ordinal pin")
        legacy, pin = pins[i]
        if previous:
            stale = (directory / str(i-1)).read_bytes()
        with patch.object(association, "monotonic", lambda: 4):
            old_low += int(accepted(lambda: recover(blob, args, legacy, None)))
            rollback += int(not accepted(lambda: recover(blob, args, pin, 3)))
            heads = iter(((4, pin), (5, pin) if i % 2 else (4, legacy)))
            old.denied(lambda: recover(blob, args, pin, 4, reader=heads.__next__))
            require(next(heads, None) is None, "missed second host read")
            late += 1
        shift = (i + rotation) % len(arms)
        for arm in arms[shift:] + arms[:shift]:
            calls = []

            def count(request):
                calls.append(1)
                return len(request)

            expected, domain = (legacy, None) if arm == "legacy" else (pin, 4)
            gate = parent_gate if arm.startswith("json_") else epoch._same_journals
            with (patch.object(association, "monotonic", lambda: clocks[arm]),
                  patch.object(epoch, "_same_journals", gate)):
                wall, cpu = perf_counter_ns(), process_time_ns()
                live = recover(blob, args, expected, domain, count=count)
                measurements[arm].append((perf_counter_ns()-wall, process_time_ns()-cpu))
                require(live.checkpoint() == rebased(blob, clocks[arm]), "restored state changed")
                tally[arm]["identical_state"] += 1
                require(live.begin(**args) is None and not calls, "duplicate or repeated token count")
                tally[arm]["suppressed"] += 1
                if previous:
                    old.denied(lambda: recover(stale, previous, expected, domain))
                    tally[arm]["stale"] += 1
                if following:
                    result = live.begin(**following)
                    if result is not None:
                        packet = result["shadow"]["pas"]["packet"]
                        require(packet["generation_calls"] == 0 and calls, "unexpected PAS calls")
                    packets[arm][i] = digest(result)
                else:
                    n = args["through"] + 1
                    extra = dict(args, through=n, now_utc=n,
                                 decisions=args["decisions"] + [decision(n, "review", tone="warm")])
                    old.denied(lambda: live.begin(**extra))
                    tally[arm]["retire"] += 1
    for arm in arms:
        require(packets[arm] == packets["legacy"], "packet divergence")
        ordered = [packets[arm][i] for i in sorted(packets[arm])]
        tally[arm].update(matches=len(ordered), continuation_sha256=digest(ordered))
    evidence = dict(arms=tally, head_changes_rejected=late, rollback_rejected=rollback,
                    old_low_accepted=old_low, deadlines=deadline_controls(), quotes=quote_controls(),
                    pins_sha256=digest(pins))
    run = dict(seed=seed, order_sha256=digest(order), evidence=evidence,
               rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               costs={k: distribution(v) for k, v in measurements.items()})
    if paired:
        run["samples"] = {arm: [[i, *pair] for i, pair in zip(order, times, strict=True)]
                          for arm, times in measurements.items()}
    return run


def process(directory, smoke, pins, seed, paired=False):
    data = encoded(dict(smoke=smoke, pins=pins, paired=paired))
    start = perf_counter_ns()
    result = subprocess.check_output(
        [sys.executable, "-B", "-X", f"pycache_prefix={directory}/cache", "-m",
         "scripts.replay_personality_epoch", "--worker", str(directory)],
        cwd=ROOT, input=data, timeout=300, env=dict(os.environ, PYTHONHASHSEED=str(seed)))
    elapsed = (perf_counter_ns() - start) / 1e6
    run = json.loads(result)
    require(run["seed"] == seed, "worker seed mismatch")
    return dict(run, elapsed_ms=elapsed, prefixes_per_s=round(1000 * len(pins) / elapsed, 4))


def measure(directory, smoke, controls, pins, paired=False):
    revision, files = git("rev-parse", "HEAD"), sources(paired)
    runs = [process(directory, smoke, pins, seed, paired) for seed in (SEEDS[:1] if smoke else SEEDS)]
    require(git("rev-parse", "HEAD") == revision and sources(paired) == files, "changed measurement inputs")
    return dict(PAIRED_SCOPE if paired else SCOPE, source_commit=revision,
                sources=files, controls=controls, runs=runs)


def verify_costs(run, n, arms=ARMS):
    require(type(run["elapsed_ms"]) is float and isfinite(run["elapsed_ms"]) and run["elapsed_ms"] > 0
            and type(run["rss_kib"]) is int and run["rss_kib"] > 0
            and type(run["prefixes_per_s"]) is float
            and run["prefixes_per_s"] == round(1000 * n / run["elapsed_ms"], 4), "bad process totals")
    costs = run["costs"]
    require(set(costs) == set(arms) and len(set(map(encoded, costs.values()))) == len(arms),
            "missing or repeated measurement")
    fields = {f"{kind}_p{p}_ms" for kind in ("wall", "cpu") for p in (50, 95, 99)}
    for cost in costs.values():
        require(set(cost) == fields | {"samples"} and type(cost["samples"]) is int and cost["samples"] == n
                and all(type(cost[k]) is float and isfinite(cost[k]) and cost[k] > 0 for k in fields)
                and all(cost[f"{k}_p50_ms"] <= cost[f"{k}_p95_ms"] <= cost[f"{k}_p99_ms"]
                        <= run["elapsed_ms"] for k in ("wall", "cpu")), "invalid time distribution")


def verify(doc, smoke, controls, pins, paired=False):
    revision = doc["source_commit"]
    scope = PAIRED_SCOPE if paired else SCOPE
    arms = tuple(scope["clocks"])
    expected = dict(scope, source_commit=revision, sources=sources(paired), controls=controls, runs=doc["runs"])
    require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision)
            and encoded(doc) == encoded(expected), "wrong sources, controls or scope")
    n, groups, turns = (56, 3, 48) if smoke else (360, 16, 320)
    require(len(pins) == n and controls["prefixes"] == n and controls["turns"] == turns
            and controls["life_uses"] == controls["trajectories"] == groups, "wrong panel")
    arm = dict(suppressed=n, stale=n-groups, matches=n-groups, retire=groups,
               identical_state=n, continuation_sha256=controls["continuation_sha256"])
    deadlines = [dict(deadline=d, withdrawn=w, legacy=[False, True], same=[False, True],
                      changed=[False, False], erased=[False, False])
                 for d in (0, 30, 50, 1e15) for w in (False, True)]
    evidence = dict(arms=dict.fromkeys(arms, arm), head_changes_rejected=n, rollback_rejected=n-groups,
                    old_low_accepted=groups, deadlines=deadlines, quotes=quote_controls(), pins_sha256=digest(pins))
    if paired and not smoke:
        parent = json.loads(OUT.read_bytes())
        changed = {"s90_lanes/personality_epoch.py", "s90_lanes/test_personality_epoch.py",
                   "scripts/replay_personality_epoch.py", "scripts/test_replay_personality_epoch.py"}
        files = expected["sources"]
        require(parent["source_commit"].startswith("c91bf0d")
                and set(files) == set(parent["sources"]) | {str(OUT.relative_to(ROOT))}
                and {k for k, v in parent["sources"].items() if files[k] != v} == changed
                and encoded(controls) == encoded(parent["controls"]), "R47 panel drift")
        original = dict(evidence, arms=dict.fromkeys(ARMS, arm))
        require([r["seed"] for r in parent["runs"]] == list(SEEDS)
                and all(encoded(r["evidence"]) == encoded(original) for r in parent["runs"]),
                "R47 outcomes changed")
    seeds = SEEDS[:1] if smoke else SEEDS
    require(encoded([run["seed"] for run in doc["runs"]]) == encoded(seeds), "worker drift")
    orders = (range(n), range(n-1, -1, -1), [*range(1, n, 2), *range(0, n, 2)])
    fields = {"seed", "rss_kib", "elapsed_ms", "prefixes_per_s", "evidence", "order_sha256", "costs"}
    if paired:
        fields.add("samples")
    for run, order in zip(doc["runs"], orders):
        require(set(run) == fields and run["order_sha256"] == digest(list(order))
                and encoded(run["evidence"]) == encoded(evidence), "divergent replay")
        verify_costs(run, n, arms)
        if paired:
            verify_samples(run["samples"], run["costs"], order, run["elapsed_ms"])
    require(len({encoded(r["costs"]) for r in doc["runs"]}) == len(seeds), "reused process timing")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("smoke", "write", "check"):
        mode.add_argument("--" + name, action="store_true")
    cli.add_argument("--paired", action="store_true", help="include both R47 controls and raw ns samples")
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        run = worker(Path(args.worker), **json.load(sys.stdin), seed=int(os.environ["PYTHONHASHSEED"]))
        sys.stdout.buffer.write(encoded(run))
        return
    path = PAIRED_OUT if args.paired else OUT
    revision, files = git("rev-parse", "HEAD"), sources(args.paired)
    if args.write:
        require(not path.exists() and not git("status", "--short", "--", *files), "dirty inputs or archive exists")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        controls, pins = prepare(directory, args.smoke)
        doc = (json.loads(path.read_bytes()) if args.check
               else measure(directory, args.smoke, controls, pins, args.paired))
        verify(doc, args.smoke, controls, pins, args.paired)
        data = encoded(doc)
        if args.check:
            require(path.read_bytes() == data and not git("diff", "--name-only", doc["source_commit"], "--", *files),
                    "changed archive or input commit")
            reverse = process(directory, False, pins, SEEDS[1], args.paired)
            if args.paired:
                verify_costs(reverse, len(pins), PAIRED_CLOCKS)
                verify_samples(reverse["samples"], reverse["costs"], range(len(pins)-1, -1, -1),
                               reverse["elapsed_ms"])
            require(encoded(reverse["evidence"]) == encoded(doc["runs"][1]["evidence"]), "reverse replay changed")
    require(revision == git("rev-parse", "HEAD") and files == sources(args.paired), "input drift")
    if args.write:
        require(doc["source_commit"] == revision, "changed revision")
        publish_json(path, data, create_only=True)
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
