"""Cross host ownership and snapshot time in an isolated simulated journal."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import resource
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from s90_lanes.device.ordered import OrderedJournal
from s90_lanes.device.reserved import HostReservedJournal, UNRESOLVED
from scripts import replay_device_receipts as base
from scripts import replay_device_restore as restore
from scripts import replay_device_wal as wal
from scripts.replay_device_receipts import ReceiptJournal, encode, require


class WriteOnly(OrderedJournal):
    """Local conflict first, original visibility rule."""
    read = HostReservedJournal.read


class ReadOnly(OrderedJournal):
    """Original commit order, local owner check on unresolved reads."""
    _reserve = HostReservedJournal._reserve


BOOKS = dict(held=HostReservedJournal, write=WriteOnly, read=ReadOnly, ordered=OrderedJournal)
TIMED = ("parent", "held", "ordered")
# local snapshot, host snapshot, retrying owner
POINTS = dict(host_same=("final", "empty", 17), host_other=("final", "empty", 71),
              displaced=("final", "other", 71), local_empty=("empty", "held", 17),
              local_pending=("pending", "held", 17), both_empty=("empty", "empty", 17))
OUT = base.OUT.with_name("DEVICE-RECEIPT-order-r65.json")
SCOPE = dict(base.SCOPE, schema="s90.device.order.v1", parent="c30d3b4", candidate="cc6be0b",
             timed=list(TIMED), arms=list(BOOKS), points={k: list(v) for k, v in POINTS.items()},
             boundary="offline simulation; host replacement injected; both empty permits reuse",
             columns_restore=["case", "attempts", "host_owner", "view17", "view71"])


def create(path, name):
    return OrderedJournal.create(path / (name + ".db"), device=11, host_path=path / (name + "-host.db"))


def cut(book):
    require(base.mp.parent_process() is not None, "child required")

    class ExitAfterHost(ReceiptJournal):
        def _reserve(self, owner, operation):
            super()._reserve(owner, operation)
            os._exit(77)

    class Interrupted(OrderedJournal):
        @property
        def _host(self):
            host = super()._host
            return ExitAfterHost(host.path, host.device, host.generation)

    interrupted = Interrupted(book.path, book.device, book.generation, book.host_path)
    base.trial("ordered", interrupted, base.cases(True)[0], "first")


def interruptions(directory):
    race = create(directory, "race")
    empty = restore.backup(race.path, "empty")
    new = sorted(wal.contenders(race))
    empty.replace(race.path)
    restored = wal.contenders(race)
    book = create(directory, "cut")
    child = base.SPAWN.Process(target=cut, args=(book,))
    child.start()
    base.join(child, 77)
    local = ReceiptJournal.read(book, 17, 1)
    denied = wal.contenders(book)
    case = base.cases(True)[0]
    retry = base.trial("ordered", book, case, "retry")[:-1]
    require(new == [0, 1] and restored == denied == [0, 0] and local is None
            and encode(retry) == encode(base.expected(case, "reserve", "retry")), "cut or race drift")
    return dict(new=new, after_restore=restored, after_cut=denied, local_after_cut=local,
                retry_after_cut=retry, exitcode=77)


def issue(book, case, owner):
    """Same initial goal and observations as base.prepare, varying only owner."""
    operation, ((key, guard), variant, mode) = case
    original = dict(power=variant == 1, level=3 + variant, mute=variant == 2)
    desired = dict(power=not original["power"], level=19 + variant, mute=not original["mute"])
    goal = {key: desired[key]}
    if mode == "progress":
        goal[guard] = desired[guard]
    sim = base.RecordedSimulator(book)
    sim.connect(base.PANEL)
    lease = sim.grant(owner, base.ALL, ttl=20, simulate=True)
    plan = sim.preview(lease, goal)
    before = sim.sample(lease, base.PANEL, base.ALL, original)
    approval = sim.confirm(lease, plan, before, operation=operation)
    try:
        ticket = sim.simulate(lease, approval)
    except ValueError as exc:
        require(str(exc) == "operation already reserved" and sim.status["state"] == "stopped"
                and sim.status["simulated_attempts"] == 0, "unexpected denial")
        return 0
    require(type(ticket) is base.Attempt and sim.status["simulated_attempts"] == 1, "missing attempt")
    return 1


def view(book, owner, operation):
    try:
        result = book.read(owner, operation)
    except ValueError as exc:
        require(str(exc) == "inconsistent host reservation", "unexpected read error")
        return "inconsistent"
    if result is None:
        return None
    if not result.settled:
        require(result == UNRESOLVED, "invalid pending result")
        return "pending"
    return [result.status, result.proven_steps]


def rows(book):
    with book._connection() as db:
        return db.execute("SELECT operation, owner, status, proven FROM attempts ORDER BY operation").fetchall()


def snapshots(book, panel, name):
    # Capture an actual unverified run in a fork of the same empty generation.
    backup = restore.backup
    local = dict(empty=backup(book.path, name + "-empty"), final=book.path)
    host = dict(empty=backup(book.host_path, name + "-unused"), held=book.host_path)
    pending = replace(book, path=backup(book.path, name + "-pending"),
                      host_path=backup(book.host_path, name + "-paired"))
    other = replace(book._host, path=backup(book.host_path, name + "-other"))
    for case in panel:
        require(issue(pending, case, 17) == 1, "pending fixture did not issue")
        other._reserve(71, case[0])
    local["pending"], host["other"] = pending.path, other.path
    return local, host


def replay(arm, name, origin, paths, panel):
    point, custody, owner = POINTS[name]
    local, host = paths
    label = arm + "-" + name
    fork = BOOKS[arm](restore.backup(local[point], label + ".db"), origin.device, origin.generation,
                      restore.backup(host[custody], label + "-host.db"))
    original = rows(fork)
    initial = rows(fork._host)
    ids = sorted(case[0] for case in panel)
    pending = [(op, 17, None, None) for op in ids]
    final = []
    for case in sorted(panel):
        _, status, _, _, _, steps = base.expected(case, "held", "first")
        final.append((case[0], 17, status, steps))
    require(original == {"empty": [], "pending": pending, "final": final}[point],
            "wrong local snapshot")
    expected = [] if custody == "empty" else [(op, 17 if custody == "held" else 71, None, None) for op in ids]
    require(initial == expected, "wrong host snapshot")
    results = []
    for case in panel:
        op = case[0]
        attempts = issue(fork, case, owner)
        results.append([op, attempts, None, view(fork, 17, op), view(fork, 71, op)])
    require(rows(fork) == (pending if name == "both_empty" else original), "local history changed")
    settled = rows(fork._host)
    require([row[0] for row in settled] in ([], ids) and all(row[2:] == (None, None) for row in settled),
            "missing or settled host claims")
    owners = {row[0]: row[1] for row in settled}
    for row in results:
        row[2] = owners.get(row[0])
    return results


def expected(case, arm, name):
    op = case[0]
    _, _, settled, status, steps, _ = base.expected(case, "held", "retry")
    prior = [status, steps] if settled else "pending"
    if name in ("local_empty", "local_pending", "both_empty"):
        return [op, int(name == "both_empty"), 17, "pending", None]
    if name == "displaced":
        claim = 71
    elif arm in ("held", "read"):
        claim = 17 if name == "host_same" else 71
    else:
        claim = None
    foreign = "pending" if claim == 71 and arm in ("held", "write") else None
    return [op, 0, claim, prior if claim == 17 else "inconsistent", foreign]


def counts(name, results):
    empty = POINTS[name][1] == "empty"
    return dict(samples=len(results), attempts=sum(row[1] for row in results),
                new_claims=sum(empty and row[2] is not None for row in results),
                foreign_visible=sum(row[4] is not None for row in results),
                inconsistent=sum(row[3] == "inconsistent" for row in results),
                pending=sum(row[3] == "pending" for row in results),
                settled=sum(isinstance(row[3], list) for row in results))


def summary(panel, name, results):
    families = {}
    for case, row in zip(panel, results, strict=True):
        require(case[0] == row[0], "unexpected case id")
        families.setdefault(case[1][2], []).append(row)
    return dict(counts=counts(name, results),
                by_family={k: counts(name, v) for k, v in families.items()},
                outcomes_sha256=sha256(encode(results)).hexdigest())


def points(arm):
    return tuple(POINTS) if arm in TIMED else ("host_same", "host_other", "displaced")


def worker(pipe, directory, seed, smoke):
    panel = base.cases(smoke)
    books = dict(parent=None, held=restore.create(directory, "held"), ordered=create(directory, "ordered"))
    paths = {arm: snapshots(books[arm], panel, arm) for arm in TIMED[1:]}
    result = dict(seed=seed)
    for phase in ("first", "retry"):
        result[phase] = base.measure(phase, seed, books, panel)
    ordered = base.ordered(panel, seed)
    result["restore"] = {}
    for arm in BOOKS:
        source = arm if arm in TIMED else "held"
        group = result["restore"][arm] = {}
        for name in points(arm):
            actual = replay(arm, name, books[source], paths[source], ordered)
            require(encode(actual) == encode([expected(case, arm, name) for case in ordered]),
                    f"unexpected recovery for {arm} {name}")
            group[name] = summary(ordered, name, actual)
    result["fresh"] = base.measure("fresh", seed, books, panel)
    result["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    pipe.send_bytes(encode(result))


def throughput(panel, elapsed):
    # Includes the two pending fixtures and rejected requests, excludes fixture-only host inserts.
    steps = 2 + len(TIMED) * len(base.PHASES) + sum(len(points(arm)) for arm in BOOKS)
    return round(steps * len(panel) * 1e9 / elapsed, 4)


def run(seed, smoke):
    with TemporaryDirectory() as tmp:
        reader, writer = base.SPAWN.Pipe(duplex=False)
        child = base.SPAWN.Process(target=worker, args=(writer, Path(tmp), seed, smoke))
        start = perf_counter_ns()
        child.start()
        writer.close()
        try:
            require(reader.poll(180), "recovery timeout")
            record = json.loads(reader.recv_bytes())
        finally:
            reader.close()
            base.join(child, 0)
        elapsed = perf_counter_ns() - start
    return dict(record, elapsed_ns=elapsed, steps_per_s=throughput(base.cases(smoke), elapsed))


def validate(record, seed, smoke):
    panel = base.cases(smoke)
    require(set(record) == {"seed", *base.PHASES, "restore", "rss_kib", "elapsed_ns", "steps_per_s"}
            and type(record["seed"]) is int and record["seed"] == seed, "missing phase")
    elapsed = record["elapsed_ns"]
    require(wal.positive(elapsed) and wal.positive(record["rss_kib"])
            and type(record["steps_per_s"]) is float and record["steps_per_s"] == throughput(panel, elapsed),
            "invalid resource measurement")
    samples = []
    for phase in base.PHASES:
        base.validate(record[phase], phase, seed, TIMED, panel)
        samples.extend(record[phase][arm]["samples"] for arm in TIMED)
    require(len(set(map(encode, samples))) == len(samples)
            and all(sum(row[i] for group in samples for row in group) <= elapsed for i in (1, 2)),
            "invalid timings")
    ordered = base.ordered(panel, seed)
    correct = {arm: {name: summary(ordered, name, [expected(case, arm, name) for case in ordered])
                     for name in points(arm)} for arm in BOOKS}
    require(encode(correct) == encode(record["restore"]), "incorrect ownership or restore point")


def sources():
    files = restore.sources()
    paths = (restore.OUT, Path(__file__), Path(__file__).with_name("test_device_order.py"),
             base.ROOT / "s90_lanes/device/ordered.py", base.ROOT / "s90_lanes/device/test_ordered.py")
    for path in paths:
        files[str(path.relative_to(base.ROOT))] = sha256(path.read_bytes()).hexdigest()
    return files


def verify(doc, files, context, smoke):
    seeds = base.SEEDS[:1] if smoke else base.SEEDS
    revision, runs = doc["source_commit"], doc["runs"]
    require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision)
            and type(runs) is list and len(runs) == len(seeds)
            and encode(doc) == encode(dict(SCOPE, source_commit=revision, sources=files,
                                          controls=context, runs=runs)), "source or scope drift")
    timings = set()
    for record, seed in zip(runs, seeds, strict=True):
        validate(record, seed, smoke)
        for phase in base.PHASES:
            for arm in TIMED:
                key = tuple(sorted(tuple(row) for row in record[phase][arm]["samples"]))
                require(key not in timings, "reused observations")
                timings.add(key)
    require(len({r["elapsed_ns"] for r in runs}) == len(runs), "reused duration")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for option in ("smoke", "write", "check"):
        mode.add_argument("--" + option, action="store_true")
    args = parser.parse_args()
    head, files = base.git("rev-parse", "HEAD"), sources()
    if args.write:
        require(not OUT.exists() and not base.git("status", "--short", "--", *files),
                "commit inputs first and preserve existing evidence")
    with TemporaryDirectory() as tmp:
        context = interruptions(Path(tmp))
    if args.check:
        raw = OUT.read_bytes()
        doc = json.loads(raw)
        require(encode(doc) == raw, "noncanonical recording")
    else:
        seeds = base.SEEDS[:1] if args.smoke else base.SEEDS
        doc = dict(SCOPE, source_commit=head, sources=files, controls=context,
                   runs=[run(seed, args.smoke) for seed in seeds])
    verify(doc, files, context, args.smoke)
    if args.check:
        require(not base.git("diff", "--name-only", doc["source_commit"], "--", *files), "input drift")
        validate(run(23, False), 23, False)
    require(files == sources() and head == base.git("rev-parse", "HEAD"), "late input change")
    if args.write:
        base.publish_json(OUT, encode(doc), create_only=True)
    for record in doc["runs"]:
        first = record["first"]
        print(record["seed"], "claims after host rewind / displaced visible",
              {arm: [sum(group[k]["counts"]["new_claims"] for k in ("host_same", "host_other")),
                     group["displaced"]["counts"]["foreign_visible"]]
               for arm, group in record["restore"].items()},
              "CPU p95/p99 vs held and memory",
              *[round(first["ordered"]["costs"][key] / first[arm]["costs"][key], 4)
                for arm in ("held", "parent") for key in ("cpu_p95_ns", "cpu_p99_ns")])


if __name__ == "__main__":
    main()
