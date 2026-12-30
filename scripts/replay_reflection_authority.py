"""Reopen a private reader with a separately committed writer, or remove one check."""
from pathlib import Path
from tempfile import TemporaryDirectory

from s90_integrated.schema import ContractError
from s90_lanes import reflection_authority as storage
from s90_lanes.reflection import _require
from s90_lanes.reflection_index import IndexedReflection
from s90_lanes.test_reflection_stages import BINDING, PAIRS
from scripts import audit_reflection_authority as independent
from scripts import paired_projection as paired
from scripts import replay_reflection_index as index

MODULE = "scripts.replay_reflection_authority"
OUTPUT = paired.REPORTS / "v3/REFLECTION-AUTHORITY-r75.json"
ARMS = ("parent", "length_clock", "length_content", "authority")
REPEATS = 4
META = dict(mechanism="REFLECTION-LINEAGE", parent="00cc9d6178dd", arms=list(ARMS),
            primary="zero stale admissions and every full current packet equal to R74",
            lengths=list(index.LENGTHS), repeats=REPEATS, host="NOT_RUN",
            scope="synthetic local writer and independent private replica, one stream",
            timing="fresh reader through frozen output, writer announcement timed separately",
            generation_calls=0, external_calls=0)


def files():
    return [*index.files(), "s90_lanes/reflection_authority.py",
            "s90_lanes/test_reflection_authority.py", "scripts/replay_reflection_authority.py",
            "scripts/test_replay_reflection_authority.py", "scripts/audit_reflection_authority.py",
            "reports/s90-final/v3/R75-reflection-plan.md"]


def cases(smoke):
    for size in index.LENGTHS[:1] if smoke else index.LENGTHS:
        for stage in ("memory", "execution") if smoke else PAIRS:
            prefix = f"{stage}:{size}:"
            for mode in index.LOSSES:
                rows, now = index.chain(stage, size, mode)
                yield prefix+"current_"+mode, rows, size, now, rows, now
                if mode in ("withdraw", "revision"):
                    yield prefix+mode, rows, size, now, rows[:-1], now
                if mode == "expiry":
                    yield prefix+mode, rows, size, now, rows, now-1
                if mode == "withdraw":
                    changed = rows.copy()
                    changed[-2] = dict(rows[-2], parents=())
                    yield prefix+"rewrite", rows, size, now, changed, now
                    yield prefix+"pending", rows[:-1], size, now, rows[:-1], now


def samples(smoke):
    counts = {}
    per = 2 if smoke else len(PAIRS)
    for size in index.LENGTHS[:1] if smoke else index.LENGTHS:
        counts[f"{size}:announce"] = per * 9
        for group, n in (("current", 4), ("stale", 5)):
            for arm in ARMS:
                counts[f"{size}:{group}:{arm}"] = per * n * (1 if smoke else REPEATS)
    return counts


def _publish(host, rows, size, now):
    try:
        host.announce(rows, through=size, now_utc=now)
    except ContractError:
        return False
    return True


def _read(arm, path, creation, replica, now):
    try:
        if arm == "parent":
            return IndexedReflection(**BINDING).project(replica, through=len(replica), now_utc=now)
        host = storage.LineageAuthority(path, creation, **BINDING)
        if arm == "authority":
            return host.project(replica, audience=BINDING["audience"], now_utc=now)
        # Same file and local history for both controls. Remove only time or
        # content verification. No concurrent writes in this timing panel.
        rows = storage._snapshot(replica)
        with host._progress() as (_, stamp):
            clock, high, seen, prefix = stamp
        _require(len(rows) == high == seen, "length differs")
        if arm == "length_clock":
            _require(now >= clock, "clock differs")
        packet = host._validate(rows, now)
        if arm == "length_content":
            _require(storage._digest(rows) == prefix, "content differs")
        with host._progress() as (_, current):
            _require(current == stamp, "late change")
        return packet
    except ContractError:
        return None


def check(kind, views):
    paired.require(views.keys() == set(ARMS) and views["parent"] is not None, "missing parent")
    accepts = set(ARMS) if kind.startswith("current_") else {"parent"}
    if kind == "expiry":
        accepts.add("length_content")
    if kind == "rewrite":
        accepts.add("length_clock")
    for name, view in views.items():
        expected = views["parent"] if name in accepts else None
        paired.require(view == expected, f"unexpected decision for {kind} on {name}")


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    panel = list(cases(smoke))
    admitted = dict.fromkeys(ARMS, 0)
    proof = dict(panel_sha256=paired.digest(panel), views={}, admitted_stale=admitted,
                 accepted_current=0)
    with TemporaryDirectory() as tmp:
        for i, case in enumerate(reversed(panel) if reverse else panel):
            key, rows, size, clock, replica, now = case
            kind = key.split(":")[-1]
            group = "current" if kind.startswith("current_") else "stale"
            path = Path(tmp) / f"{i}.db"
            creation = storage.provision(path, **BINDING)
            writer = storage.LineageAuthority(path, creation, **BINDING)
            ok = timer.measure(f"{size}:announce", lambda: _publish(writer, rows, size, clock))
            paired.require(ok == (kind != "pending"), "writer acceptance drift")
            first = None
            for repeat in range(1 if smoke else REPEATS):
                shift = (seed+i+repeat) % len(ARMS)
                views = {}
                for name in ARMS[shift:]+ARMS[:shift]:
                    views[name] = timer.measure(f"{size}:{group}:{name}",
                                                lambda: _read(name, path, creation, replica, now))
                check(kind, views)
                if first is not None:
                    paired.require(views == first, "unstable decisions")
                    continue
                first = views
                paired.require(key not in proof["views"], "duplicate replay")
                proof["views"][key] = {a: None if v is None else paired.digest(v)
                                       for a, v in views.items()}
                if group == "current":
                    proof["accepted_current"] += 1
                else:
                    for name, view in views.items():
                        admitted[name] += int(view is not None)
    if not smoke:
        proof["recovery"] = independent.audit(False)
    return proof, timer.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, samples)
