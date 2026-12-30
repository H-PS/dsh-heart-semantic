"""Match immutable R73 views before comparing CPU on short and extended histories."""
from s90_lanes.reflection_index import IndexedReflection
from s90_lanes.reflection_lineage import LineageReflection
from s90_lanes.reflection_stages import StageReflection
from s90_lanes.test_reflection_lineage import direct, event
from s90_lanes.test_reflection_stages import BINDING, PAIRS
from scripts import audit_reflection_index as independent
from scripts import paired_projection as paired
from scripts import replay_reflection_lineage as reference

MODULE = "scripts.replay_reflection_index"
OUTPUT = paired.REPORTS / "v3/REFLECTION-INDEX-r74.json"
ENTRIES = dict(parent=StageReflection, previous=LineageReflection, indexed=IndexedReflection)
LENGTHS = (7, 52, 256)
REPEATS = 12
LOSSES = ("retain", "withdraw", "expiry", "revision")
META = dict(mechanism="REFLECTION-LINEAGE", parent="f087145", previous="fc086cd",
            primary="identical complete R73 views and lower lineage CPU p95 in every process",
            scope="synthetic single-stream host-attested observations with explicit derivations",
            timing="fresh session through frozen output, excluding input preparation",
            repeats=REPEATS, lengths=list(LENGTHS), modes=list(LOSSES), arms=list(ENTRIES),
            host="NOT_RUN", generation_calls=0, external_calls=0)


def files():
    return [*reference.files(), "s90_lanes/reflection_index.py",
            "s90_lanes/test_reflection_index.py", "scripts/replay_reflection_index.py",
            "scripts/test_replay_reflection_index.py", "scripts/audit_reflection_index.py",
            "scripts/audit_reflection_lineage.py"]


def chain(stage, size, mode):
    paired.require(size in LENGTHS and mode in LOSSES, "unknown history")
    rows = direct(stage)
    origin = len(rows) + 1
    now = size + 30
    tail = size - int(mode in ("withdraw", "revision"))
    rows.append(dict(rows[0], root="origin", subject="upstream", seq=origin, at_utc=20+origin))
    if mode == "expiry":
        rows[-1]["expires_utc"] = now
    for n in range(origin + 1, tail):
        rows.append(dict(rows[0], root=f"relay-{n}", subject="relay", seq=n, at_utc=20+n,
                         parents=(n-1,)))
    equal = 9 if stage == "timing" else "expected"
    rows.append(dict(rows[1], value=equal, seq=tail, at_utc=20+tail,
                     root="reissue", parents=(tail-1,)))
    if mode == "withdraw":
        rows.append(event(size, mode, source=origin))
    if mode == "revision":
        rows.append(event(size, "revise", subject="upstream", version=2))
    paired.require(len(rows) == size, "wrong history length")
    return rows, now


def cases(smoke):
    for series, stage, kind, rows in reference.cases(smoke):
        yield series, stage, kind, rows, 40
    for size in LENGTHS[:1] if smoke else LENGTHS:
        for stage in ("memory", "execution") if smoke else PAIRS:
            for mode in LOSSES:
                yield f"chain{size}", stage, mode, *chain(stage, size, mode)


def samples(smoke):
    counts = reference.samples(smoke)
    groups = {s: counts[s+":parent"] for s in ("controls", "lineage")}
    groups.update({f"chain{size}": (2 if smoke else len(PAIRS))*len(LOSSES)
                   for size in (LENGTHS[:1] if smoke else LENGTHS)})
    return {s+":"+a: n*(1 if smoke else REPEATS) for s, n in groups.items() for a in ENTRIES}


def check(series, stage, kind, views):
    paired.require(views["indexed"] == views["previous"], "changed R73 comparison")
    if series == "controls":
        paired.require(views["parent"] == views["previous"], "changed control")
        return
    def target(packet):
        result, = (c for c in packet["comparisons"] if c["subject"] == "event")
        return result

    parent = target(views["parent"])
    result = target(views["indexed"])
    if kind in ("report", "agreement", "chain", "guard"):
        expected = "ambiguous"
        old = "match" if kind == "agreement" else "mismatch"
    elif kind == "alternative":
        old = expected = "mismatch"
    else:
        old = "disputed"
        expected = "disputed" if kind == "retain" else "mismatch"
    paired.require((parent["status"], result["status"]) == (old, expected), "stage outcome")
    sources = list(range(1, len(PAIRS[stage])+1)) if expected == "mismatch" else []
    if kind == "alternative":
        sources[1] = views["indexed"]["through"]
    paired.require(result["sources"] == sources, "wrong witnesses")
    if kind in ("withdraw", "expiry", "revision", "merge"):
        paired.require(result["observations"] == sources, "stale observation")
        if series.startswith("chain"):
            paired.require(len(views["indexed"]["comparisons"]) == 1, "stale upstream case")


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    panel = list(cases(smoke))
    original = [case[:4] for case in panel if case[0] in ("controls", "lineage")]
    proof = dict(r73_sha256=paired.digest(original), panel_sha256=paired.digest(panel), views={})
    arms = tuple(ENTRIES)
    for i, (series, stage, kind, records, now) in enumerate(reversed(panel) if reverse else panel):
        plain = [{k: v for k, v in r.items() if k != "parents"} for r in records]
        key = f"{series}:{stage}:{kind}"
        paired.require(key not in proof["views"], "duplicate case")
        first = None
        for repeat in range(1 if smoke else REPEATS):
            turn = (i + seed + repeat) % len(arms)
            views = {}
            for name in arms[turn:] + arms[:turn]:
                entry = ENTRIES[name]
                rows = plain if name == "parent" else records
                def run():
                    return entry(**BINDING).project(rows, through=len(rows), now_utc=now)
                views[name] = timer.measure(series+":"+name, run)
            if first is None:
                check(series, stage, kind, views)
                first = views
                proof["views"][key] = {a: paired.digest(v) for a, v in views.items()}
            else:
                paired.require(first == views, "unstable repeat")
    costs = timer.report()
    if not smoke:
        result = independent.audit()
        proof["audit"] = dict(graph=sum(n for _, n in result["graph"]),
                              rejected=sum(n for (_, reject), n in result["changes"] if reject),
                              allowed=sum(n for (_, reject), n in result["changes"] if not reject),
                              dense=len(result["dense"]), sha256=paired.digest(result))
    return proof, costs


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, samples)
