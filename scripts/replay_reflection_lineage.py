"""Paired private reflection replays for reissued and invalidated observations."""
from contextlib import nullcontext
from unittest.mock import patch

from s90_lanes import reflection_lineage as lineage
from s90_lanes.reflection_stages import StageReflection
from s90_lanes.test_reflection_lineage import direct, event
from s90_lanes.test_reflection_stages import BINDING, PAIRS
from scripts import paired_projection as paired
from scripts import replay_reflection_stages as stages

MODULE = "scripts.replay_reflection_lineage"
OUTPUT = paired.REPORTS / "v3/REFLECTION-LINEAGE-r73.json"
ARMS = ("parent", "witness", "loss", "full")
META = dict(mechanism="REFLECTION-LINEAGE", parent="f087145", host="NOT_RUN",
            primary="unwarranted match or mismatch using a reissued observation",
            secondary="stale conflicts after upstream loss and lost independent alternatives",
            scope="synthetic single-reader normalized observations with authenticated local parents",
            timing="fresh session and complete projection, excludes fixture construction",
            arms=list(ARMS), generation_calls=0, external_calls=0)


def files():
    return [*stages.inputs(), "s90_lanes/reflection_lineage.py",
            "s90_lanes/test_reflection_lineage.py", "scripts/replay_reflection_lineage.py",
            "scripts/test_replay_reflection_lineage.py"]


def _append(rows, template, **fields):
    index = len(rows) + 1
    rows.append(dict(template, seq=index, at_utc=20 + index, **fields))
    return index


def challenge(stage, kind):
    rows = direct(stage)
    equal = 9 if stage == "timing" else "expected"
    if kind in ("report", "agreement", "guard", "alternative"):
        target = rows[-1] if kind == "guard" else rows[1]
        target["parents"] = (1,)
        if kind == "agreement":
            target["value"] = equal
        if kind == "alternative":
            _append(rows, target, root="separate", parents=())
    elif kind == "chain":
        # A copy of a copy still cannot add a second issuer.
        rows[1]["parents"] = (1,)
        _append(rows, rows[1], root="copy", issuer="second", parents=(2,))
    else:
        paired.require(kind in ("expiry", "withdraw", "revision", "merge"), "unknown loss")
        origin = _append(rows, rows[0], root="original", subject="upstream")
        if kind == "expiry":
            rows[-1]["expires_utc"] = 40
        middle = _append(rows, rows[0], root="relay", subject="intermediate",
                         parents=() if kind == "merge" else (origin,))
        parents = (origin, middle) if kind == "merge" else (middle,)
        _append(rows, rows[1], root="derived", value=equal, parents=parents)
        if kind == "revision":
            rows.append(event(len(rows)+1, "revise", subject="upstream", version=2))
        elif kind != "expiry":
            rows.append(event(len(rows)+1, "withdraw", source=origin))
    return rows


def cases(smoke):
    for stage, reason, rows, _ in stages.panel(smoke):
        records = [dict(r, parents=()) if r["action"] == "observe" else r for r in rows]
        yield "controls", stage, reason, records
    for stage, roles in PAIRS.items():
        if smoke and stage not in ("memory", "execution"):
            continue
        for key in ("report", "agreement", "chain", "guard", "alternative",
                    "expiry", "withdraw", "revision", "merge"):
            if key == "guard" and len(roles) < 3:
                continue
            yield "lineage", stage, key, challenge(stage, key)


def projection(arm, rows, timer=None, series="lineage"):
    paired.require(arm in ARMS, "invalid arm")
    source = rows
    entry = lineage.LineageReflection
    if arm == "parent":
        source = [{k: v for k, v in r.items() if k != "parents"} for r in rows]
        entry = StageReflection
    original = lineage._lineage

    def ablate(plain, links, active):
        live, blocked = original(plain, links, active)
        if arm == "witness":
            return active, blocked
        # Derived roots in the challenge are all fresh. Keep any reservations
        # for roots actually shared across different positions.
        positions = {}
        for n in links:
            r = plain[n-1]
            positions.setdefault(r["root"], set()).add(tuple(r[k] for k in lineage._CASE) + (r["role"],))
        return live, {root for root, uses in positions.items() if len(uses) > 1}

    def run():
        return entry(**BINDING).project(source, through=len(source), now_utc=40)

    with (patch.object(lineage, "_lineage", ablate) if arm in ("witness", "loss")
          else nullcontext()):
        return run() if timer is None else timer.measure(f"{series}:{arm}", run)


def samples(smoke):
    counts = {}
    for series, *_ in cases(smoke):
        for arm in ARMS:
            name = f"{series}:{arm}"
            counts[name] = counts.get(name, 0) + 1
    return counts


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    panel = list(cases(smoke))
    proof = dict(input_sha256=paired.digest(panel), controls={}, challenges={})
    for i, (series, stage, kind, records) in enumerate(reversed(panel) if reverse else panel):
        turn = (seed + i) % len(ARMS)
        arms = ARMS[turn:] + ARMS[:turn]
        views = {a: projection(a, records, timer, series) for a in arms}
        key = f"{stage}:{kind}"
        if series == "controls":
            paired.require(all(v == views["parent"] for v in views.values()), "changed control")
            proof["controls"][key] = paired.digest(views["parent"])
            continue
        out = {}
        for arm, packet in views.items():
            target, = [c for c in packet["comparisons"] if c["subject"] == "event"]
            out[arm] = dict(status=target["status"], sources=target["sources"],
                            observations=target["observations"])
        proof["challenges"][key] = out
        row = out["full"]
        if kind in ("report", "chain", "guard", "agreement"):
            paired.require(row["status"] == "ambiguous" and not row["sources"],
                           "unsupported independent finding")
        else:
            expected = list(range(1, len(PAIRS[stage]) + 1))
            if kind == "alternative":
                expected[1] = len(records)
            else:
                paired.require(row["observations"] == expected, "dependent evidence survived")
            paired.require(row["status"] == "mismatch" and row["sources"] == expected,
                           "lost independent sources")
    return proof, timer.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, samples)
