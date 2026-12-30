"""Attribute legitimate R75 reads without altering the timed parent or candidate."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from s90_lanes import reflection_authority as storage
from scripts import paired_projection as paired
from scripts import replay_reflection_authority as base

MODULE = "scripts.profile_reflection_authority"
OUTPUT = paired.REPORTS / "v3/REFLECTION-COST-r77.json"
MARKS = ("start", "enter", "leave", "validate", "encoded_start", "enter", "leave", "done")
PARTS = ("other", "initial", "validation", "encode_verify", "final")
ARMS = ("parent", "authority", "traced")
META = dict(mechanism="REFLECTION-LINEAGE", parent="00cc9d6178dd", candidate="580552de350a",
            timing="full uninstrumented reads, plus disjoint intervals of a separate traced read",
            primary="match R75, compare CPU on current reads by length",
            lengths=list(base.index.LENGTHS), repeats=base.REPEATS, external_calls=0,
            generation_calls=0, host="NOT_RUN", segments=list(PARTS))


def files():
    return [*base.files(), str(base.OUTPUT.relative_to(paired.ROOT)),
            "scripts/profile_reflection_authority.py", "scripts/test_profile_reflection_authority.py",
            "reports/s90-final/v3/R77-reflection-plan.md"]


def samples(smoke):
    return {f"{size}:{name}": 8 if smoke else len(base.PAIRS)*4*base.REPEATS
            for size in (base.index.LENGTHS[:1] if smoke else base.index.LENGTHS)
            for name in (*ARMS[:2], *PARTS)}


def partition(marks):
    """Return nonoverlapping wall and CPU nanoseconds, including the residual."""
    paired.require(tuple(m[0] for m in marks) == MARKS, "trace order drift")
    spans = [(b[1]-a[1], b[2]-a[2]) for a, b in zip(marks, marks[1:])]
    paired.require(all(min(interval) > 0 for interval in spans), "nonmonotonic trace")
    other = tuple(map(sum, zip(spans[0], spans[2], spans[6])))
    return dict(zip(PARTS, (other, spans[1], spans[3], spans[4], spans[5]), strict=True))


class TracedReader(storage.LineageAuthority):
    """Use the unchanged project() method. Both transactions include context exit."""

    def mark(self, name):
        self.marks.append((name, perf_counter_ns(), process_time_ns()))

    @contextmanager
    def _progress(self):
        self.mark("enter")
        with super()._progress() as progress:
            yield progress
        self.mark("leave")

    def _validate(self, rows, now):
        self.mark("validate")
        result = super()._validate(rows, now)
        # The remaining interval before the second transaction covers the
        # whole-row digest, equality check and context manager dispatch.
        self.mark("encoded_start")
        return result


def trace(timer, path, creation, replica, now, size):
    marks = [("start", perf_counter_ns(), process_time_ns())]
    reader = TracedReader(path, creation, **base.BINDING)
    reader.marks = marks
    result = reader.project(replica, audience=base.BINDING["audience"], now_utc=now)
    reader.mark("done")
    for name, (wall, cpu) in partition(marks).items():
        timer.rows[f"{size}:{name}"].append((wall/1e6, cpu/1e6))
    return result


def measure(seed, smoke, reverse):
    saved = json.loads(base.OUTPUT.read_bytes())
    paired.require(saved["source_commit"].startswith(META["candidate"]), "wrong candidate")
    baseline = saved["proof"]["views"]
    panel = list(base.cases(smoke))
    timer = paired.Timings()
    proof = dict(current=0, stale=0, packets={}, panel_sha256=paired.digest(panel))
    if not smoke:
        paired.require(proof["panel_sha256"] == saved["proof"]["panel_sha256"], "input drift")
    with TemporaryDirectory() as tmp:
        for i, (key, rows, size, clock, replica, now) in enumerate(reversed(panel) if reverse else panel):
            kind = key.split(":")[-1]
            current = kind.startswith("current_")
            path = Path(tmp) / f"{i}.db"
            creation = storage.provision(path, **base.BINDING)
            writer = storage.LineageAuthority(path, creation, **base.BINDING)
            ok = base._publish(writer, rows, size, clock)
            paired.require(ok == (kind != "pending"), "publication drift")
            paired.require(key not in proof["packets"] and key in baseline, "case drift")
            proof["current" if current else "stale"] += 1
            expected = baseline[key]
            paired.require((expected["authority"] is not None) == current and expected["parent"]
                           and (not current or expected["authority"] == expected["parent"]), "bad control")
            arms = ARMS if current else ARMS[:2]
            for rep in range(base.REPEATS if current and not smoke else 1):
                shift = (seed+i+rep) % len(arms)
                for name in arms[shift:]+arms[:shift]:
                    if name == "traced":
                        view = trace(timer, path, creation, replica, now, size)
                    elif current:
                        view = timer.measure(f"{size}:{name}",
                                             lambda: base._read(name, path, creation, replica, now))
                    else:
                        view = base._read(name, path, creation, replica, now)
                    value = paired.digest(view) if view is not None else None
                    paired.require(value == expected["authority" if name == "traced" else name],
                                   f"packet drift: {key} / {name}")
                    proof["packets"].setdefault(key, {})[name] = value
    if not smoke:
        paired.require(proof["packets"].keys() == baseline.keys(), "incomplete panel")
    return proof, timer.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, samples)
