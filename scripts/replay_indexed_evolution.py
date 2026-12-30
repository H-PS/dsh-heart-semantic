"""Reproduce R54 support and approval traces and time initial vs repeated reads."""
from itertools import product
from unittest.mock import patch

from s90_lanes import feedback
from s90_lanes.evolution_feedback import FeedbackEvolution
from s90_lanes.indexed_evolution import IndexedFeedbackEvolution
from scripts import replay_evolution_feedback as parent
from scripts.paired_projection import REPORTS, SEEDS, Timings, digest, encode, main, require

OUTPUT = REPORTS/"v3/EVOLUTION-FEEDBACK-r55.json"
META = dict(schema="s90.evolution.index.v1", parent="7e3ad70", candidate="f7c22f1",
            host="NOT_RUN", external_calls=0, generation_calls=0,
            scope="synthetic private feedback, fresh session then repeated read",
            primary="252:first CPU p95 at most 60% of parent in every process")
ARMS = {"parent": FeedbackEvolution, "index": IndexedFeedbackEvolution}
LENGTHS = (14, 28, 84, 252)


def files():
    return [*parent.inputs(), "s90_lanes/indexed_evolution.py", "s90_lanes/test_indexed_evolution.py",
            "s90_lanes/test_feedback_receipts.py", "scripts/replay_indexed_evolution.py",
            "scripts/test_replay_indexed_evolution.py"]


def counts(smoke):
    return {f"{size}:{stage}:{arm}": 1 if smoke else 24
            for size, stage, arm in product(LENGTHS, ("first", "repeat"), ARMS)}


def history(size, offset):
    rows = []
    for i in range(size//7):
        rows.extend(parent.batch(len(rows)+1, i*parent.DAY//2 + offset, ("home", "work")[i%2]))
    return rows, (size//14+1)*parent.DAY+100


def session(cls):
    return cls(**parent.SCOPE, reviewer=parent.REVIEWER, initial_traits=parent.BASE["initial_traits"])


def compare(operation, reverse):
    results = []
    for cls in reversed(ARMS.values()) if reverse else ARMS.values():
        trace = []

        class Observed(cls):
            def _sync(self, groups, blocked, now_utc):
                trace.append((groups, sorted(blocked), now_utc))
                return super()._sync(groups, blocked, now_utc)

        value = operation(Observed)
        results.append((value, len(trace), digest(trace)))
    require(encode(results[0]) == encode(results[1]), "intermediate or final drift")
    return results[0]


def approvals(reverse):
    outcomes = []
    for axis, action in product(parent.AXES, parent.TAILS):
        modes = []
        for stepped in (False, True):
            def decision(cls):
                with patch.object(parent, "FeedbackEvolution", cls):
                    return parent.decision(axis, action, stepped)
            value, n, sha = compare(decision, reverse)
            modes.append(dict(outcome=value, transitions=n, trace_sha256=sha))
        require(modes[0]["outcome"] == modes[1]["outcome"], "approval drift")
        outcomes.append(modes)
    return outcomes


def validation_counts(rows, now):
    validate = feedback._validate
    result = {}
    for name, cls in ARMS.items():
        n = 0

        def count(*args):
            nonlocal n
            n += 1
            return validate(*args)

        with patch.object(feedback, "_validate", count):
            parent.project(session(cls), rows, now)
        result[name] = n
    require(result["index"] == len(rows) < result["parent"], "validation budget")
    return result


def measure(seed, smoke, reverse):
    controls, lengths = [], []
    for case, rows, expected in parent.controls(smoke):
        def nomination(cls):
            return parent.project(session(cls), rows)
        packet, n, sha = compare(nomination, reverse)
        require(len(packet["pending"]) == expected and packet["current"]["revision"] == 1,
                "nomination drift")
        controls.append(dict(case=case, input_sha256=digest(rows), pending=len(packet["pending"]),
                             output_sha256=digest(packet), transitions=n, trace_sha256=sha))
    timings = Timings()
    for size in LENGTHS:
        samples = []
        for i in range(1 if smoke else 24):
            rows, now = history(size, i)
            original = digest(rows)
            packets = []
            order = tuple(ARMS)
            if (i + SEEDS.index(seed) + reverse) % 2:
                order = order[::-1]
            for name in order:
                # Both measurements cover project only, with an empty or populated ledger.
                book = session(ARMS[name])
                for stage in ("first", "repeat"):
                    packet = timings.measure(f"{size}:{stage}:{name}", lambda: parent.project(book, rows, now))
                    packets.append(packet)
            require(digest(rows) == original and all(p == packets[0] for p in packets), "read drift")
            observed, n, sha = compare(lambda cls: parent.project(session(cls), rows, now), reverse)
            require(encode(packets[0]) == encode(observed) and n == 3*(size//7)+1, "trace length drift")
            samples.append(dict(input_sha256=original, output_sha256=digest(observed), trace_sha256=sha))
        require(len(set(r["input_sha256"] for r in samples)) == len(samples), "reused input")
        lengths.append(dict(size=size, samples=samples, transitions=n, validations=validation_counts(*history(size, 0))))
    return dict(controls=controls, decisions=approvals(reverse), lengths=lengths), timings.report()


if __name__ == "__main__":
    main("scripts.replay_indexed_evolution", META, OUTPUT, files, measure, counts)
