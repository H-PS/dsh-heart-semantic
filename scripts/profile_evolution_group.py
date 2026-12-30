"""Exclusive process CPU by review phase, outside the formal paired timer."""
from collections import Counter
from contextlib import ExitStack
from time import process_time_ns
from unittest.mock import patch
from statistics import median
from scripts import replay_evolution_group as study
from scripts.paired_projection import require


def sample(size, side):
    names = tuple(f"reader-{i:02}" for i in range(size))
    reader = names[side]
    rows = study.journal(names)
    newer = study.revoked(rows, reader)
    with study.setup("group", names, reader) as (book, _), ExitStack() as stack:
        times, counts = Counter(), Counter()

        def timed(name, operation):
            def record(*args, **kwargs):
                start = process_time_ns()
                result = operation(*args, **kwargs)
                times[name] += process_time_ns() - start
                counts[name] += 1
                return result
            return record

        for obj, attr in [(book, "_observe"), (book, "_validate"), (book._book, "project")]:
            stack.enter_context(patch.object(obj, attr, timed(attr, getattr(obj, attr))))
        start = process_time_ns()
        states = study.trajectory("group", book, reader, rows, newer)
        total = process_time_ns() - start
        require([v["current"]["revision"] for v in states] == [1, 1, 2, 3], "unexpected control")
        require(counts == {"_observe": 4, "_validate": 4, "project": 4}, "incomplete profile")
        times["other"] = total-sum(times.values())
        require(times["other"] >= 0, "overlapping phase")
        return dict(times, total=total)


if __name__ == "__main__":
    for size in (2, 4, 16):
        trials = [sample(size, side) for _ in range(5) for side in (0, -1)]
        print(size, {k: round(median(t[k]*100/t["total"] for t in trials), 2)
                     for k in trials[0] if k != "total"})
