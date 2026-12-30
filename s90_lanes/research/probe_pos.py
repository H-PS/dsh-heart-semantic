from __future__ import annotations

import json
import resource
import time
from collections import Counter

from .api import EModel
from .core import cp_to_span, load_records, materialize_gold
from .evaluate import latency


def probe():
    records = load_records()
    started = time.perf_counter_ns()
    model = EModel(use_pos=True).fit([])
    list(model._segments(records[0]["turns"][0]["text"]))
    cold = (time.perf_counter_ns() - started) / 1e6
    counts, wall = Counter(), []
    for row in records:
        gold = {tuple(event["predicate"]) for event in materialize_gold(row)}
        counts.update(gold=len(gold))
        for index, turn in enumerate(row["turns"]):
            text = turn["text"]
            start = time.perf_counter_ns()
            segments = list(model._segments(text))
            wall.append((time.perf_counter_ns() - start) / 1e6)
            for begin, end, _, tag in segments:
                match = tuple(cp_to_span(index, text, begin, end)) in gold
                counts.update(boundary_hits=int(match))
                if tag.startswith(("v", "a")):
                    counts.update(pos_hits=int(match), pos_predictions=1)
    return {"tokenizer": model.tokenizer, **counts, "init_and_first_ms": cold,
            "turn_wall_ms": latency(wall), "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
