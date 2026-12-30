"""Matched public controls for repeated local PAS selection, never real delivery."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import resource
from time import process_time_ns
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import shadow
from . import build_living_shadow
from .test_api import observed, phase, turn
from .test_session import session


def trace(length):
    """A repeat, a same-content review, a genuine review and an attempted rollback."""
    rows = []
    receipts = [observed()]
    for i in range(length):
        rows.append(turn(f"msg{i}", "嗯。", allow_context=True))
        expected = None
        if i == 0:
            expected = ("a", 1)
        elif i == 2:
            receipts.append(observed(2, mood="🍂有点怀念以前！"))
        elif i == 3:
            receipts.append(observed(3, mood="终于安定下来了。", impact=.5))
            expected = ("a", 3)
        elif i == 4:
            receipts.append(phase("withdrawn", 4, at=5404))
        elif i == 5:
            yield "rollback", rows.copy(), receipts[:-1], 5405, None
        elif i == 6:
            receipts.append(observed(id="b", at_utc=5406))
        elif i == 7:
            receipts.append(observed(id="c", at_utc=5407, mood="收拾完，心里清爽多了。"))
            expected = ("c", 1)
        elif i == 8:
            receipts.append(observed(id="d", at_utc=5408, allow_context=False))
        elif i == 9:
            receipts.append(observed(id="e", at_utc=5409, life="傍晚的散步走了半小时。", mood="风让我平静下来。"))
            expected = ("e", 1)
        yield "turn", rows.copy(), receipts.copy(), 5400 + i, expected
        yield "repeated", rows.copy(), receipts.copy(), 5400 + i, None


def summarize(times):
    values = sorted(times)
    return dict(samples=len(times), per_cpu_second=round(1000 * len(times) / sum(times), 3),
                cpu_ms={str(q): values[math.ceil(q * len(times) / 100) - 1] for q in (50, 95, 99)})


def trial(length):
    live = session()
    decodes = 0
    actual = shadow.analyze_dialogue

    def count(*args, **kwargs):
        nonlocal decodes
        decodes += 1
        return actual(*args, **kwargs)

    counts = {name: Counter() for name in ("stateless", "by_version", "live")}
    timings = {name: {} for name in ("stateless", "live")}
    projected = set()
    inputs = sha256()
    for i, (action, rows, receipts, utc, target) in enumerate(trace(length)):
        inputs.update(json.dumps([action, rows, receipts, utc, target], sort_keys=True).encode())
        # Alternate first measured arm to avoid consistently favoring one.
        for name in (("stateless", "live") if i % 2 else ("live", "stateless")):
            denied = False
            before = decodes
            with patch.object(shadow, "analyze_dialogue", new=count):
                start = process_time_ns()
                try:
                    if name == "stateless":
                        out = build_living_shadow(rows, activities=receipts, scope="thread", self_speaker="user",
                                                  zone="UTC", agent="voice", now_utc=utc, mode="candidate")
                    else:
                        out = live.begin(rows, activities=receipts, now_utc=utc)
                except ContractError as error:
                    if action != "rollback" or name != "live" or "Life journal prefix" not in str(error):
                        raise
                    out, denied = None, True
                elapsed = (process_time_ns() - start) / 1e6
            timings[name].setdefault(action, []).append(elapsed)
            counts[name].update(decodes=decodes - before, denied=int(denied))
            if out and (not out["authorized"] or not out["healthy"] or
                        out["pas"]["current"]["text"] != rows[-1]["text"]):
                raise RuntimeError("invalid shadow control")
            pair = out["pas"]["living"] if out else None
            source = pair and (pair["source"]["id"], pair["source"]["version"])
            sources = {name: source}
            if name == "stateless":
                # Projection only. Suppress an exact version on the same parsed outputs.
                sources["by_version"] = None if source in projected else source
                projected.add(source)
            for arm, value in sources.items():
                counts[arm].update(expected=int(target is not None), exact=int(value == target),
                                   positive=int(value == target and target is not None),
                                   extra=int(value is not None and value != target), calls=1,
                                   stale_pair=int(value is not None and action == "rollback"))
            if name == "live" and (source != target or (out is None) != (action != "turn")
                                   or decodes - before != int(action == "turn")):
                raise RuntimeError("live projection regressed")

    return dict(messages=length, inputs=inputs.hexdigest(), arms=counts, measured={
        name: {action: summarize(times) for action, times in actions.items()}
        for name, actions in timings.items()})


def run():
    first = process_time_ns()
    session().begin([turn("warmup", "嗯。")], activities=[], now_utc=5400)
    warmup = (process_time_ns() - first) / 1e6
    cases = [trial(length) for length in (2, 20, 50, 256)]
    here = Path(__file__).parent
    hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(here.glob("*.py"))}
    return dict(warmup_ms=warmup, cases=cases, generation_calls=0, warmup_decodes=1, hashes=hashes,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
