"""Development controls only. No production activity, model, or long-term storage."""
from hashlib import sha256
import json
import math
from pathlib import Path
import resource
from time import process_time_ns
from zoneinfo import ZoneInfo

from s90_lanes.integration import shadow
from .api import _select, build_living_shadow
from .test_api import example, observed, phase, turn


def controls():
    event = observed()
    earlier = observed(id="older", at_utc=3200, mood="有些挂念。", impact=-.5)
    revised = observed(2, mood="终于安定下来了。", impact=-.25)
    # name, journal, UTC, zone, budget, exact expected (version, valence)
    yield "absent", [], 5400, "UTC", 256, None
    yield "partial", [phase("planned", 1), phase("started", 2), phase("paused", 3)], 5400, "UTC", 256, None
    yield "fresh", [event], 3600, "UTC", 256, (1, .75)
    yield "half-life", [event], 5400, "UTC", 256, (1, .375)
    yield "burst", [event] * 256, 5400, "UTC", 256, (1, .375)
    yield "withdrawn", [earlier, event, phase("withdrawn", 2), event], 5400, "UTC", 256, None
    yield "edited", [event, revised, event], 5400, "UTC", 256, (2, -.125)
    yield "delayed", [event, earlier], 5400, "UTC", 256, (1, .375)
    yield "tie", [event, observed(id="other")], 5400, "UTC", 256, None
    yield "private", [earlier, observed(allow_context=False)], 5400, "UTC", 256, None
    yield "expired", [event], 7200, "UTC", 256, None
    yield "midnight", [observed(at_utc=57599)], 57601, "Asia/Shanghai", 256, None
    yield "budget", [event], 5400, "UTC", 22, None
    yield "exact-fit", [event], 5400, "UTC", 23, (1, .375)
    yield "duplicate", [observed(mood="我买了咖啡。")], 5400, "UTC", 256, None
    yield "transition", [phase("started", 1), revised], 5400, "UTC", 256, (2, -.125)


def _project(pair):
    if pair is None:
        return None
    source = pair["source"]
    return source["id"], source["version"], pair["valence"]


def _summary(details, name):
    positives = [d for d in details if d["expected"] is not None]
    counts = dict(
        exact=sum(d[name] == d["expected"] for d in details),
        exact_positive=sum(d[name] == d["expected"] for d in positives),
        positives=len(positives),
        false_inclusion=sum(d["expected"] is None and d[name] is not None for d in details))
    if name in details[0]["cpu_ms"]:
        times = sorted(d["cpu_ms"][name] for d in details)
        counts["cpu_ms"] = {str(q): times[math.ceil(q / 100 * len(times)) - 1] for q in (50, 95, 99)}
        counts["per_cpu_second"] = round(1000 * len(times) / sum(times), 3)
    return counts


def run():
    arms = ("ordinary", "living")
    cases = []
    start = process_time_ns()
    shadow.build_shadow(example(), scope="thread", self_speaker="user", mode="candidate")
    first_ms = (process_time_ns() - start) / 1e6
    for length in (2, 20, 50):
        rows = [turn(f"fill-{i}", "嗯。", allow_context=True) for i in range(length - 2)] + example()
        for i, (label, journal, utc, zone, budget, goal) in enumerate(controls()):
            opts = dict(scope="thread", self_speaker="user", budget_utf16=budget, mode="candidate")
            panes, cpu = {}, {}
            for arm in (arms if i % 2 == 0 else arms[::-1]):
                start = process_time_ns()
                if arm == "ordinary":
                    pane = shadow.build_shadow(rows, **opts)
                else:
                    pane = build_living_shadow(rows, activities=journal, agent="voice",
                                               now_utc=utc, zone=zone, **opts)
                cpu[arm] = (process_time_ns() - start) / 1e6
                panes[arm] = pane
            raw, new = (panes[a] for a in arms)
            if (not all(p["healthy"] and p["authorized"] and p["pas"]["current"]["text"] == rows[-1]["text"]
                        for p in panes.values()) or raw["pas"]["context"] != new["pas"]["context"]
                    or raw["consumer_views"] != new["consumer_views"] or raw["association"] != new["association"]
                    or new["pas"]["used_utf16"] > budget):
                raise RuntimeError("shadow comparison failed")
            pair = new["pas"]["living"]
            # Isolate delivery order and omission of time decay on the same
            # decoded messages. Neither local projection is returned to PAS.
            delivered = _select(journal[-1] if journal else None, raw["pas"], utc, ZoneInfo(zone))
            constant = None
            if pair:
                source = pair["source"]
                by_version = {(r["id"], r["version"]): r for r in journal}
                origin = by_version[source["id"], source["version"]]
                if any(pair[k] != origin[k] for k in ("life", "mood")):
                    raise RuntimeError("mixed versions")
                constant = _project(dict(pair, valence=origin["impact"]))
            case = dict(length=length, label=label, expected=("a", *goal) if goal else None, cpu_ms=cpu,
                        delivered=_project(delivered), constant=constant,
                        ordinary=_project(raw["pas"].get("living")), living=_project(pair))
            cases.append(case)

    folder = Path(__file__).resolve().parent
    hashes = {name: sha256((folder/name).read_bytes()).hexdigest()
              for name in ("api.py", "test_api.py", "benchmark.py")}
    return dict(controls=len(cases), decodes=len(cases)*2 + 1, warmup_ms=first_ms, generation_calls=0,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, hashes=hashes,
                projections={a: _summary(cases, a) for a in ("delivered", "constant")},
                by_length={n: {a: _summary([d for d in cases if d["length"] == n], a) for a in arms}
                           for n in (2, 20, 50)}, cases=cases)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
