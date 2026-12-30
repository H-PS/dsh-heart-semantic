"""Collect ANCESTOR79 controls after freezing both policies and the offline scorer."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from platform import python_version
import resource
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts import audit_restore77 as old
from scripts import recount_ancestor79 as offline
from scripts.audit_modal66 import ROOT, digest, latency, save
from scripts.audit_personal70 import check
from scripts.audit_transfer71 import validate


def manifest():
    files = old.manifest()
    for name in offline.SCORERS:
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def stable_fields(result):
    if result is None:
        return None
    content = {k: v for k, v in result.items() if k not in ("consumer_version", "arms", "association")}
    content["pas"] = {k: v for k, v in result["pas"].items() if k not in ("context", "used_utf16")}
    return content


def observe(prefix, result, arm, views, catalog):
    # The old observer checks source coordinates, personal vetoes, Life, and the original sentence.
    with patch.dict(old.old.VERSIONS, clausal=offline.VERSIONS[arm]):
        view = old.observation(prefix, result)
    fingerprint = digest(view)
    if fingerprint not in catalog:
        catalog[fingerprint] = len(views)
        views.append(view)
    return dict(full=digest(result), stable=digest(stable_fields(result)), view=catalog[fingerprint],
                version=None if result is None else result["consumer_version"])


def measure_rows(rows, order, views, catalog):
    from s90_integrated.schema import ContractError
    from s90_lanes.integration import shadow, views56

    options = {"default": old.OPTIONS, "verified": dict(old.OPTIONS, ancestor_policy="verified")}
    calls = 0
    analyze = shadow.analyze_dialogue

    def trace(*args, **kwargs):
        nonlocal calls
        calls += 1
        return analyze(*args, **kwargs)

    def timed(fn, *args, **kwargs):
        before, cpu, wall = calls, process_time_ns(), perf_counter_ns()
        result = fn(*args, **kwargs)
        return result, [process_time_ns()-cpu, perf_counter_ns()-wall, calls-before]

    def deliver(session, prefix, arm):
        inputs = deepcopy(prefix)
        out, cost = timed(session.begin, inputs, compare=True)
        check(digest(inputs) == digest(prefix), "changed delivery")
        return dict(observe(prefix, out, arm, views, catalog), cost=cost)

    def recover(prefix, arm, payload, pin, *, switch=False):
        inputs = deepcopy(prefix)

        def restore():
            try:
                session = views56.ReportSession.restore(inputs, checkpoint=payload,
                                                       expected_sha256=pin, **options[arm])
            except ContractError:
                if switch:
                    return "ContractError"
                raise
            return "accepted" if switch else session

        out, cost = timed(restore)
        check(digest(inputs) == digest(prefix), "changed recovery input")
        return out, cost

    run = {"order": list(order)}
    with patch.object(shadow, "analyze_dialogue", trace):
        for arm in order:
            other, = options.keys() - {arm}
            session = views56.ReportSession(**options[arm])
            live = [deliver(session, rows[:n], arm) for n in range(1, len(rows))]
            payload, checkpoint = timed(session.checkpoint)
            check(type(payload) is bytes and payload, "missing checkpoint")
            pin = sha256(payload).hexdigest()
            restored, restore = recover(rows[:-1], arm, payload, pin)
            status, switched = recover(rows[:-1], other, payload, pin, switch=True)
            live.append(deliver(session, rows, arm))
            run[arm] = dict(live=live, checkpoint=checkpoint, pin=pin, size=len(payload),
                            restore=restore, restored=deliver(restored, rows, arm),
                            switched=switched, switch_result=status)
    return run


def crosscheck(record):
    """Cross-check the byte-search recount using a forward journal projection and string offsets."""
    views = record["views"]
    totals = record["result"]
    costs = {}
    for name, case in offline.cases().items():
        side, rows = case["side"], case["rows"]
        for arm in offline.VERSIONS:
            run = record["runs"][name][arm]
            scores = totals["scores"][side][arm]["counts"]
            for i, raw in enumerate(run["live"], 1):
                step = offline.expand(raw, views)
                if not rows[i-1].get("withdrawn"):
                    validate(rows[:i], step)
                costs.setdefault(arm, []).append(raw["cost"])
            expected = {k for k, present in old.target(case, step).items() if present}
            actual = {k for k, hits in scores.items() if name in hits}
            check(actual == expected, "target mismatch")
    for arm, samples in costs.items():
        check(latency(samples) == totals["timing"][arm]["live"], "timing mismatch")


def measure():
    files = manifest()
    cases = offline.cases()
    warm = [dict(id=str(i), speaker="user", version=1, scope=old.OPTIONS["scope"], text=text,
                 allow_context=True) for i, text in enumerate(("我看了图画。", "我又看了图画。"))]
    warm[1]["reply_to"] = ["0", 1]
    measure_rows(warm, offline.order(0), [], {})
    views, catalog = [], {}
    runs = {name: measure_rows(case["rows"], offline.order(i), views, catalog)
            for i, (name, case) in enumerate(cases.items())}
    check(files == manifest() and cases == offline.cases(), "data or code changed during measurement")
    header = dict(pins=offline.PINS, files=files, python=python_version(), generated=0,
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  views=digest(views), runs=digest(runs))
    return dict(header=header, header_digest=digest(header), views=views, runs=runs,
                result=offline.recount(runs, views))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    if parser.parse_args().action == "measure":
        check(not offline.ARCHIVE.exists(), "preserve prior results")
        save(offline.ARCHIVE, measure())
    raw = offline.ARCHIVE.read_bytes()
    record = json.loads(raw)
    offline.verify(record)
    crosscheck(record)
    result = record["result"]
    print(sha256(raw).hexdigest(), record["header"]["peak_kib"])
    for side, data in result["scores"].items():
        for arm in offline.VERSIONS:
            print(side, arm, {k: len(v) for k, v in data[arm]["counts"].items()})
    print(result["failures"], result["bytes"], result["timing"])


if __name__ == "__main__":
    main()
