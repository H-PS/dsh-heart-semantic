"""Paired recovery audit. Only the observation stage imports the runtime."""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from platform import python_version
import resource
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts import audit_clause75 as old
from scripts import recount_restore77 as independent
from scripts.audit_modal66 import ROOT, digest, key, latency, length, save
from scripts.audit_personal70 import DIR, check, projection
from scripts.audit_transfer71 import validate

PINS = {"controls.json": "008098b0eed7833bb530cbdda7b1ee8fe621b813f6ebb79d99672c02221897b4",
        "protocol.md": "5ad6688ff6e6cfb5fcd2ce4ae0e5eef5e833276a6f969f605a5dd0a5324990a1"}
ARCHIVE = DIR / "RESTORE77-results.json"
OPTIONS = dict(scope="restore77", self_speaker="user", budget_utf16=128, modal_policy="clausal")
PATHS = ("live", "cold", "restored")
FIELDS = ("visible", "invisible", "selected", "unrecognized", "eligible", "ineligible",
          "covered", "unknown", "vetoed", *old.VIEWS)
PROBES = {"digest", "damaged", "scope", "subject", "policy", "changed", "owner", "hole", "version"}


def cases():
    blobs = {k: (DIR / ("RESTORE77-" + k)).read_bytes() for k in PINS}
    check({k: sha256(v).hexdigest() for k, v in blobs.items()} == PINS, "controls changed")
    result = {}
    for pair in json.loads(blobs["controls.json"]):
        for label in old.LABELS:
            rows = pair[label]
            name = pair["name"] + "/" + label
            row, = [r for r in rows if list(key(r)) == pair["target"]]
            check(name not in result and row["text"].count(pair["word"]) == 1, "ambiguous target")
            result[name] = dict(rows=rows, target=pair["target"], word=pair["word"], label=label)
    return result


def manifest():
    files = old.manifest()
    for name in independent.SCORERS:
        files[name] = sha256((ROOT / name).read_bytes()).hexdigest()
    return files


def mutations(rows, payload, pin):
    """Pin the truncated bytes separately so the damage probe is not a second digest mismatch."""
    args = dict(OPTIONS, checkpoint=payload, expected_sha256=pin)
    yield "digest", rows, dict(args, expected_sha256=("1" if pin[0] == "0" else "0") + pin[1:])
    damaged = payload[:-1]
    yield "damaged", rows, dict(args, checkpoint=damaged, expected_sha256=sha256(damaged).hexdigest())
    yield "scope", rows, dict(args, scope="another")
    yield "subject", rows, dict(args, self_speaker="peer")
    yield "policy", rows, dict(args, modal_policy="qualified")
    yield "changed", [dict(rows[0], text=rows[0]["text"] + "。"), *rows[1:]], args
    yield "owner", [dict(rows[0], speaker="peer"), *rows[1:]], args
    index = max(range(len(rows)), key=lambda pos: rows[pos]["version"])
    mid, version = key(rows[index])
    check(version >= 2, "no revision to probe")
    yield "hole", [row for row in rows if key(row) != (mid, 1)], args
    changed = deepcopy(rows)
    changed[index]["version"] += 1
    for row in changed:
        if row.get("reply_to") == [mid, version]:
            row["reply_to"] = [mid, version + 1]
    yield "version", changed, args


def observation(prefix, result):
    if result is None:
        return None
    with patch.dict(old.KW, scope=OPTIONS["scope"]):
        view = old.observe(prefix, result, OPTIONS["modal_policy"])
    core = result["consumer_views"]["core"]
    view["sources"] = result["sources"]
    view["current"] = digest(result["pas"]["current"])
    view["arguments"] = [[[arg["role"], arg["span"]] for arg in event["arguments"]]
                         for event in core["events"]]
    view["evidence"] = [dict(source=event["source"], dependencies=event["dependencies"],
                             arguments=[[arg["role"], arg["span"], arg["source"]] for arg in event["arguments"]])
                        for event in core["personal_evidence"]]
    view["contexts"] = {}
    for name, arm in (("pas", result["pas"]), *result["arms"].items()):
        links = result["association"] if name == "pas" else arm["association"]
        view["contexts"][name] = dict(texts=[digest(entry["text"]) for entry in arm["context"]],
                                      sources=arm["sources"] if name != "pas" else None,
                                      used=arm["used_utf16"], links=links)
    # Consumer views forbid the mutations used internally by deepcopy.
    return json.loads(json.dumps(view, ensure_ascii=False, allow_nan=False))


def measure_case(rows, offset):
    from s90_integrated.schema import ContractError
    from s90_lanes.integration import shadow, views56

    calls = 0
    analyze = shadow.analyze_dialogue

    def traced(*a, **kw):
        nonlocal calls
        calls += 1
        return analyze(*a, **kw)

    def timed(fn, *a, **kw):
        start, wall, before = process_time_ns(), perf_counter_ns(), calls
        result = fn(*a, **kw)
        return result, [process_time_ns()-start, perf_counter_ns()-wall, calls-before]

    def observe(fn, prefix, **kw):
        inputs = deepcopy(prefix)
        result, cost = timed(fn, inputs, compare=True, **kw)
        check(digest(inputs) == digest(prefix), "changed delivery")
        return dict(cost=cost, view=observation(prefix, result), full=digest(result))

    output = {}
    with patch.object(shadow, "analyze_dialogue", traced):
        for path in PATHS[offset:] + PATHS[:offset]:
            if path == "cold":
                output[path] = [observe(views56.build_journal, rows, **OPTIONS)]
                continue
            session = views56.ReportSession(**OPTIONS)
            steps = output[path] = []
            for i in range(1, len(rows)+1):
                prefix = rows[:i]
                step = observe(session.begin, prefix)
                steps.append(step)
                if path == "restored":
                    payload, checkpoint = timed(session.checkpoint)
                    check(type(payload) is bytes and payload, "missing checkpoint")
                    pin = sha256(payload).hexdigest()
                    inputs = deepcopy(prefix)
                    session, restore = timed(views56.ReportSession.restore, inputs, checkpoint=payload,
                                             expected_sha256=pin, **OPTIONS)
                    check(digest(inputs) == digest(prefix), "changed recovery prefix")
                    step.update(checkpoint=checkpoint, restore=restore, size=len(payload))
            if path == "restored":
                output["replay"] = observe(session.begin, rows)
                failures = output["rejections"] = {}
                for name, values, kwargs in mutations(rows, payload, pin):
                    inputs = deepcopy(values)
                    before = calls
                    try:
                        views56.ReportSession.restore(inputs, **kwargs)
                    except ContractError:
                        status = "rejected"
                    except Exception as exc:
                        status = "exception:" + type(exc).__name__
                    else:
                        status = "accepted"
                    failures[name] = dict(status=status, calls=calls-before, changed=digest(inputs) != digest(values))
    return output


def target(case, step):
    """Count admissions, not semantic successes. A missing target has no rejection credit."""
    window = projection(case["rows"])
    locations = [pos for pos, row in enumerate(window) if row and list(key(row)) == case["target"]]
    if not locations:
        return dict(dict.fromkeys(FIELDS, False), invisible=True)
    position, = locations
    text, word, view = window[position]["text"], case["word"], step["view"]
    check(text.count(word) == 1, "ambiguous predicate")
    start = length(text[:text.index(word)])
    predicate = [position, start, start + length(word)]
    matches = [(eligible, reasons) for span, eligible, reasons in view["decisions"] if span == predicate]
    reasons = [edge["reason"] for edge in view["links"] if edge["content"][0] == position
               and edge["content"][1] <= start and edge["content"][2] >= predicate[2]]
    return dict(visible=True, invisible=False, selected=bool(matches), unrecognized=not matches,
                eligible=any(flag for flag, _ in matches), ineligible=any(not flag for flag, _ in matches),
                covered=bool(reasons), unknown=any(reason.endswith("unknown") for reason in reasons),
                vetoed=any(why for _, why in matches), life=predicate in view["life"],
                personal_evidence=predicate in view["personal_evidence"],
                **{arm: position in turns for arm, turns in view["materials"].items()})


def same(a, b):
    return a["full"] == b["full"] and digest(a["view"]) == digest(b["view"])


def recount(runs):
    controls = cases()
    check(runs.keys() == controls.keys(), "missing trajectory")
    costs, sizes = defaultdict(list), []
    diff, failures, scores = {}, {}, {}
    checks = 0
    for name, case in controls.items():
        rows, run = case["rows"], runs[name]
        check(set(run) == {*PATHS, "replay", "rejections"}, "missing path")
        for path in (*PATHS, "replay"):
            steps = [run[path]] if path == "replay" else run[path]
            lengths = [len(rows)] if path in ("cold", "replay") else range(1, len(rows)+1)
            for step, n in zip(steps, lengths, strict=True):
                check(independent.is_hash(step["full"]), "bad view digest")
                if rows[n-1].get("withdrawn"):
                    check(step["view"] is None and step["cost"][2] == 0, "withdrawal leaked")
                elif path == "replay" and step["cost"][2] == 0:
                    independent.inspect_step(rows[:n], step, replay=True)
                else:
                    validate(rows[:n], step)
                costs[path].append(step["cost"])
                if step["view"] is None:
                    check(step["full"] == digest(None), "unexpected control view")
                else:
                    check(step["full"] != digest(None), "missing output")
                if path == "restored":
                    for kind in ("checkpoint", "restore"):
                        check(step[kind][2] == 0, "checkpoint decoded")
                        costs[kind].append(step[kind])
                    costs["cycle"].append([step["cost"][j] + step["checkpoint"][j] + step["restore"][j]
                                           for j in range(3)])
                    sizes.append(step["size"])
        delta = [i for i, (a, b) in enumerate(zip(run["live"], run["restored"], strict=True), 1)
                 if not same(a, b)]
        if not same(run["live"][-1], run["replay"]):
            delta.append("replay")
        if delta:
            diff[name] = delta
        check(set(run["rejections"]) == PROBES, "missing malformed cases")
        checks += len(PROBES)
        bad = {key: value for key, value in run["rejections"].items()
               if value != dict(status="rejected", calls=0, changed=False)}
        if bad:
            failures[name] = bad
        scores[name] = {path: target(case, run[path][-1]) for path in PATHS}
    counts = {}
    for label in old.LABELS:
        group = {n for n, c in controls.items() if c["label"] == label}
        counts[label] = {path: {field: sorted(n for n in group if scores[n][path][field])
                                for field in FIELDS} for path in PATHS}
    for name, values in costs.items():
        check(all(len(v) == 3 and all(type(d) is int for d in v) and min(v[:2]) > 0 for v in values),
              "invalid measurement " + name)
    check(all(type(x) is int and x > 0 for x in sizes), "invalid checkpoint size")
    return dict(counts=counts, differences=diff, malformed=checks, failures=failures,
                bytes=[min(sizes), max(sizes)], timing={k: latency(v) for k, v in costs.items()})


def measure():
    files = manifest()
    data = cases()
    measure_case([dict(id="warm", scope="restore77", speaker="user", version=v,
                       text="我读了第%d页。"%v, allow_context=True) for v in (1, 2)], 0)
    runs = {k: measure_case(c["rows"], i % 3) for i, (k, c) in enumerate(data.items())}
    check(files == manifest() and data == cases(), "changed inputs")
    header = dict(inputs=files, pins=PINS, python=python_version(), generated=0,
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, digest=digest(runs))
    return dict(header, header_digest=digest(header), runs=runs, result=recount(runs))


def verify(record):
    independent.verify(record)
    check(digest(record["result"]) == digest(recount(record["runs"])), "recount failed")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    if parser.parse_args().action == "measure":
        check(not ARCHIVE.exists(), "preserve previous run")
        save(ARCHIVE, measure())
    record = json.loads(ARCHIVE.read_bytes())
    verify(record)
    print(sha256(ARCHIVE.read_bytes()).hexdigest(), record["peak_kib"])
    print({k: v for k, v in record["result"].items() if k != "counts"})
    for label, paths in record["result"]["counts"].items():
        for path, data in paths.items():
            print(label, path, {k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    main()
