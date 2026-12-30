"""Paired consumer measurements and independent offline replay for LINEAGE80."""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from platform import python_version
import resource
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from scripts import audit_restore77 as observer
from scripts import recount_restore77 as offline
from scripts.audit_modal66 import latency, save
from scripts.audit_personal70 import projection
from scripts.audit_transfer71 import validate
from scripts.recount_restore77 import DIR, MATERIAL, ROOT, digest, is_hash, require

PINS = {"controls.json": "4f4ef6ec9c4ccb5bc178a4095bc91818ab6cb8db30b5efc3c642cef16bae268d",
        "protocol.md": "345be2e0d0b1748c64012681a1ee269be1327579227353c1a739c41a8f6a6d1f"}
ARCHIVE = DIR / "LINEAGE80-results.json"
OPTIONS = dict(scope="lineage80", self_speaker="user", budget_utf16=128, modal_policy="clausal")
VERSIONS = {"verified": 11, "guarded": 12}
SCORERS = (*offline.SCORERS, "scripts/audit_lineage80.py", "scripts/test_audit_lineage80.py")
PERSONAL = ("personal_evidence", "life", "self_reports")
EXPOSURES = (*(f"any_{k}" for k in PERSONAL), *MATERIAL)
FIELDS = (*offline.FLAGS, "emotion", "self_reports", *EXPOSURES[:3])


def cases():
    blobs = {k: (DIR / ("LINEAGE80-" + k)).read_bytes() for k in PINS}
    require({k: sha256(b).hexdigest() for k, b in blobs.items()} == PINS, "changed preregistration")
    controls = {}
    for pair in json.loads(blobs["controls.json"]):
        for side, expected in zip("AB", pair["expectation"], strict=True):
            rows = pair[side]
            name = pair["name"] + "/" + side
            index, = [i for i, r in enumerate(rows) if [r["id"], r["version"]] == pair["target"]]
            require(name not in controls and rows[index]["text"].count(pair["word"]) == 1
                    and rows[index]["text"] == pair["A"][index]["text"] and rows[-1] == pair["A"][-1]
                    and all(r["scope"] == OPTIONS["scope"] for r in rows), "ambiguous input")
            controls[name] = dict(rows=rows, word=pair["word"], target=pair["target"], arrived=index+1,
                                  expected=expected, kind=pair["kind"], mood=pair["emotion"])
    require(len(controls) == 48 and sum(len(c["rows"]) for c in controls.values()) == 304, "incomplete controls")
    return controls


def order(i):
    return tuple(VERSIONS)[::-1] if (i + i//2) % 2 else tuple(VERSIONS)


def manifest():
    return {**observer.manifest(), **{n: sha256((ROOT/n).read_bytes()).hexdigest() for n in SCORERS}}


def observe(rows, result, arm):
    if result is None:
        return None
    with patch.dict(observer.OPTIONS, OPTIONS), patch.dict(observer.old.VERSIONS, clausal=VERSIONS[arm]):
        view = observer.observation(rows, result)
    views = result["consumer_views"]
    core = {tuple(e["predicate"]): digest(e) for e in views["core"]["events"]}
    for name, source in (("emotion", "events"), ("self_reports", "self_reports")):
        events = views["emotion"][source]
        require(all(digest(e) == core[tuple(e["predicate"])] for e in events), "changed emotion event")
        view[name] = [list(e["predicate"]) for e in events]
    return view


def measure_rows(rows, policies):
    from s90_integrated.schema import ContractError
    from s90_lanes.integration import shadow, views56

    analyze, calls = shadow.analyze_dialogue, 0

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
        require(digest(inputs) == digest(prefix), "changed delivery")
        return dict(full=digest(out), cost=cost, view=observe(prefix, out, arm),
                    version=None if out is None else out["consumer_version"])

    def recover(arm, payload, pin, switch=False):
        inputs = deepcopy(rows[:-1])

        def restore():
            try:
                return views56.ReportSession.restore(inputs, checkpoint=payload, expected_sha256=pin,
                                                     ancestor_policy=arm, **OPTIONS)
            except ContractError:
                if switch:
                    return "ContractError"
                raise

        out, cost = timed(restore)
        require(digest(inputs) == digest(rows[:-1]), "changed recovery")
        return out, cost

    run = {"order": list(policies)}
    with patch.object(shadow, "analyze_dialogue", trace):
        for arm in policies:
            other, = VERSIONS.keys() - {arm}
            session = views56.ReportSession(ancestor_policy=arm, **OPTIONS)
            live = [deliver(session, rows[:n], arm) for n in range(1, len(rows))]
            payload, checkpoint = timed(session.checkpoint)
            require(type(payload) is bytes and payload, "missing checkpoint")
            pin = sha256(payload).hexdigest()
            restored, restore = recover(arm, payload, pin)
            status, switched = recover(other, payload, pin, switch=True)
            live.append(deliver(session, rows, arm))
            run[arm] = dict(live=live, checkpoint=checkpoint, pin=pin, size=len(payload), restore=restore,
                            restored=deliver(restored, rows, arm), switched=switched,
                            switch_result=status if type(status) is str else "accepted")
    return run


def check_step(rows, step, arm):
    offline.inspect_step(rows, step)
    view = step["view"]
    require(step["version"] == (None if view is None else "report-continuity/" + str(VERSIONS[arm])),
            "wrong consumer version")
    if view is None:
        return None
    for k in ("emotion", "self_reports"):
        require(len(view[k]) == len(set(map(tuple, view[k]))), "repeated emotion")
    events = {tuple(p) for p, _, _ in view["decisions"]}
    emotions = set(map(tuple, view["emotion"]))
    reports = set(map(tuple, view["self_reports"]))
    require(reports <= emotions <= events and reports <= set(map(tuple, view["life"])), "unbacked report")
    return view["core"]


def flags(case, n, view):
    if view is None or n < case["arrived"]:
        return set()
    target, word, rows = case["target"], case["word"], case["rows"][:n]
    fields = offline.flags(rows, target, word, view)
    if "visible" not in fields:
        return fields
    i, = [i for i, r in enumerate(view["sources"]) if r and [r["id"], r["version"]] == target]
    window, _ = offline.project(rows)
    for k in ("self_reports", "emotion"):
        if any(p[0] == i and offline.text_at(window, p) == word for p in view[k]):
            fields.add(k)
    fields.update("any_" + k for k in PERSONAL if any(p[0] == i for p in view[k]))
    return fields


def summarize(controls, endpoints):
    result = {}
    for side in ("permit", "suspend"):
        names = sorted(k for k, c in controls.items() if c["expected"] == side)
        out = result[side] = dict(n=len(names), moods=[k for k in names if controls[k]["mood"]])
        for arm in VERSIONS:
            out[arm] = {f: [k for k in names if f in endpoints[k][arm]] for f in FIELDS}
        out["delta"] = {}
        for field in FIELDS:
            a, b = (set(out[arm][field]) for arm in VERSIONS)
            out["delta"][field] = dict(added=sorted(b-a), removed=sorted(a-b))
    return result


def recount(runs):
    controls = cases()
    require(runs.keys() == controls.keys(), "missing trajectory")
    costs = {arm: defaultdict(list) for arm in VERSIONS}
    sizes, errors = defaultdict(list), {}
    endpoints, exposures = {}, {}
    for i, (name, case) in enumerate(controls.items()):
        rows, run = case["rows"], runs[name]
        require(run.keys() == {"order", *VERSIONS} and run["order"] == list(order(i)), "wrong order")
        endpoints[name], diagnostics = {}, {}
        for arm in VERSIONS:
            data = run[arm]
            live = data["live"]
            require(len(live) == len(rows), "missing delivery")
            require(type(data["size"]) is int and data["size"] > 0 and is_hash(data["pin"]), "bad snapshot")
            sizes[arm].append(data["size"])
            for key in ("checkpoint", "restore", "switched"):
                require(data[key][2] == 0, "extra decode")
                costs[arm][key].append(data[key])
            if data["switch_result"] != "ContractError":
                errors.setdefault(name, []).append("policy_switch/" + arm)
            diagnostics[arm] = []
            for n, step in enumerate(live, 1):
                diagnostics[arm].append(check_step(rows[:n], step, arm))
                costs[arm]["live"].append(step["cost"])
                if step["view"] is not None:
                    costs[arm]["decoded"].append(step["cost"])
                if n == len(rows):
                    costs[arm]["terminal"].append(step["cost"])
                observed = flags(case, n, step["view"])
                hits = sorted(observed.intersection(EXPOSURES))
                suspend = case["expected"] == "suspend" and (case["kind"] != "control" or n > case["arrived"])
                if suspend and hits:
                    exposures.setdefault(name, {}).setdefault(arm, {})[str(n)] = hits
            endpoints[name][arm] = observed
            restored = data["restored"]
            check_step(rows, restored, arm)
            costs[arm]["restored"].append(restored["cost"])
            if any(digest(restored[k]) != digest(live[-1][k]) for k in ("view", "full", "version")):
                errors.setdefault(name, []).append("restore/" + arm)
        changed = [n for n, (a, b) in enumerate(zip(*diagnostics.values(), strict=True), 1) if a != b]
        if changed:
            errors.setdefault(name, []).append(dict(diagnostic=changed))
    return dict(scores=summarize(controls, endpoints), technical=errors, exposed=exposures,
                bytes={k: [min(v), max(v), sum(v)] for k, v in sizes.items()},
                timing={k: {op: offline.stats(samples) for op, samples in v.items()} for k, v in costs.items()})


def crosscheck(record):
    """Use a forward projection, codepoint widths and actual view membership independently."""
    result, samples = record["result"], defaultdict(list)
    for name, case in cases().items():
        rows = case["rows"]
        for arm in VERSIONS:
            run = record["runs"][name][arm]
            for n, step in enumerate(run["live"], 1):
                samples[arm].append(step["cost"])
                if not rows[n-1].get("withdrawn"):
                    validate(rows[:n], step)
            fields = {k for k, hit in observer.target(case, step).items() if hit}
            for pos, row in enumerate(projection(rows)):
                if row and [row["id"], row["version"]] == case["target"]:
                    word = case["word"]
                    start = sum(1+(ord(c)>65535) for c in row["text"].split(word)[0])
                    p = [pos, start, start+sum(1+(ord(c)>65535) for c in word)]
                    for k in ("self_reports", "emotion"):
                        if p in step["view"][k]:
                            fields.add(k)
                    for k in PERSONAL:
                        if any(i == pos for i, _, _ in step["view"][k]):
                            fields.add("any_"+k)
            counts = result["scores"][case["expected"]][arm]
            require(fields == {k for k in counts if name in counts[k]}, "target recount mismatch")
    for arm in VERSIONS:
        require(latency(samples[arm]) == result["timing"][arm]["live"], "timing mismatch")


def verify(record):
    head = record["header"]
    require(digest(head) == record["header_digest"] and head["pins"] == PINS
            and head["runs"] == digest(record["runs"]) and type(head["generated"]) is int
            and head["generated"] == 0 and type(head["peak_kib"]) is int and head["peak_kib"] > 0,
            "corrupt observations")
    files = head["files"]
    require(offline.RUNTIME | {"s90_lanes/integration/association.py"} <= files.keys()
            and all(map(is_hash, files.values()))
            and all(files.get(f) == sha256((ROOT/f).read_bytes()).hexdigest() for f in SCORERS),
            "missing runtime or changed scorer")
    require(digest(recount(record["runs"])) == digest(record["result"]), "recount failed")
    crosscheck(record)


def measure():
    files, controls = manifest(), cases()
    warm = [dict(id=str(i), speaker="user", version=1, scope=OPTIONS["scope"], text=text,
                 allow_context=True) for i, text in enumerate(("我去了餐厅。", "我吃了饺子。"))]
    warm[1]["reply_to"] = ["0", 1]
    measure_rows(warm, order(0))
    runs = {name: measure_rows(c["rows"], order(i)) for i, (name, c) in enumerate(controls.items())}
    require(manifest() == files and controls == cases(), "changed inputs or code")
    header = dict(pins=PINS, files=files, python=python_version(), generated=0,
                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, runs=digest(runs))
    return dict(header=header, header_digest=digest(header), runs=runs, result=recount(runs))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    if parser.parse_args().action == "measure":
        require(not ARCHIVE.exists(), "preserve prior results")
        save(ARCHIVE, measure())
    raw = ARCHIVE.read_bytes()
    record = json.loads(raw)
    verify(record)
    print(sha256(raw).hexdigest(), record["header"]["peak_kib"])
    for side, data in record["result"]["scores"].items():
        for arm in VERSIONS:
            print(side, arm, {k: len(v) for k, v in data[arm].items()})
    print(record["result"]["technical"])
