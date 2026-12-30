#!/usr/bin/env python3
"""SELECTION12. Freeze, verify, run or replay a local, last-turn semantic probe."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
DIR = ROOT / "reports/s90-final/v3"
CASES = DIR / "SELECTION12-cases.jsonl"
LOCK = DIR / "SELECTION12-freeze.json"
BASE = DIR / "SELECTION12-base.json"
CONDITIONS = ("local", "marked", "plain", "none", "history", "foil")
ROLES = "actor theme experiencer time location instrument cause result recipient".split()
FACT = ("factuality", "source", "negated", "quoted", "hypothetical")
REFERENCE = "60f15beff6230714e9efe0ddd51dfbbe7b03b745"

MODEL_FILES = ("s90_lanes/competition.json", "s90_lanes/role_rank.json",
               "s90_lanes/argument/weights.json")
SEGMENT_MODEL = "s90_lanes/segments.json"
SEGMENT_CODE = "s90_lanes/predicate/segments.py"
# Include the seed lexicon and the synthetic training module used at cold start.
LEXICON = "baselines/s89_b/lexicon.txt"
MODULES = {
    "baselines": "__init__",
    "baselines/s89_b": "__init__ lattice",
    "s90_integrated": "__init__ decoder schema",
    "s90_lanes": "__init__ ranking",
    "s90_lanes/integration": "__init__ api views",
    "s90_lanes/predicate": "__init__ api features model fusion competition",
    "s90_lanes/predicate/data": "__init__ synthetic_dialogues",
    "s90_lanes/argument": "__init__ api rank spans link",
    "s90_lanes/crossturn": "__init__ api controls",
    "s90_lanes/joint": "__init__ api aspect scope",
    "s90_lanes/research": "__init__ api core decoding spans",
}
REFERENCE_FILES = [f"{folder}/{name}.py" for folder, names in MODULES.items()
                   for name in names.split()] + [LEXICON, *MODEL_FILES]
PROTOCOL = {
    "id": "SELECTION12-v1",
    "reference_commit": REFERENCE,
    "scope": "original zh synthetic small diagnostic; 12 intact families; no formal acceptance",
    "input": "unchanged speaker/text turns only, one independent call per dialogue, file order",
    "focus": "last turn only; earlier turns supply evidence and are never scored as new events",
    "geometry": "exact [turn,start,end) in original UTF-16; no lemma, overlap or aliases",
    "anchor": "gold argument anywhere; separately stratify by presence of an offered argument at that predicate",
    "empty": "only an emitted predicate with zero arguments qualifies; no prediction is never an empty frame",
    "control": "marked vs plain separates aspect-marked and unmarked roleless utterances",
    "pools": "unique candidate predicate spans and (predicate,role,span) triples; no gold forcing",
    "metrics": "micro exact sets; zero denominator null; F1=2TP/(pred+gold); no-event FP per turn",
    "facts": list(FACT),
    "history": "argument turn < predicate turn; every unmatched predicted history triple is wrong",
    "complete": "predicate present and argument set equal; strict additionally matches all five fact fields",
    "turn": "full target map equality including facts and no extras; empty map counts only on negatives",
    "errors": "missing roles partitioned by absent predicate proposal, rejection, missing link, selection",
    "baseline": "s90_integrated.decode_dialogue(route='s90-engine'), no shadows or overrides; reject fallback",
    "timing": "fresh process, hash seed 0, one thread, cold import+first call, warm nearest-rank ms, Linux peak RSS KiB",
    "privacy": "aggregate only; first row exposed before freeze; regression only; no split independence claim",
}


def require(ok):
    if not ok:
        raise ValueError("invalid or inconsistent SELECTION12 evidence")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def span(raw, turns):
    require(isinstance(raw, (tuple, list)) and len(raw) == 3 and all(type(x) is int for x in raw))
    t, left, right = raw
    require(0 <= t < len(turns))
    data = turns[t]["text"].encode("utf-16-le")
    require(0 <= left < right <= len(data) // 2)
    data[2 * left:2 * right].decode("utf-16-le", errors="strict")
    return tuple(raw)


def frames(events, turns):
    require(isinstance(events, list))
    result = {}
    for event in events:
        p = span(event["predicate"], turns)
        if p[0] != len(turns) - 1:
            continue
        require(p not in result and isinstance(event["arguments"], list))
        args = set()
        for arg in event["arguments"]:
            a = (p, arg["role"], span(arg["span"], turns))
            require(a[1] in ROLES and a not in args)
            args.add(a)
        facts = tuple(event[k] for k in FACT)
        require(facts[0] in ("asserted", "not_asserted", "unknown", "possible"))
        require(isinstance(facts[1], str) and facts[1] and all(type(x) is bool for x in facts[2:]))
        result[p] = (args, facts)
    return result


def read_cases(blob):
    rows = [json.loads(line) for line in blob.decode("utf-8").splitlines()]
    families, seen, contexts, domains = defaultdict(list), set(), {}, {}
    for row in rows:
        family, condition, turns = row["family"], row["condition"], row["turns"]
        require(type(family) is int and row["domain"] in ("daily", "qa", "task", "recall"))
        require(domains.setdefault(family, row["domain"]) == row["domain"])
        require(isinstance(turns, list) and turns and turns[-1]["speaker"] == "user")
        for turn in turns:
            require(set(turn) == {"speaker", "text"} and turn["speaker"] in ("user", "assistant")
                    and turn["text"].strip())
            turn["text"].encode("utf-16-le")
        final = turns[-1]["text"]
        require(final not in seen)
        seen.add(final)
        if len(turns) > 1:
            require(contexts.setdefault(canonical(turns[:-1]), family) == family)
        families[family].append(condition)
        gold = frames(row["events"], turns)
        require(len(row["events"]) == len(gold) <= 1)
        args = links(gold)
        history = historical(args)
        if condition == "local":
            require(args and not history)
        elif condition in ("marked", "plain"):
            require(gold and not args)
            require((condition == "marked") == any(ch in final for ch in "了过着"))
        elif condition == "none":
            require(not gold)
        elif condition == "history":
            require(history)
        elif condition == "foil":
            require(len(turns) > 1 and not history and (not gold or args))
    require(set(families) == set(range(1, 13)))
    require(all(Counter(v) == Counter(CONDITIONS) for v in families.values()))
    return rows


def inputs(rows):
    return [{"turns": r["turns"]} for r in rows]


def links(events):
    return {a for args, _ in events.values() for a in args}


def historical(args):
    return {a for a in args if a[2][0] < a[0][0]}


def pools(result, turns, key):
    require(isinstance(result[key], list))
    pool = set()
    for item in result[key]:
        p = span(item["predicate"], turns)
        if p[0] != len(turns) - 1:
            continue
        if key == "candidates":
            pool.add(p)
        else:
            require(item["role"] in ROLES)
            a = (p, item["role"], span(item["span"], turns))
            require(key != "triples" or a not in pool)
            pool.add(a)
    return pool


def counts(row, result):
    turns = row["turns"]
    require(result["schema"] == "heart.semantic.v1")
    gold, pred = frames(row["events"], turns), frames(result["events"], turns)
    g, p = set(gold), set(pred)
    a, b = links(gold), links(pred)
    require(pools(result, turns, "triples") == b)
    proposals = pools(result, turns, "candidates")
    oracle = pools(result, turns, "argument_candidates")
    supported = {x[0] for x in oracle}
    ge = {k for k in g if not gold[k][0]}
    pe = {k for k in p if not pred[k][0]}
    ha, hb = historical(a), historical(b)
    complete = {k for k in g & p if gold[k][0] == pred[k][0]}
    strict = {k for k in complete if gold[k][1] == pred[k][1]}
    c = Counter(turns=1, turn_exact=int(gold == pred), no_event=int(not g),
                false_alarm=int(not g and bool(p)), false_events=len(p) if not g else 0,
                rejected=int(bool(g) and not p), complete=len(complete), strict=len(strict),
                no_history=int(not ha and len(turns) > 1),
                false_history=int(not ha and bool(hb)), wrong=len(hb - ha),
                anchored=len(g - ge), anchored_hit=len((g - ge) & p),
                anchored_empty=len((g - ge) & pe), empty_hit=len(ge & p),
                empty_filled=len(ge & (p - pe)), spurious_empty=len(pe - g))

    def compare(key, expected, actual):
        c[key + "_gold"] = len(expected)
        c[key + "_pred"] = len(actual)
        c[key + "_tp"] = len(expected & actual)

    compare("candidate", g, proposals)
    compare("predicate", g, p)
    compare("oracle", a, oracle)
    compare("role", a, b)
    compare("history", ha, hb)
    compare("empty", ge, pe)
    compare("empty_with_pool", ge & supported, pe & supported)
    compare("empty_without_pool", ge - supported, pe - supported)
    for role in ROLES:
        compare(role, {x for x in a if x[1] == role}, {x for x in b if x[1] == role})
    for k in g & p:
        for key, expected, actual in zip(FACT, gold[k][1], pred[k][1], strict=True):
            c[key] += expected == actual
    for i in range(2, len(FACT)):
        compare(FACT[i] + "_positive", {k for k in g if gold[k][1][i]},
                {k for k in p if pred[k][1][i]})
    for arg in a - b:
        if arg[0] not in proposals:
            c["no_proposal"] += 1
        elif arg[0] not in p:
            c["not_selected"] += 1
        elif arg not in oracle:
            c["no_link"] += 1
        else:
            c["wrong_selection"] += 1
    # Stable prediction identity, independent of list order, timings and diagnostic strings.
    normalized = [sorted(proposals), sorted(oracle),
                  sorted((k, sorted(args), facts) for k, (args, facts) in pred.items())]
    return c, normalized


def ratio(n, d):
    return round(n / d, 6) if d else None


def measure(c, key):
    t, g, p = (c[key + "_" + k] for k in ("tp", "gold", "pred"))
    return dict(tp=t, gold=g, pred=p, precision=ratio(t, p), recall=ratio(t, g), f1=ratio(2*t, p+g))


def summary(c, *, detail=False):
    out = {k: measure(c, k) for k in ("candidate", "predicate", "role", "history", "empty")}
    out.update({k: c[k] for k in ("turns", "turn_exact", "no_event", "false_alarm", "false_events",
                                  "rejected", "complete", "strict", "no_history", "false_history",
                                  "wrong", "anchored", "anchored_hit", "anchored_empty", "empty_hit",
                                  "empty_filled", "spurious_empty")})
    out.update(oracle=measure(c, "oracle"), mean_width=ratio(c["candidate_pred"], c["turns"]),
               no_event_fpr=ratio(c["false_alarm"], c["no_event"]),
               history_wrong_rate=ratio(c["wrong"], c["history_pred"]),
               rejection_rate=ratio(c["rejected"], c["turns"] - c["no_event"]),
               complete_rate=ratio(c["complete"], c["predicate_gold"]),
               strict_rate=ratio(c["strict"], c["predicate_gold"]),
               exact_rate=ratio(c["turn_exact"], c["turns"]))
    if detail:
        out["empty_by_pool"] = {k: measure(c, "empty_" + k) for k in ("with_pool", "without_pool")}
        out["by_role"] = {k: measure(c, k) for k in ROLES if c[k+"_gold"] or c[k+"_pred"]}
        out["facts"] = {k: dict(correct=c[k], matched=ratio(c[k], c["predicate_tp"]),
                                end_to_end=ratio(c[k], c["predicate_gold"])) for k in FACT}
        out["positive_flags"] = {k: measure(c, k + "_positive") for k in FACT[2:]}
        out["missed_roles"] = {k: c[k] for k in ("no_proposal", "not_selected", "no_link", "wrong_selection")}
    return out


def score(rows, results):
    total = Counter()
    by_domain, by_condition = defaultdict(Counter), defaultdict(Counter)
    predictions = []
    for row, result in zip(rows, results, strict=True):
        c, normalized = counts(row, result)
        total.update(c)
        by_domain[row["domain"]].update(c)
        by_condition[row["condition"]].update(c)
        predictions.append(normalized)
    return dict(prediction_sha256=digest(canonical(predictions)), overall=summary(total, detail=True),
                domains={k: summary(v) for k, v in by_domain.items()},
                conditions={k: summary(v) for k, v in by_condition.items()})


@contextmanager
def reference_root():
    """Replay only the explicit semantic dependencies from the pre-experiment tree."""
    with TemporaryDirectory(prefix="selection12-") as directory:
        root = Path(directory)
        for name in REFERENCE_FILES:
            dest = root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(subprocess.check_output(
                ["git", "cat-file", "blob", f"{REFERENCE}:{name}"], cwd=ROOT))
        yield root


def fingerprint(root, adapter=None):
    files = list(REFERENCE_FILES)
    models = list(MODEL_FILES)
    if (root / SEGMENT_CODE).is_file():
        files.append(SEGMENT_CODE)
    if (root / SEGMENT_MODEL).is_file():
        files.append(SEGMENT_MODEL)
        models.append(SEGMENT_MODEL)
    if adapter:
        require(re.fullmatch(r"[A-Za-z_]\w*(?:\.\w+)*:[A-Za-z_]\w*", adapter))
        files.append(adapter.split(":")[0].replace(".", "/") + ".py")
    hashes = {name: digest((root / name).read_bytes()) for name in files}
    return dict(files_sha256=digest(canonical([adapter, hashes])), adapter=adapter,
                weight_bytes=sum((root / f).stat().st_size for f in models))


def manifest(blob, rows, baseline, created):
    return dict(protocol=PROTOCOL, protocol_sha256=digest(canonical(PROTOCOL)),
                created_utc=created, cases_sha256=digest(blob), scorer_sha256=digest(SCRIPT.read_bytes()),
                inputs_sha256=digest(canonical(inputs(rows))), baseline=baseline,
                families=len({r["family"] for r in rows}), dialogues=len(rows),
                turns=sum(len(r["turns"]) for r in rows))


def verify(blob, lock):
    rows = read_cases(blob)
    require(lock == manifest(blob, rows, lock["baseline"], lock["created_utc"]))
    return rows


# The evaluator never imports the engine. This child has no case ids, families or reference frames.
WORKER = r"""
import json, sys, time, resource, importlib, contextlib
batch = json.load(sys.stdin)
results, measurements = [], []
with contextlib.redirect_stdout(sys.stderr):
    cold = time.perf_counter_ns()
    if sys.argv[1]:
        module, name = sys.argv[1].split(":")
        decode = getattr(importlib.import_module(module), name)
    else:
        from s90_integrated import decode_dialogue
        def decode(turns):
            return decode_dialogue(turns, route="s90-engine")
    for row in batch:
        begin, cpu = time.perf_counter_ns(), time.process_time_ns()
        result = decode(row["turns"])
        elapsed = time.process_time_ns() - cpu
        end = time.perf_counter_ns()
        if not measurements:
            cold_ms = (end - cold) / 1e6
        measurements.append([elapsed/1e6, (end-begin)/1e6])
        diag = result["diagnostics"]
        if diag.get("errors") or diag.get("missing_modules") or diag.get("input_mutations"):
            raise RuntimeError("degraded route")
        if not sys.argv[1]:
            if (diag["route"] != "s90-engine" or diag["selected"] != "candidate" or
                    any(diag["stages"].get(s) != "RUN" for s in ("predicate","argument","crossturn","joint"))):
                raise RuntimeError("unexpected route")
        results.append({k: result[k] for k in ("schema","events","triples","candidates","argument_candidates")})
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    optional = getattr(sys.modules.get("jieba"), "__version__", None)
json.dump([results, measurements, cold_ms, peak, result.get("engine_version"), optional],
          sys.stdout, ensure_ascii=False, allow_nan=False)
"""


def timings(rows, measurements):
    groups = defaultdict(list)
    for i, (row, sample) in enumerate(zip(rows, measurements, strict=True)):
        if i:
            groups["all"].append(sample)
            n = len(row["turns"])
            groups["1" if n == 1 else "2-19" if n < 20 else "20+"].append(sample)
    report = {}
    for name, samples in groups.items():
        report[name] = {"n": len(samples)}
        for j, clock in enumerate(("cpu", "wall")):
            values = sorted(pair[j] for pair in samples)
            for q in (50, 95, 99):
                report[name][f"{clock}_p{q}_ms"] = round(values[math.ceil(q * len(values) / 100) - 1], 4)
    return report


def evaluate(rows, lock, lock_hash, root, adapter=None, expected=None):
    identity = fingerprint(root, adapter)
    if expected is None:
        require(not adapter and identity == lock["baseline"])
    else:
        require(identity["files_sha256"] == expected)
    env = dict(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PATH=os.defpath, LANG="C.UTF-8")
    proc = subprocess.run([sys.executable, "-B", "-c", WORKER, adapter or ""],
                          cwd=root, env=env, input=canonical(inputs(rows)),
                          capture_output=True, timeout=300, check=True)
    require(identity == fingerprint(root, adapter))
    results, samples, cold, rss, version, jieba = json.loads(proc.stdout)
    return dict(freeze_sha256=lock_hash, engine=identity, engine_version=version,
                runtime=dict(python=sys.version.split()[0], platform=sys.platform, jieba=jieba,
                             cold_wall_ms=round(cold, 4), warm=timings(rows, samples),
                             peak_rss_kib=rss, extra_generation_calls=0 if not adapter else None),
                **score(rows, results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("freeze", "verify"):
        commands.add_parser(name)
    for name in ("fingerprint", "run", "replay"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--engine-root", type=Path, help="default is the pinned tree for baseline runs")
        if name != "replay":
            cmd.add_argument("--adapter", help="local module:function(turns) returning heart.semantic.v1")
        if name == "run":
            cmd.add_argument("--engine-sha256", help="required frozen fingerprint for a different engine")
    args = parser.parse_args()
    if args.action == "fingerprint":
        return fingerprint(args.engine_root or ROOT, args.adapter)
    blob = CASES.read_bytes()
    if args.action == "freeze":
        require(not LOCK.exists() and not BASE.exists())
        with reference_root() as root:
            return manifest(blob, read_cases(blob), fingerprint(root),
                            datetime.now(timezone.utc).isoformat(timespec="seconds"))
    locked = LOCK.read_bytes()
    lock = json.loads(locked)
    rows = verify(blob, lock)
    identity = digest(locked)
    if args.action == "verify":
        return dict(verified=True, freeze_sha256=identity, dialogues=len(rows))
    path = args.engine_root
    if args.action == "run" and args.engine_sha256:
        path = path or ROOT
    with (nullcontext(path.resolve()) if path else reference_root()) as root:
        if args.action == "run":
            return evaluate(rows, lock, identity, root, args.adapter, args.engine_sha256)
        base = json.loads(BASE.read_bytes())
        require(base["freeze_sha256"] == identity and base["engine"] == lock["baseline"])
        actual = evaluate(rows, lock, identity, root)
    for report in (actual, base):
        report.pop("runtime")
    require(base == actual)
    return dict(reproduced=True, freeze_sha256=identity, prediction_sha256=actual["prediction_sha256"])


if __name__ == "__main__":
    try:
        print(json.dumps(main(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    except Exception as exc:
        # Never echo prompts, spans, gold or engine exceptions to the console.
        sys.exit("SELECTION12 failed: " + type(exc).__name__)
