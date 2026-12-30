"""Dev-only measurement of the two independent research entry points and role controls."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import unicodedata
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/G4-DE-r44.json"
FIT = ROOT / "s90_lanes/research/data/devset.jsonl"
FIT_SHA = "0785c63904cff583b5a9022399e5471352d1ede2a924c295a0cf1cc6745418a9"
ROUTES = ("external_b", "s90-integrated", "s90-engine-modal")
ARMS = (*ROUTES, "d", "e", "d_hint", "e_hint")
SEEDS = (11, 23, 47)
THREADS = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
SCOPE = dict(schema="s90.research.independence.v1", independent_acceptance="NOT_RUN",
             generation_calls=0, split="dev", protocol="whole dialogue", family_isolation="UNKNOWN")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def encode(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def signature(value):
    return sha256(encode(value)).hexdigest()


def model_signature(model):
    """Include learned parameters, independent of set iteration order and pickle memo IDs."""
    state = dict(predicates=sorted(model.predicate_lexicon), mentions=sorted(model.mention_lexicon),
                 history=model.use_history, fitted=model.fitted_records)
    if hasattr(model, "role_counts"):
        state.update(roles=sorted(model.role_counts.items()), counts=sorted(model.predicate_counts.items()),
                     tokenizer=model.tokenizer, use_pos=model.use_pos)
    else:
        state.update(priors=model.role_priors)
        for name in ("predicate", "role"):
            vec, clf = (getattr(model, name + field) for field in ("_vectorizer", "_clf"))
            state[name] = dict(features=vec.get_feature_names_out().tolist(),
                               classes=clf.classes_.tolist(), idf=vec.idf_.tolist(),
                               coef=clf.coef_.tolist(), intercept=clf.intercept_.tolist())
    return signature(state)


def overlap(fitting, panel):
    """Compare text alone so that renaming speakers cannot hide an intersection."""
    def project(rows, normalized):
        def text(s):
            if not normalized:
                return s
            return "".join(c for c in unicodedata.normalize("NFKC", s).casefold()
                           if unicodedata.category(c)[0] in "LN")

        dialogues = {tuple(text(t["text"]) for t in r["turns"]) for r in rows}
        return dialogues, {s for dialogue in dialogues for s in dialogue if s}

    result = {}
    for prefix in ("", "normalized_"):
        a, b = project(fitting, bool(prefix))
        c, d = project(panel, bool(prefix))
        result.update({prefix+"dialogues": len(a & c), prefix+"turns": len(b & d)})
    return result


@contextmanager
def instrument(arm):
    """One process per arm. Keep the original entry point and interval decoder."""
    from s90_integrated import decoder
    from s90_lanes.research import api

    require(arm in ARMS and arm not in ROUTES, "unexpected research arm")
    local, peer = (api.DModel, api.EModel) if arm.startswith("d") else (api.EModel, api.DModel)
    calls = dict(fit=0, predicate=0, roles=0, mentions=0, scored=0, forbidden=0,
                 no_site=bool(sys.flags.no_site))
    fit, propose, score = local.fit, local.predicate_candidates, local.score_roles

    def blocked(*args, **kwargs):
        calls["forbidden"] += 1
        raise ValueError("unexpected peer or baseline call")

    def fitted(model, records):
        calls["fit"] += 1
        calls["records"] = len(records)
        calls["fit_sha256"] = signature(records)
        return fit(model, records)

    def predicates(model, turns):
        calls["predicate"] += 1
        return propose(model, turns)

    def roles(model, predicate, context, mentions):
        calls["roles"] += 1
        calls["mentions"] += len(mentions)
        if arm.endswith("_hint"):
            return [(item["hint_role"], item["strength"]) for item in mentions]
        calls["scored"] += len(mentions)
        return score(model, predicate, context, mentions)

    with ExitStack() as stack:
        for method in ("fit", "predicate_candidates", "score_roles", "decode"):
            stack.enter_context(patch.object(peer, method, blocked))
        stack.enter_context(patch.object(decoder, "_run_external_b", blocked))
        stack.enter_context(patch.object(local, "fit", fitted))
        stack.enter_context(patch.object(local, "predicate_candidates", predicates))
        stack.enter_context(patch.object(local, "score_roles", roles))
        yield calls


def run_worker(arm, dialogues):
    require(arm in ARMS and type(dialogues) is list and dialogues and all(
        type(d) is list and d and all(type(t) is dict and set(t) == {"speaker", "text"}
                                      and all(type(v) is str for v in t.values()) for t in d)
        for d in dialogues), "raw turns only")
    from s90_lanes.eval.worker import measure
    before = signature(dialogues)
    if arm in ROUTES:
        result = measure(dialogues, route=arm)
        observed = {}
    else:
        with instrument(arm) as observed:
            result = measure(dialogues, predictor="s90_lanes.research.api:decode_" + arm[0])
        require(not observed["forbidden"] and observed["fit"] == 1 and observed["records"] == 48
                and observed["predicate"] == len(dialogues)
                and observed["roles"] == sum(len(r["events"]) for r in result["outputs"]),
                "probe did not observe expected calls")
        if arm[0] == "e":
            require(observed["no_site"] and not set(sys.modules) & {"numpy", "scipy", "sklearn", "jieba"},
                    "unexpected E dependency")
        from s90_lanes.research import api
        model = api._default_d() if arm[0] == "d" else api._default_e()
        observed["model_sha256"] = model_signature(model)
    require(before == signature(dialogues) and result["status"] == "RUN", "input drift or degraded route")
    return dict(result, observed=observed, arm=arm, seed=int(os.environ["PYTHONHASHSEED"]))


def isolated(arm, dialogues):
    """Track repository inputs inside the short-lived child, before loading predictors."""
    accesses = set()
    base = str(ROOT) + os.sep
    rejected = False

    def hook(event, args):
        nonlocal rejected
        if event in {"socket.connect", "socket.getaddrinfo", "subprocess.Popen"}:
            rejected = True
            raise ValueError("unexpected external operation")
        if event == "open" and not isinstance(args[0], int):
            name = os.path.abspath(os.fsdecode(args[0]))
            if name.startswith(base):
                rel = name[len(base):]
                if (rel.startswith("s90_lanes/eval/data/") or os.path.realpath(name) != name or
                        (arm not in ROUTES and rel.startswith("baselines/"))):
                    rejected = True
                    raise ValueError("unexpected predictor input")
                accesses.add(rel)

    sys.addaudithook(hook)
    result = run_worker(arm, dialogues)
    require(not rejected, "unexpected predictor input or external operation")
    require((str(FIT.relative_to(ROOT)) in accesses) == (arm not in ROUTES), "fitting read mismatch")
    return dict(result, reads=sorted(accesses))


def launch(arm, dialogues, seed):
    require(arm in ARMS and seed in SEEDS, "unregistered arm or seed")
    env = dict(os.environ, PYTHONHASHSEED=str(seed), **THREADS)
    with TemporaryDirectory() as folder:
        command = [sys.executable, "-B", "-X", f"pycache_prefix={folder}/cache"]
        if arm.startswith("e") and arm not in ROUTES:
            command.append("-S")
        command.extend(("-m", "scripts.audit_research_routes", "--worker", arm))
        start = perf_counter_ns()
        raw = subprocess.check_output(command, cwd=ROOT, env=env, input=encode(dialogues), timeout=120)
        elapsed = (perf_counter_ns() - start) / 1e6
    run = json.loads(raw)
    require(run["arm"] == arm and run["seed"] == seed, "wrong process result")
    return dict(run, elapsed_ms=elapsed)


def reference(name, rows):
    from s90_lanes.eval.run import infer
    require(name in ("d", "e"), "not an unmodified reference")
    return infer(rows, "s90_lanes.research.api:decode_" + name)["outputs"]


def pool_counts(rows, outputs):
    """Reported pool only. Conditional coverage uses the arm's own final predicates."""
    compatible = {"actor", "theme", "experiencer", "time", "result"}
    counts = {k: dict(gold=0, hit=0) for k in ("all", "compatible", "selected")}
    missing = 0
    for row, output in zip(rows, outputs, strict=True):
        offered = {(tuple(t["predicate"]), t["role"], tuple(t["span"]))
                   for t in output["argument_candidates"]}
        selected = {tuple(e["predicate"]) for e in output["events"]}
        missing += sum("memory_eligible" not in e for e in output["events"])
        gold = {(tuple(e["predicate"]), role, tuple(span)) for e in row["gold"]["events"]
                for role, span in e["roles"].items()}
        for key, target in (("all", gold), ("compatible", {t for t in gold if t[1] in compatible}),
                            ("selected", {t for t in gold if t[0] in selected})):
            counts[key]["gold"] += len(target)
            counts[key]["hit"] += len(target & offered)
    return dict(counts, no_eligibility_field=missing)


def summarize(rows, outputs):
    from s90_lanes.eval.recompute import cross_check, diagnostics
    from s90_lanes.eval.worker import check_projection
    by_id = {r["id"]: out for r, out in zip(rows, outputs, strict=True)}
    for out in outputs:
        check_projection(out)
        require(all(a["span"][0] <= a["predicate"][0] for k in ("triples", "argument_candidates")
                    for a in out[k]), "future binding")
    scores = cross_check(rows, by_id)
    require(sum(scores["role_misses"].values()) == scores["role_gold"] - scores["role_hit"],
            "unexplained role miss")
    widths = sorted(len(o["argument_candidates"]) for o in outputs)
    risk = Counter()
    for row, out in zip(rows, outputs, strict=True):
        risk.update({k: len(v) for k, v in risks(row, out).items()})
    pool = pool_counts(rows, outputs)
    require(pool["all"] == dict(gold=scores["role_gold"], hit=scores["argument_oracle_hit"]),
            "pool disagreement")
    return dict(scores, pool=pool, diagnostic=diagnostics(rows, by_id), prediction_sha256=signature(outputs),
                risks=risk, argument_width_p95=widths[ceil(.95 * len(widths)) - 1])


def verify_probe(arm, run, count):
    from s90_lanes.research.core import load_records
    observed = run["observed"]
    require(arm in ARMS and arm == run["arm"], "wrong probe")
    if arm in ROUTES:
        require(observed == {}, "unexpected research calls")
        return
    events = sum(len(out["events"]) for out in run["outputs"])
    mentions = observed["mentions"]
    require(type(mentions) is int and mentions > 0 and events > 0, "no role observations")
    model_sha = observed["model_sha256"]
    require(type(model_sha) is str and re.fullmatch("[0-9a-f]{64}", model_sha), "invalid model digest")
    expected = dict(fit=1, records=48, fit_sha256=signature(load_records()), predicate=count,
                    model_sha256=model_sha,
                    roles=events, forbidden=0, scored=0 if arm.endswith("_hint") else mentions,
                    mentions=mentions, no_site=arm.startswith("e"))
    require(encode(observed) == encode(expected), "incorrect probe counts")


def verify_cost(arm, run, seed, count):
    def positive(value):
        return type(value) in (int, float) and isfinite(value) and value > 0

    perf = run["performance"]
    require(run["arm"] == arm and type(run["seed"]) is int and run["seed"] == seed
            and positive(run["elapsed_ms"]) and type(perf["predictor_calls"]) is int
            and perf["predictor_calls"] == count, "incorrect arm, seed or calls")
    require(type(perf["peak_rss_bytes"]) is int and perf["peak_rss_bytes"] > 0, "invalid memory")
    fitted = perf["runtime_fit_pickle_bytes"]
    require(fitted is None if arm in ROUTES[:2] else type(fitted) is int and fitted > 0, "bad fit size")
    for key in ("cpu", "wall"):
        qs = [perf[f"{key}_ms_p{x}"] for x in (50, 95, 99)]
        require(positive(perf[key + "_total_ms"]) and all(map(positive, qs)) and qs == sorted(qs)
                and qs[-1] <= perf[key + "_total_ms"] <= run["elapsed_ms"], "invalid times")
    require(positive(perf["cold_first_call_ms"]) and positive(perf["dialogues_per_wall_second"]),
            "invalid cold or throughput")


def verify_panel_cost(arm, run, seed, rows):
    perf = run["performance"]
    fields = {f"{clock}_{field}" for clock in ("cpu", "wall")
              for field in ("total_ms", "ms_per_turn", "ms_p50", "ms_p95", "ms_p99")}
    require(set(perf) == fields | {"predictor_calls", "cold_first_call_ms", "peak_rss_bytes",
            "cpu_by_length", "dialogues_per_wall_second", "resolve_ms", "runtime_fit_pickle_bytes"},
            "wrong performance fields")
    verify_cost(arm, run, seed, len(rows))
    lengths = [len(r["turns"]) for r in rows]
    counts = Counter("2-4" if n <= 4 else "5-19" if n < 20 else "20+" for n in lengths)
    require(set(perf["cpu_by_length"]) == counts.keys(), "wrong length bands")
    for key, n in counts.items():
        band = perf["cpu_by_length"][key]
        require(set(band) == {"calls", "p50_ms", "p95_ms"} and type(band["calls"]) is int
                and band["calls"] == n and all(type(band[f]) is float for f in ("p50_ms", "p95_ms"))
                and 0 < band["p50_ms"] <= band["p95_ms"] <= perf["cpu_total_ms"], "bad band")
    for clock in ("cpu", "wall"):
        each = perf[clock + "_ms_per_turn"]
        require(type(each) is float and each > 0 and
                abs(each - perf[clock + "_total_ms"] / sum(lengths)) < 1e-6, "bad time per turn")
    require(type(perf["resolve_ms"]) is float and 0 <= perf["resolve_ms"] <= run["elapsed_ms"]
            and perf["cold_first_call_ms"] <= perf["wall_total_ms"]
            and abs(perf["dialogues_per_wall_second"] -
                    1000 * len(rows) / perf["wall_total_ms"]) <= .000501, "bad rate or cold cost")


def risks(row, output):
    """Count assertions without support and wrong attribution separately from missed roles."""
    gold = {tuple(e["predicate"]): e for e in row["gold"]["events"]}
    found = {tuple(e["predicate"]): e for e in output["events"]}
    return dict(
        false_assertion={p for p, e in found.items() if e.get("factuality", e.get("status")) == "asserted"
                         and gold.get(p, {}).get("factuality") != "asserted"},
        wrong_matched_source={p for p, e in found.items() if p in gold and "source" in gold[p]
                              and e.get("source") != gold[p]["source"]},
        unsafe_eligibility={p for p, e in found.items() if e.get("memory_eligible") is True
                            and gold.get(p, {}).get("memory_eligible") is not True})


def paired(rows, original, ablated, *, fixed_predicates=True):
    """Compare original minus control within each scene. Never match spans across dialogues."""
    def keys(out, field):
        return {(tuple(t["predicate"]), t["role"], tuple(t["span"])) for t in out[field]}

    total = Counter(changed=0)
    families = defaultdict(Counter)
    for row, present, absent in zip(rows, original, ablated, strict=True):
        if fixed_predicates:
            require(present["candidates"] == absent["candidates"] and
                    [e["predicate"] for e in present["events"]] == [e["predicate"] for e in absent["events"]],
                    "role control changed predicates")
        gold = {(tuple(e["predicate"]), role, tuple(s)) for e in row["gold"]["events"]
                for role, s in e["roles"].items()}
        a, b = keys(present, "triples"), keys(absent, "triples")
        ca, cb = keys(present, "argument_candidates"), keys(absent, "argument_candidates")
        counts = dict(changed=int(a != b), added_hit=len((a-b) & gold), lost_hit=len((b-a) & gold),
                      added_wrong=len(a-b-gold), lost_wrong=len(b-a-gold),
                      added_pool_hit=len((ca-cb) & gold), lost_pool_hit=len((cb-ca) & gold),
                      added_history_error=sum(s[0] < p[0] for p, _, s in a-b-gold),
                      lost_history_error=sum(s[0] < p[0] for p, _, s in b-a-gold),
                      changed_pool=int(ca != cb), role_gold=len(gold), role_hit=len(a & gold),
                      role_predicted=len(a), control_hit=len(b & gold), control_predicted=len(b))
        new, old = risks(row, present), risks(row, absent)
        for field in new:
            counts["added_" + field] = len(new[field] - old[field])
            counts["lost_" + field] = len(old[field] - new[field])
        families[row["family"]].update(counts)
        total.update(counts)
    return dict(total, families=dict(families))


def inputs():
    from scripts.compare_baselines_s90 import inputs as baselines
    from s90_lanes.eval.dataset import read_rows
    from s90_lanes.research.core import load_records

    require(sha256(FIT.read_bytes()).hexdigest() == FIT_SHA and not FIT.is_symlink(), "fit set changed")
    fit = load_records()
    rows, _ = baselines()
    train = read_rows("train")
    checks = dict(train=overlap(fit, train), dev=overlap(fit, rows))
    require(len(fit) == len({r["id"] for r in fit}) == 48 and not any(
        any(counts.values()) for counts in checks.values()), "unexpected fitting overlap")
    return rows, checks


def files(paths):
    paths = set(paths)
    require(not any(path.startswith("s90_lanes/eval/data/") for path in paths),
            "unexpected predictor input")
    fixed = {"scripts/audit_research_routes.py", "scripts/test_audit_research_routes.py",
             "scripts/compare_baselines_s90.py", "scripts/fit_baselines_s90.py",
             "scripts/export_s90_matrix.py", "baselines/s89_b/PROVENANCE.json",
             "s90_lanes/eval/data/train/rows.jsonl", "s90_lanes/eval/data/dev/rows.jsonl",
             "s90_lanes/eval/api.py", "s90_lanes/eval/recompute.py", "s90_lanes/eval/run.py",
             "s90_lanes/eval/dataset.py", "s90_lanes/eval/worker.py"}
    result = {}
    for name in sorted(fixed | paths):
        path = ROOT / name
        require(path.is_relative_to(ROOT) and path.resolve() == path and path.is_file()
                and (name == "baselines/__init__.py" or
                     name.startswith(("scripts/", "s90_lanes/", "s90_integrated/", "baselines/s89_b/")))
                and path.suffix in {".py", ".txt", ".json", ".jsonl"}
                and not any(part in name.lower() for part in ("holdout", "/cal/", "license", "notice", "copying")),
                "unexpected input path")
        result[name] = sha256(path.read_bytes()).hexdigest()
    return result


def order(seed):
    offset = 2 * SEEDS.index(seed)
    return ARMS[offset:] + ARMS[:offset]


def assess(rows, seed):
    dialogues = [r["turns"] for r in rows]
    outputs, results, costs = {}, {}, {}
    for i, arm in enumerate(order(seed)):
        run = launch(arm, dialogues, seed)
        verify_probe(arm, run, len(rows))
        verify_panel_cost(arm, run, seed, rows)
        outputs[arm] = run["outputs"]
        results[arm] = dict(scores=summarize(rows, run["outputs"]), observed=run["observed"],
                            reads=run["reads"])
        costs[arm] = {k: run[k] for k in ("arm", "seed", "elapsed_ms", "performance")}
        costs[arm]["order"] = i
    require(encode(outputs[ROUTES[0]]) == encode(outputs[ROUTES[1]]), "B / default disagreement")
    changes = {}
    for name in ("d", "e"):
        require(encode(reference(name, rows)) == encode(outputs[name]), "isolated output drift")
        require(results[name]["observed"]["model_sha256"] == results[name+"_hint"]["observed"]["model_sha256"],
                "control changed fitted model")
        changes[name] = paired(rows, outputs[name], outputs[name+"_hint"])
    baseline = {name: paired(rows, outputs[name], outputs[ROUTES[1]], fixed_predicates=False)
                for name in ("d", "e", ROUTES[2])}
    return dict(results=results, changes=changes, versus_default=baseline), costs


def verify_runs(runs, rows):
    require(set(runs) == set(map(str, SEEDS)), "wrong seeds")
    for seed in SEEDS:
        costs = runs[str(seed)]
        require(set(costs) == set(ARMS), "missing measurement")
        for i, arm in enumerate(order(seed)):
            run = costs[arm]
            require(type(run["order"]) is int and run["order"] == i and
                    run["seed"] == seed and run["arm"] == arm, "misplaced measurement")
            verify_panel_cost(arm, run, seed, rows)


def replicate(rows):
    common, runs = None, {}
    for seed in SEEDS:
        result, runs[str(seed)] = assess(rows, seed)
        if common is None:
            common = result
        require(encode(result) == encode(common), "prediction, probe or read drift")
    verify_runs(runs, rows)
    return common, runs


def committed(revision, paths):
    require(re.fullmatch("[0-9a-f]{40}", revision), "bad input revision")
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *paths], cwd=ROOT,
                   stdout=subprocess.DEVNULL, check=True)
    require(subprocess.run(["git", "diff", "--quiet", revision, "--", *paths],
                           cwd=ROOT).returncode == 0, "uncommitted or changed inputs")


def report(rows, checks, revision, measurement, runs):
    from importlib.metadata import version
    from scripts.compare_baselines_s90 import MODELS, inputs as baselines
    from s90_lanes.eval.run import protocol

    paths = files(name for arm in measurement["results"].values() for name in arm["reads"])
    paths.update(baselines()[1]["models"])
    training = MODELS / "training.json"
    paths[training.relative_to(ROOT).as_posix()] = sha256(training.read_bytes()).hexdigest()
    deps = {name: version(name) for name in ("scikit-learn", "numpy", "scipy", "threadpoolctl")}
    require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision), "invalid revision")
    committed(revision, paths)
    return dict(SCOPE, source_commit=revision, source_sha256=paths, dependencies=deps,
                panel=protocol("dev", rows), overlap=checks, threads=THREADS,
                measurement=measurement, runs=runs, runs_sha256=signature(runs))


def verify(doc, rows, checks):
    verify_runs(doc["runs"], rows)
    require(signature(doc["runs"]) == doc["runs_sha256"], "cost digest changed")
    result, _ = assess(rows, SEEDS[-1])
    expected = report(rows, checks, doc["source_commit"], result, doc["runs"])
    require(encode(expected) == encode(doc), "research replay mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--worker", choices=ARMS, help=argparse.SUPPRESS)
    modes.add_argument("--smoke", action="store_true", help="three train examples, no publication")
    modes.add_argument("--write", action="store_true", help="measure and create the fixed report once")
    modes.add_argument("--check", action="store_true", help="rerun and validate the fixed report")
    args = parser.parse_args(argv)
    if args.worker:
        data = isolated(args.worker, json.load(sys.stdin))
    elif args.smoke:
        from s90_lanes.eval.dataset import read_rows
        train = read_rows("train")
        result, costs = assess([train[i] for i in (0, 60, 145)], SEEDS[0])
        data = {key: dict(hits=value["scores"]["role_hit"], gold=value["scores"]["role_gold"],
                          cpu_p95=costs[key]["performance"]["cpu_ms_p95"])
                for key, value in result["results"].items()}
    else:
        from scripts.export_s90_matrix import publish_json
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        rows, checks = inputs()
        if args.write:
            require(not OUTPUT.exists(), "report already exists")
            committed(revision, files([]))
            measurement, runs = replicate(rows)
            data = report(rows, checks, revision, measurement, runs)
            require(inputs() == (rows, checks), "inputs changed during measurement")
            publish_json(OUTPUT, encode(data), create_only=True)
        else:
            raw = OUTPUT.read_bytes()
            data = json.loads(raw)
            require(raw == encode(data), "noncanonical report")
            verify(data, rows, checks)
    sys.stdout.buffer.write(encode(data))


if __name__ == "__main__":
    main()
