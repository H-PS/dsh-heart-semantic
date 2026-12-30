"""Offline single-process D/E supply study on pinned train and dev only."""
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from math import ceil
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import process_time_ns
from unittest.mock import patch
import json

from threadpoolctl import threadpool_limits

from s90_integrated.decoder import decode_dialogue
from s90_lanes.argument import transfer57
from s90_lanes.eval import api
from scripts.study_link84 import delta, expected_roles, family_audit, indexed, keys, recount
from scripts.study_sources82 import inputs
from scripts.supply93 import Sources, SparseHead, pairs

ARMS = ("B", "modal", "D", "E", "union", "local")


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return dict(sha256=sha256(raw).hexdigest(), bytes=len(raw))


def fingerprint(head):
    return digest([head.vectorizer.get_feature_names_out().tolist(), head.model.classes_.tolist(),
                   head.model.coef_.tolist(), head.model.intercept_.tolist()])


def infer(turns, arm, models=None):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    original = transfer57.refine
    observed = []

    def refine(clean, candidates, arguments, context, **options):
        trace = dict(mentions=[], edges=[], added=[], blocked={}, duplicate=[], active=arm != "modal")
        observed.append(trace)
        if arm == "modal":
            return original(clean, candidates, arguments, context, **options)
        source, head = models
        trace["mentions"] = source.propose(clean, arm)
        offered = list(pairs(clean, candidates, context, trace["mentions"], local=arm == "local",
                             blocked=trace["blocked"]))
        if not offered:
            return original(clean, candidates, arguments, context, **options)
        refs, features = zip(*offered)
        trace["edges"] = refs
        present = keys(arguments)
        additions = []
        for (predicate, span), (role, confidence) in zip(refs, head.winners(features), strict=True):
            triple = predicate, role, span
            if role == "none":
                continue
            if triple in present:
                trace["duplicate"].append(triple)
                continue
            present.add(triple)
            trace["added"].append(triple)
            additions.append(dict(predicate=list(predicate), role=role, span=list(span),
                                  confidence=confidence, evidence=["supply93:" + arm]))
        return original(clean, candidates, arguments + additions, context, **options)

    with patch.object(transfer57, "refine", refine):
        output = decode_dialogue(turns, route="s90-integrated" if arm == "B" else "s90-engine-modal")
    diagnostics = output["diagnostics"]
    expected_route = "external_b" if arm == "B" else "s90-engine-modal"
    if diagnostics["route"] != expected_route or diagnostics["mode"] != "primary":
        raise RuntimeError("wrong decode route")
    if (arm != "B" and diagnostics["errors"]) or len(observed) != int(arm != "B"):
        raise RuntimeError("incomplete decode")
    result = {field: output[field] for field in ("events", "candidates", "argument_candidates", "triples")}
    return result, observed[0] if observed else dict(mentions=[], edges=[], added=[], active=False)


def fit(train):
    """Train role/null on out-of-family source predictions, using the actual predicate stream."""
    families = sorted({row["family"] for row in train})
    if len(families) < 4:
        raise ValueError("need four train families")
    samples, folds = [], []
    original = transfer57.refine
    for fold in range(4):
        held = set(families[fold::4])
        model = Sources.fit([row for row in train if row["family"] not in held])
        start = len(samples)
        for row in train:
            if row["family"] not in held:
                continue
            captured = []

            def observe(clean, candidates, arguments, context, **options):
                mentions = model.propose(clean, "union")
                captured.append(list(pairs(clean, candidates, context, mentions)))
                return original(clean, candidates, arguments, context, **options)

            with patch.object(transfer57, "refine", observe):
                result = decode_dialogue(row["turns"], route="s90-engine-modal")
            if len(captured) != 1 or result["diagnostics"]["errors"]:
                raise RuntimeError("failed to capture training proposals")
            truth = expected_roles(indexed(row["gold"]["events"]))
            labels = {(pred, span): role for pred, role, span in truth}
            if len(labels) != len(truth):
                raise ValueError("multi-label training edge")
            samples.extend((features, labels.get(edge, "none")) for edge, features in captured[0])
        folds.append(dict(held=sorted(held), edges=len(samples) - start, source=model.stats))
    roles = SparseHead.fit(samples)
    model = Sources.fit(train)
    info = dict(folds=folds, train=model.stats, labels=Counter(label for _, label in samples),
                D=digest(sorted(model.weights.items())), E=fingerprint(model.spans), roles=fingerprint(roles))
    return (model, roles), info


def coverage(rows, baseline, outputs, traces):
    """Account for every pool miss separately from the frozen decoder's FN buckets."""
    totals, reasons, stages, blocked, lost = Counter(), Counter(), Counter(), Counter(), Counter()
    strata = defaultdict(Counter)
    for row, base, result, trace in zip(rows, baseline, outputs, traces, strict=True):
        gold = expected_roles(indexed(row["gold"]["events"]))
        proposed = {tuple(entry["predicate"]) for entry in base["candidates"]}
        old, new = keys(base["argument_candidates"]), keys(result["argument_candidates"])
        selected = keys(result["triples"])
        raw = set(trace["added"])
        if {tuple(entry["predicate"]) for entry in result["candidates"]} != proposed:
            raise RuntimeError("predicate drift")
        old_edges = {(pred, span) for pred, _, span in old}
        mentions = set(trace["mentions"])
        edges = set(trace["edges"])
        labelled = {(pred, span) for pred, _, span in raw}
        evidence = {(tuple(item["predicate"]), item["role"], tuple(item["span"])): item["evidence"]
                    for item in base["argument_candidates"] if trace["active"]}
        for triple in (old - new) & gold:
            pred, role, span = triple
            origin = "history" if span[0] < pred[0] else "local"
            marker = next(iter(evidence[triple]), "unknown")
            lost[f"{origin}:{role}:{marker}"] += 1
        truths = {span for _, _, span in gold}
        totals.update(roles=len(gold), predicate_bound=sum(pred in proposed for pred, _, _ in gold),
                      mentions=len(mentions), source_gold=len(truths), source_hit=len(mentions & truths),
                      eligible=len(edges), pool=len(new), additions=len(new - old),
                      raw=len(raw), raw_exact=len(raw & gold), retained=len(raw & new),
                      dropped=len(old - new), dropped_exact=len((old - new) & gold),
                      derived_exact=len((new - old - raw) & gold),
                      additions_exact=len((new - old) & gold), selected_additions=len((new - old) & selected),
                      selected_exact=len((new - old) & selected & gold))
        for pred, role, span in gold - old:
            origin = "history" if span[0] < pred[0] else "local"
            reason = ("no_predicate" if pred not in proposed else
                      "wrong_role" if (pred, span) in old_edges else "missing_span")
            reasons[f"{origin}:{reason}"] += 1
            if not trace["active"]:
                stage = "baseline_miss"
            elif (pred, role, span) in new:
                stage = "selected" if (pred, role, span) in selected else "offered"
            elif pred not in proposed:
                stage = "no_predicate"
            elif span not in mentions:
                stage = "no_mention"
            elif (pred, span) not in edges:
                stage = "ineligible_pair"
                blocked[trace["blocked"].get((pred, span), "outside_window")] += 1
            elif (pred, role, span) in raw:
                stage = "filtered"
            elif (pred, span) in labelled:
                stage = "other_role"
            elif (pred, role, span) in trace["duplicate"]:
                stage = "already_in_raw"
            elif any(edge == pred and source == span for edge, _, source in trace["duplicate"]):
                stage = "other_role_duplicate"
            else:
                stage = "null"
            stages[stage] += 1
            strata[f"{origin}:{role}"][stage] += 1
    if (sum(reasons.values()) != sum(stages.values()) or sum(lost.values()) != totals["dropped_exact"]
            or sum(blocked.values()) != stages["ineligible_pair"]):
        raise RuntimeError("unaccounted supply transition")
    return dict(totals=totals, initial=reasons, stage=stages, by_role=strata, blocked=blocked, lost=lost)


def evaluate(rows, models):
    outputs, traces, cpu = ({arm: [] for arm in ARMS} for _ in range(3))
    for index, row in enumerate(rows):
        offset = index % len(ARMS)
        for arm in ARMS[offset:] + ARMS[:offset]:
            start = process_time_ns()
            output, trace = infer(row["turns"], arm, models)
            cpu[arm].append((process_time_ns() - start) / 1e6)
            outputs[arm].append(output)
            traces[arm].append(trace)
    report = {}
    for arm in ARMS:
        results = outputs[arm]
        times = sorted(cpu[arm])
        baseline = outputs["modal"] if arm != "B" else results
        metrics = api.score_all(rows, results)
        counts = recount(rows, results, metrics)
        audit = coverage(rows, baseline, results, traces[arm])
        if metrics["argument_oracle_hit"] != audit["totals"]["additions_exact"] - audit["totals"]["dropped_exact"] + sum(
                len(expected_roles(indexed(row["gold"]["events"])) & keys(base["argument_candidates"]))
                for row, base in zip(rows, baseline, strict=True)):
            raise RuntimeError("supply recount mismatch")
        report[arm] = dict(metrics=metrics, recount=counts, supply=audit, decode_calls=len(times),
                           prediction_digest=digest(results),
                           cpu_ms=[round(times[ceil(len(times) * quantile) - 1], 4)
                                   for quantile in (.5, .95, .99)],
                           cpu_dialogues_s=round(1000 * len(rows) / sum(times), 3))
        if arm not in ("modal", "B"):
            report[arm].update(delta=delta(rows, baseline, results),
                               families=family_audit(rows, baseline, results))
    return report


def run():
    train, dev, _ = inputs()
    with threadpool_limits(limits=1):
        start = process_time_ns()
        infer(train[0]["turns"], "modal")
        cold = process_time_ns() - start
        start = process_time_ns()
        models, training = fit(train)
        training["cpu_ms"] = round((process_time_ns() - start) / 1e6, 4)
        for arm in ARMS:
            infer(train[0]["turns"], arm, models)
        results = {name: evaluate(rows, models) for name, rows in (("train", train), ("dev", dev))}
    return dict(schema="supply93.v1", scorer=sha256(Path(api.__file__).read_bytes()).hexdigest(),
                inputs=dict(train=digest(train), dev=digest(dev)), training=training,
                warmups=1 + len(ARMS), cold_modal_cpu_ms=round(cold / 1e6, 4),
                sklearn=version("scikit-learn"), peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                generation_calls=0, results=results)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
